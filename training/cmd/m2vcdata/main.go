// Command m2vcdata writes what the bitstream of a transport stream tells
// about its pictures and macroblocks to a .npz archive, for the training
// data of m2vconceal.
//
// Usage:
//
//	m2vcdata -i trim.ts -o bits.npz [-pid 0x111] [-level 1] [-tmp dir]
//	         [-values labels.npz -values-key label:8]
//	         [-frames - [-pix pix.npz] [-bands 1] [-min-paired 0.9]]
//	m2vcdata -i trim.ts -frames - -pix pix.npz [-pid 0x111] [-level 1] [-tmp dir] [-bands 1] [-min-paired 0.9]
//	m2vcdata -version
//
// The input is normally the output of tsfixer --video trim. The archive
// holds one row per picture in decode order; see training/README.md for the
// arrays. It is written to a temporary file next to the output and renamed
// into place when complete.
//
// With -values, the values of every reference picture are set from the
// per-picture maps of another archive, by PTS, before the pictures predicted
// from it are tracked: "label:T" takes d_mean > T of a labels archive, any
// other key a float array of maps such as "visible" of predictions. The
// column prop_value then holds what a recurrent estimator would see. The
// input is read twice then: first to find the pictures whose PTS is
// ambiguous (extract.Ambiguous), which keep their reach as values.
//
// The pipeline builds the command with -ldflags "-X main.sourceDigest=..."
// to record the digest of the Go sources it was built from in the meta.
// -version prints the versions that go into the meta, this digest included,
// as JSON.
//
// With -frames, the decoded frames of the stream are read from a stream of
// the protocol M2VCFRM1 of training/internal/frames ("-" for stdin), in the
// output order of the decoder, and the pixel features of model B
// (internal/pixel) are written to -pix: pix.npz next to the output by
// default. It has one row per row of bits.npz, in the same order; see
// training/README.md for the arrays. Without -o, only pix.npz is written.
// -bands splits the pictures into row bands computed in parallel. If fewer
// than -min-paired of the pictures whose frames were asked for got one, the
// command fails and writes nothing: the frames do not belong to the input,
// or their stream ended early (frames.Counts.Check).
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
)

// sourceDigest is the SHA-256 digest of the Go sources the binary was built
// from, set by the linker flag -X; empty if not given.
var sourceDigest string

// Modules whose versions go into the meta JSON.
const (
	modulePath    = "github.com/aethiopicuschan/m2vconceal"
	tsfixerPath   = "github.com/aethiopicuschan/tsfixer"
	m2vsyntaxPath = "github.com/aethiopicuschan/m2vsyntax"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcdata:", err)
		os.Exit(1)
	}
}

// pixJob is what -frames asks for.
type pixJob struct {
	// path is the output, pix.npz.
	path string
	// frames is the stream of frames, bands the number of row bands.
	frames io.Reader
	bands  int
	// minPaired is the least fraction of the pictures asked for that must
	// get a frame (frames.Counts.Check).
	minPaired float64
	// counts are those of the pairing, once done.
	counts frames.Counts
}

// run parses the arguments and converts the input, reading frames from
// stdin with -frames -, or prints the versions to stdout.
func run(args []string, stdin io.Reader, stdout io.Writer, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcdata", flag.ContinueOnError)
	flags.SetOutput(log)
	input := flags.String("i", "", "input transport stream (required)")
	output := flags.String("o", "", "output .npz archive (required)")
	pid := flags.String("pid", "", "PID of the video stream, such as 0x111 (default: the first MPEG-2 video stream)")
	level := flags.Int("level", 1, "Deflate compression level, 1 (fastest) to 9")
	tmp := flags.String("tmp", "", "directory for temporary files (default: that of the output)")
	valuesPath := flags.String("values", "", "archive of per-picture maps (pts [N] and maps [N,H,W]) to set the values of reference pictures from")
	valuesKey := flags.String("values-key", "", `key of the maps of -values: "label:T" for d_mean > T, or the name of a float array such as "visible"`)
	framesPath := flags.String("frames", "", `stream of decoded frames (protocol M2VCFRM1) to compute the pixel features from, "-" for stdin`)
	pixPath := flags.String("pix", "", "output .npz archive of the pixel features (default: pix.npz next to -o)")
	bands := flags.Int("bands", 1, "number of row bands of the pixel features computed in parallel")
	minPaired := flags.Float64("min-paired", frames.DefaultMinPaired, "least fraction of the pictures asked for that must get a frame, 0 for any")
	version := flags.Bool("version", false, "print the versions, such as the digest of the Go sources, as JSON and exit")
	if err = flags.Parse(args); err != nil {
		return
	}
	if *version {
		m := meta("")
		delete(m, "input")
		var data []byte
		if data, err = json.Marshal(m); err == nil {
			_, err = fmt.Fprintf(stdout, "%s\n", data)
		}
		return
	}
	if *pixPath == "" && *framesPath != "" && *output != "" {
		*pixPath = filepath.Join(filepath.Dir(*output), "pix.npz")
	}
	switch {
	case *input == "" || *output == "" && *pixPath == "" || flags.NArg() > 0:
		flags.Usage()
		err = errors.New("-i and -o (or -frames and -pix) are required, and nothing else")
		return
	case (*framesPath == "") != (*pixPath == ""):
		err = errors.New("-pix needs -frames, and -frames needs -o or -pix")
		return
	case *bands < 1:
		err = errors.New("-bands must be at least 1")
		return
	}
	options := extract.Options{PID: -1, Level: *level, TempDir: *tmp, Meta: meta(*input)}
	if options.PID, err = extract.ParsePID(*pid); err != nil {
		return
	}
	if options.Values, err = extract.OpenValues(*valuesPath, *valuesKey); err != nil {
		return
	}
	if options.Values != nil {
		options.Meta["values"] = map[string]any{"file": *valuesPath, "key": *valuesKey}
	}
	var job *pixJob
	if *framesPath != "" {
		job = &pixJob{path: *pixPath, frames: stdin, bands: *bands, minPaired: *minPaired}
		if *framesPath != "-" {
			f, openErr := os.Open(*framesPath)
			if openErr != nil {
				err = openErr
				return
			}
			defer func() {
				err = errors.Join(err, f.Close())
			}()
			job.frames = f
		}
		options.Meta["frames"] = *framesPath
	}
	if options.TempDir == "" {
		options.TempDir = filepath.Dir(*output)
		if *output == "" {
			options.TempDir = filepath.Dir(*pixPath)
		}
	}
	start := time.Now()
	counts, err := convert(*input, *output, options, job)
	if err != nil {
		return
	}
	report(log, counts, time.Since(start).Seconds())
	if job != nil {
		c := job.counts
		fmt.Fprintf(log, "m2vcdata: %d frames read (%d without PTS), %d pictures with a frame, %d without (%d for an ambiguous PTS), %d frames dropped, %d left, at most %d buffered; %d reference pictures with frames\n",
			c.Read, c.NoPTS, counts.FramesPaired, counts.FramesMissing, counts.FramesAmbiguous, c.Dropped, c.Left, c.MaxBuffered, counts.AnchorsWithFrames)
	}
	return
}

// report prints what was found, with a warning if the input has lost packets
// on the video stream beyond the end-of-stream unit that trim keeps verbatim.
func report(log io.Writer, counts extract.Counts, elapsed float64) {
	fmt.Fprintf(log, "m2vcdata: %d pictures written of %d in %d units in %.1f s (%.0f pictures/s); presequence %d, unsupported %d, invalid %d, resized %d, header lost %d, without pictures %d, with gaps %d, with suspects %d\n",
		counts.Written, counts.Pictures, counts.Units, elapsed, float64(counts.Pictures)/max(elapsed, 1e-9),
		counts.NoSequence, counts.Unsupported, counts.Invalid, counts.Resized, counts.UnitsHeaderLost, counts.UnitsWithoutPictures,
		counts.UnitsWithGaps, counts.UnitsWithSuspects)
	fmt.Fprintf(log, "m2vcdata: %d reference pictures stored, %d with values, %d without values (%d for an ambiguous PTS)\n",
		counts.AnchorsStored, counts.AnchorsWithValues, counts.AnchorsWithoutValues, counts.AnchorsAmbiguous)
	gaps := counts.UnitsWithGaps
	if counts.GapAtEnd {
		gaps--
	}
	if gaps > 0 {
		fmt.Fprintf(log, "m2vcdata: warning: %d PES packets of the video stream before the last one have lost packets; the input does not look like tsfixer trim output, and their slices were taken as intact\n",
			gaps)
	}
}

// convert runs the extraction from the file input into temporary files that
// replace output (if not empty) and the pix.npz of job (if not nil) when
// both are complete.
func convert(input string, output string, options extract.Options, job *pixJob) (counts extract.Counts, err error) {
	in, err := os.Open(input)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()
	var outputs []*os.File
	defer func() {
		// The files left here were not renamed into place.
		for _, f := range outputs {
			err = errors.Join(err, f.Close(), os.Remove(f.Name()))
		}
	}()
	var out io.Writer
	if output != "" {
		var f *os.File
		if f, err = os.CreateTemp(filepath.Dir(output), "."+filepath.Base(output)+".*.tmp"); err != nil {
			return
		}
		outputs = append(outputs, f)
		out = f
	}
	var pairer *frames.Pairer
	var pix *pixWriter
	if job != nil {
		pairer = frames.NewPairer(job.frames, frames.Options{})
		pix = newPixWriter(options.TempDir, options.Level, job.bands)
		defer func() {
			err = errors.Join(err, pix.remove())
		}()
		options.Frames = pairer
		options.Visit = pix.visit
	}
	if err = options.PrepareValues(in); err != nil {
		return
	}
	if counts, err = extract.Run(in, out, options); err != nil {
		return
	}
	targets := []string{output}
	if job != nil {
		if err = pairer.Drain(); err != nil {
			return
		}
		job.counts = pairer.Counts()
		if err = job.counts.Check(job.minPaired); err != nil {
			return
		}
		var f *os.File
		if f, err = os.CreateTemp(filepath.Dir(job.path), "."+filepath.Base(job.path)+".*.tmp"); err != nil {
			return
		}
		outputs = append(outputs, f)
		if err = pix.write(f, options.Meta, job.counts); err != nil {
			return
		}
		targets = append(targets, job.path)
	}
	if output == "" {
		targets = targets[1:]
	}
	for len(outputs) > 0 {
		f, target := outputs[0], targets[0]
		outputs, targets = outputs[1:], targets[1:]
		if err = place(f, target); err != nil {
			return
		}
	}
	return
}

// place closes the temporary file f and renames it to path, or removes it
// on error.
func place(f *os.File, path string) (err error) {
	if err = f.Close(); err != nil {
		err = errors.Join(err, os.Remove(f.Name()))
		return
	}
	// os.CreateTemp creates the file readable by its owner only.
	if err = os.Chmod(f.Name(), 0o644); err != nil {
		err = errors.Join(err, os.Remove(f.Name()))
		return
	}
	if err = os.Rename(f.Name(), path); err != nil {
		err = errors.Join(err, os.Remove(f.Name()))
	}
	return
}

// meta returns the entries of the meta JSON that the command knows: the
// input, the Go version and the versions of the modules, with the commit of
// the m2vconceal working tree the binary was built from and whether it had
// uncommitted changes.
func meta(input string) (m map[string]any) {
	m = map[string]any{
		"tool":       "m2vcdata",
		"input":      input,
		"go":         runtime.Version(),
		"go_sources": sourceDigest,
	}
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return
	}
	vcs := map[string]string{}
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision", "vcs.modified", "vcs.time":
			vcs[s.Key] = s.Value
		}
	}
	m["m2vconceal"] = map[string]any{
		"revision": vcs["vcs.revision"],
		"modified": vcs["vcs.modified"] == "true",
		"time":     vcs["vcs.time"],
	}
	for _, dep := range info.Deps {
		switch dep.Path {
		case tsfixerPath:
			m["tsfixer"] = dep.Version
		case m2vsyntaxPath:
			m["m2vsyntax"] = dep.Version
		case modulePath:
			version := dep.Version
			if dep.Replace != nil {
				version += " => " + dep.Replace.Path
			}
			m["m2vconceal_module"] = version
		}
	}
	return
}
