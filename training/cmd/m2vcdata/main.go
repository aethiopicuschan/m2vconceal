// Command m2vcdata writes what the bitstream of a transport stream tells
// about its pictures and macroblocks to a .npz archive, for the training
// data of m2vconceal.
//
// Usage:
//
//	m2vcdata -i trim.ts -o bits.npz [-pid 0x111] [-level 1] [-tmp dir]
//	         [-values labels.npz -values-key label:8]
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
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcdata:", err)
		os.Exit(1)
	}
}

// run parses the arguments and converts the input, or prints the versions
// to stdout.
func run(args []string, stdout io.Writer, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcdata", flag.ContinueOnError)
	flags.SetOutput(log)
	input := flags.String("i", "", "input transport stream (required)")
	output := flags.String("o", "", "output .npz archive (required)")
	pid := flags.String("pid", "", "PID of the video stream, such as 0x111 (default: the first MPEG-2 video stream)")
	level := flags.Int("level", 1, "Deflate compression level, 1 (fastest) to 9")
	tmp := flags.String("tmp", "", "directory for temporary files (default: that of the output)")
	valuesPath := flags.String("values", "", "archive of per-picture maps (pts [N] and maps [N,H,W]) to set the values of reference pictures from")
	valuesKey := flags.String("values-key", "", `key of the maps of -values: "label:T" for d_mean > T, or the name of a float array such as "visible"`)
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
	if *input == "" || *output == "" || flags.NArg() > 0 {
		flags.Usage()
		err = errors.New("-i and -o are required, and nothing else")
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
	if options.TempDir == "" {
		options.TempDir = filepath.Dir(*output)
	}
	start := time.Now()
	counts, err := convert(*input, *output, options)
	if err != nil {
		return
	}
	report(log, counts, time.Since(start).Seconds())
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

// convert runs the extraction from the file input into a temporary file that
// replaces output when it is complete.
func convert(input string, output string, options extract.Options) (counts extract.Counts, err error) {
	in, err := os.Open(input)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()
	out, err := os.CreateTemp(filepath.Dir(output), "."+filepath.Base(output)+".*.tmp")
	if err != nil {
		return
	}
	done := false
	defer func() {
		if !done {
			err = errors.Join(err, out.Close(), os.Remove(out.Name()))
		}
	}()
	if err = options.PrepareValues(in); err != nil {
		return
	}
	if counts, err = extract.Run(in, out, options); err != nil {
		return
	}
	if err = out.Close(); err != nil {
		return
	}
	done = true
	// os.CreateTemp creates the file readable by its owner only.
	if err = os.Chmod(out.Name(), 0o644); err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
		return
	}
	if err = os.Rename(out.Name(), output); err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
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
