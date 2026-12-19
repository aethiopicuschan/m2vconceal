// Command m2vcrun runs the Estimator of m2vconceal on the video of a
// transport stream, normally the output of tsfixer --video trim, and writes
// its estimates to a .npz archive whose rows match those of m2vcdata.
//
// Usage:
//
//	m2vcrun -i trim.ts -o pred.npz [-weights model-a.m2vcnn] [-parallelism 1]
//	        [-pid 0x111] [-level 1] [-tmp dir]
//	        [-dump-features N | -dump-pts LIST] [-dump-o features.npz]
//
// The stream is read exactly as m2vcdata reads it (training/internal/extract
// with internal/es): every picture that m2vcdata passes to its tracker is
// passed to the Estimator, with Estimate or Skip, and the archive holds a
// row for every picture that m2vcdata writes, in the same order and with
// the same pts and decode_index, so that evaluate.py can join it to the
// archive of m2vcdata. As a check, the Displayed, Lost and Reach of every
// written picture must equal what m2vcdata's tracking finds, or m2vcrun
// fails.
//
// The archive holds:
//
//   - pts int64 [N], decode_index int32 [N], displayed bool [N] and
//     coding_type uint8 [N], as in the archive of m2vcdata;
//   - visible float16 [N, height, width]: Result.Visible;
//   - meta: JSON with the threshold of the model (threshold), its header
//     without the tensors (model), the weights file and its SHA-256 digest,
//     the parallelism, timings, the counts of the reading and the versions.
//
// Without -weights, the weights embedded in the module are used.
//
// -dump-features N writes, for the first N pictures that run the network,
// and -dump-pts LIST for the pictures with the given presentation time
// stamps (comma-separated, or @file with one per line) that run it, the
// input and output of the network to the archive -dump-o, for a parity
// check against PyTorch: x float32 [M, Channels, height, width] (all
// channels of the feature package; the model uses the first ones), s float32
// [M, Scalars], mask bool [M, height, width], p float32 [M, height, width],
// pts int64 [M], decode_index int32 [M], coding_type uint8 [M] and meta.
// With a recurrent model, x holds the values propagated from the Estimator's
// own estimates. Pictures are chosen by their PTS as m2vcfeat -pts chooses
// them, so a PTS that several pictures share (an ambiguous one) dumps each
// of them. All dumped pictures have the size of the first one; a chosen
// picture of another size is not dumped, and is counted in meta.other_size
// (its PTS is in meta.missing unless another picture with it was dumped).
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// Schema is the version of the layout of the archive, written to meta.
const Schema = 1

// Modules whose versions go into the meta JSON.
const (
	modulePath    = "github.com/aethiopicuschan/m2vconceal"
	tsfixerPath   = "github.com/aethiopicuschan/tsfixer"
	m2vsyntaxPath = "github.com/aethiopicuschan/m2vsyntax"
)

// ErrMismatch reports that the tracking of the Estimator disagrees with that
// of m2vcdata.
var ErrMismatch = errors.New("m2vcrun: the Estimator disagrees with m2vcdata")

func main() {
	if err := run(os.Args[1:], os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcrun:", err)
		os.Exit(1)
	}
}

// config holds the arguments.
type config struct {
	// input and output are the paths of the stream and of the archive.
	input, output string
	// weights is the path of the weights file, empty for the embedded one.
	weights string
	// parallelism is that of the Estimator.
	parallelism int
	// pid selects the video stream, negative for the first one.
	pid int
	// level is the Deflate compression level of the archives.
	level int
	// tmp is the directory of the temporary files.
	tmp string
	// dumpCount and dumpPTS choose the pictures whose features are dumped
	// to dumpOutput.
	dumpCount  int
	dumpPTS    map[int64]bool
	dumpOutput string
}

// run parses the arguments and runs the Estimator.
func run(args []string, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcrun", flag.ContinueOnError)
	flags.SetOutput(log)
	var c config
	flags.StringVar(&c.input, "i", "", "input transport stream (required)")
	flags.StringVar(&c.output, "o", "", "output .npz archive (required)")
	flags.StringVar(&c.weights, "weights", "", "weights file of the model (default: the embedded one)")
	flags.IntVar(&c.parallelism, "parallelism", 1, "number of row bands the network runs in parallel")
	pid := flags.String("pid", "", "PID of the video stream, such as 0x111 (default: the first MPEG-2 video stream)")
	flags.IntVar(&c.level, "level", 1, "Deflate compression level, 1 (fastest) to 9")
	flags.StringVar(&c.tmp, "tmp", "", "directory for temporary files (default: that of the output)")
	flags.IntVar(&c.dumpCount, "dump-features", 0, "dump the network input of the first N pictures that run the network")
	dumpPTS := flags.String("dump-pts", "", "dump the network input of the pictures with these presentation time stamps: a comma-separated list or @file")
	flags.StringVar(&c.dumpOutput, "dump-o", "", "output .npz archive of the dumped network inputs")
	if err = flags.Parse(args); err != nil {
		return
	}
	dumping := c.dumpCount > 0 || *dumpPTS != ""
	switch {
	case c.input == "" || c.output == "" || flags.NArg() > 0:
		err = errors.New("-i and -o are required, and nothing else")
	case c.dumpCount < 0 || c.dumpCount > 0 && *dumpPTS != "":
		err = errors.New("-dump-features must be positive and cannot be combined with -dump-pts")
	case dumping != (c.dumpOutput != ""):
		err = errors.New("-dump-o goes with -dump-features or -dump-pts")
	case c.parallelism < 1:
		err = errors.New("-parallelism must be at least 1")
	}
	if err != nil {
		flags.Usage()
		return
	}
	if c.pid, err = extract.ParsePID(*pid); err != nil {
		return
	}
	if c.dumpPTS, err = parseList(*dumpPTS); err != nil {
		return
	}
	if c.tmp == "" {
		c.tmp = filepath.Dir(c.output)
	}
	start := time.Now()
	s, err := estimate(c)
	if err != nil {
		return
	}
	fmt.Fprintf(log, "m2vcrun: %d pictures written of %d estimated (%d ran the network, %d skipped) in %.1f s; Estimate %.1f s, %.3f ms per picture; parallelism %d\n",
		len(s.pts), s.estimated, s.network, s.skipped, time.Since(start).Seconds(), s.estimateTime.Seconds(),
		1e3*s.estimateTime.Seconds()/float64(max(s.estimated, 1)), c.parallelism)
	if s.dump != nil {
		fmt.Fprintf(log, "m2vcrun: %d pictures dumped, %d chosen time stamps not found, %d chosen pictures of another size\n",
			len(s.dump.ptsList), len(s.dump.missing()), s.dump.otherSize)
	}
	return
}

// session is the state of a run.
type session struct {
	// config holds the arguments.
	config config
	// estimator estimates the pictures; header is the header of its weights
	// and digest the SHA-256 digest of the weights file.
	estimator *m2vconceal.Estimator
	header    nn.Header
	digest    string
	// slices is a buffer of the slices of a picture.
	slices []m2vconceal.Slice
	// result is the result of the picture last estimated and index its
	// decode index, -1 if none.
	result m2vconceal.Result
	index  int
	// current is the picture being estimated, for the inspection.
	current *extract.Source
	// estimated, network and skipped count the calls of Estimate, the
	// pictures that ran the network, and the calls of Skip;
	// estimateTime is the time spent in Estimate.
	estimated, network, skipped int
	estimateTime                time.Duration
	// visible holds the rows of visible; pts, decodeIndex, displayed and
	// types the other columns.
	visible     *npz.Stream
	pts         []int64
	decodeIndex []int32
	displayed   []bool
	types       []uint8
	// width and height are the size of the written pictures.
	width, height int
	// halves is a buffer of a row of visible.
	halves []npz.Float16
	// dump collects the dumped network inputs, nil without dumping.
	dump *dumper
}

// estimate reads the stream and writes the archives.
func estimate(c config) (s *session, err error) {
	s = &session{config: c, index: -1}
	// Streams may be removed more than once; the archives remove those
	// they hold.
	defer func() {
		if s.visible != nil {
			err = errors.Join(err, s.visible.Remove())
		}
		if s.dump != nil {
			err = errors.Join(err, s.dump.remove())
		}
	}()
	if err = s.open(); err != nil {
		return
	}
	if c.dumpOutput != "" {
		s.dump = &dumper{count: c.dumpCount, pts: c.dumpPTS, dir: c.tmp, found: map[int64]bool{}}
	}
	inspect.Attach(s.estimator, s.inspect)
	in, err := os.Open(c.input)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()
	counts, err := extract.Run(bufio.NewReaderSize(in, 1<<20), nil, extract.Options{PID: c.pid, Source: s.source, Visit: s.visit})
	if err != nil {
		return
	}
	if len(s.pts) == 0 {
		err = errors.New("no picture was written")
		return
	}
	meta := s.meta(counts)
	if err = writeArchive(c.output, c.level, func(z *npz.Writer) (err error) {
		err = s.write(z, meta)
		return
	}); err != nil {
		return
	}
	if s.dump != nil {
		err = writeArchive(c.dumpOutput, c.level, func(z *npz.Writer) (err error) {
			err = s.dump.write(z, s, meta)
			return
		})
	}
	return
}

// open creates the Estimator from the weights file, or the embedded weights.
func (s *session) open() (err error) {
	var data []byte
	var w *nn.Weights
	if s.config.weights == "" {
		if w, err = weights.Embedded(); err != nil {
			return
		}
		s.estimator, err = m2vconceal.New(m2vconceal.WithParallelism(s.config.parallelism))
	} else {
		if data, err = os.ReadFile(s.config.weights); err != nil {
			return
		}
		if w, err = nn.Parse(data); err != nil {
			return
		}
		sum := sha256.Sum256(data)
		s.digest = hex.EncodeToString(sum[:])
		s.estimator, err = m2vconceal.New(m2vconceal.WithWeights(bytes.NewReader(data)), m2vconceal.WithParallelism(s.config.parallelism))
	}
	if err != nil {
		return
	}
	s.header = w.Header
	s.header.Tensors = nil
	return
}

// source is Options.Source: it passes the picture to the Estimator.
func (s *session) source(src *extract.Source) (err error) {
	if src.Skip {
		s.estimator.Skip(src.PTS, src.DTS, m2vconceal.Anchor(src.Anchor))
		s.skipped++
		return
	}
	pic := src.Picture
	s.slices = s.slices[:0]
	for _, slice := range pic.Slices {
		s.slices = append(s.slices, m2vconceal.Slice(slice))
	}
	p := m2vconceal.Picture{
		Syntax:            pic.Syntax,
		MBHeight:          pic.MBHeight,
		Height:            pic.Sequence.VerticalSize,
		TopFieldFirst:     pic.TopFieldFirst,
		TemporalReference: pic.TemporalReference,
		FramePeriod:       pic.Sequence.FramePeriod(),
		PTS:               src.PTS,
		DTS:               src.DTS,
		Slices:            s.slices,
	}
	s.current = src
	start := time.Now()
	s.result, err = s.estimator.Estimate(&p)
	s.estimateTime += time.Since(start)
	s.current = nil
	clear(s.slices)
	if err != nil {
		err = fmt.Errorf("picture %d: %w", src.DecodeIndex, err)
		return
	}
	s.estimated++
	s.index = src.DecodeIndex
	return
}

// inspect is the inspect.Func of the Estimator.
func (s *session) inspect(in *inspect.Input) {
	s.network++
	if s.dump != nil && s.current != nil {
		s.dump.err = errors.Join(s.dump.err, s.dump.add(s.current, in))
	}
}

// visit is Options.Visit: it checks the result of the picture against the
// tracking of m2vcdata and writes it.
func (s *session) visit(p *extract.Picture) (err error) {
	r := &s.result
	if s.index != p.DecodeIndex {
		err = errors.Join(ErrMismatch, fmt.Errorf("picture %d was written, but the last one estimated is %d", p.DecodeIndex, s.index))
		return
	}
	o := p.Output
	switch {
	case r.Displayed != o.Displayed:
		err = fmt.Errorf("picture %d: displayed %v, m2vcdata %v", p.DecodeIndex, r.Displayed, o.Displayed)
	case !equal(r.Lost.Values, o.Lost):
		err = fmt.Errorf("picture %d: lost macroblocks differ", p.DecodeIndex)
	case !equal(r.Reach.Values, o.Reach):
		err = fmt.Errorf("picture %d: reach differs", p.DecodeIndex)
	}
	if err != nil {
		err = errors.Join(ErrMismatch, err)
		return
	}
	if s.visible == nil {
		s.width, s.height = r.Visible.Width, r.Visible.Height
		if s.visible, err = npz.NewStream(s.config.tmp, npz.F2, []int{s.height, s.width}, s.config.level); err != nil {
			return
		}
	}
	s.halves = s.halves[:0]
	for _, v := range r.Visible.Values {
		s.halves = append(s.halves, npz.NewFloat16(v))
	}
	if _, err = s.visible.Write(npz.Append(nil, s.halves...)); err != nil {
		return
	}
	s.pts = append(s.pts, p.PTS)
	s.decodeIndex = append(s.decodeIndex, int32(p.DecodeIndex))
	s.displayed = append(s.displayed, r.Displayed)
	s.types = append(s.types, uint8(r.CodingType))
	return
}

// equal reports whether the map values are 1 where flags are set and 0
// elsewhere.
func equal(values []float32, flags []bool) (ok bool) {
	ok = len(values) == len(flags)
	for i := 0; ok && i < len(values); i++ {
		want := float32(0)
		if flags[i] {
			want = 1
		}
		ok = values[i] == want
	}
	return
}

// meta returns the meta JSON of the archives.
func (s *session) meta(counts extract.Counts) (m map[string]any) {
	m = versions()
	weightsFile := s.config.weights
	if weightsFile == "" {
		weightsFile = "embedded"
	}
	m["schema"] = Schema
	m["input"] = s.config.input
	m["weights"] = weightsFile
	m["weights_sha256"] = s.digest
	m["threshold"] = s.header.Threshold
	m["model"] = s.header
	m["recurrent"] = s.header.Channels == feature.Channels
	m["feature_schema"] = feature.Schema
	m["parallelism"] = s.config.parallelism
	m["width"], m["height"] = s.width, s.height
	m["counts"] = counts
	m["pictures"] = map[string]int{"written": len(s.pts), "estimated": s.estimated, "network": s.network, "skipped": s.skipped}
	m["timings"] = map[string]float64{
		"estimate_s":     s.estimateTime.Seconds(),
		"ms_per_picture": 1e3 * s.estimateTime.Seconds() / float64(max(s.estimated, 1)),
	}
	m["gomaxprocs"] = runtime.GOMAXPROCS(0)
	return
}

// write writes the archive of the estimates.
func (s *session) write(z *npz.Writer, meta map[string]any) (err error) {
	n := len(s.pts)
	if err = npz.AddValues(z, "pts", []int{n}, s.pts); err != nil {
		return
	}
	if err = npz.AddValues(z, "decode_index", []int{n}, s.decodeIndex); err != nil {
		return
	}
	if err = npz.AddValues(z, "displayed", []int{n}, s.displayed); err != nil {
		return
	}
	if err = npz.AddValues(z, "coding_type", []int{n}, s.types); err != nil {
		return
	}
	if err = z.AddStream("visible", s.visible); err != nil {
		return
	}
	err = addMeta(z, meta)
	return
}

// addMeta adds the meta JSON to an archive.
func addMeta(z *npz.Writer, meta map[string]any) (err error) {
	data, err := json.Marshal(meta)
	if err != nil {
		return
	}
	err = npz.AddValues(z, "meta", []int{len(data)}, data)
	return
}

// writeArchive writes an archive with fill, compressed with the given Deflate
// level, to a temporary file that replaces output when it is complete.
func writeArchive(output string, level int, fill func(z *npz.Writer) (err error)) (err error) {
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
	z := npz.NewWriter(out, level)
	if err = fill(z); err != nil {
		return
	}
	if err = z.Close(); err != nil {
		return
	}
	done = true
	if err = out.Close(); err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
		return
	}
	// os.CreateTemp creates the file readable by its owner only.
	if err = os.Chmod(out.Name(), 0o644); err == nil {
		err = os.Rename(out.Name(), output)
	}
	if err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
	}
	return
}

// dumper collects the network inputs of the chosen pictures.
type dumper struct {
	// count is the number of pictures to dump if pts is nil.
	count int
	// pts holds the chosen presentation time stamps; found those dumped.
	pts   map[int64]bool
	found map[int64]bool
	// dir is the directory of the temporary files.
	dir string
	// width and height are the size of the dumped pictures.
	width, height int
	// streams hold x, s, mask and p; the other arrays are collected.
	streams     []*npz.Stream
	ptsList     []int64
	decodeIndex []int32
	types       []uint8
	// otherSize counts the chosen pictures not dumped for their size.
	otherSize int
	// err is the first error of add.
	err error
}

// add dumps the network input of a picture if it is chosen.
func (d *dumper) add(src *extract.Source, in *inspect.Input) (err error) {
	chosen := d.pts[src.PTS]
	if d.pts == nil {
		chosen = len(d.ptsList) < d.count
	}
	if !chosen {
		return
	}
	if d.streams == nil {
		d.width, d.height = in.Width, in.Height
		for _, a := range []struct {
			dtype npz.DType
			inner []int
		}{
			{npz.F4, []int{feature.Channels, in.Height, in.Width}},
			{npz.F4, []int{feature.Scalars}},
			{npz.B1, []int{in.Height, in.Width}},
			{npz.F4, []int{in.Height, in.Width}},
		} {
			var stream *npz.Stream
			if stream, err = npz.NewStream(d.dir, a.dtype, a.inner, 1); err != nil {
				return
			}
			d.streams = append(d.streams, stream)
		}
	}
	if in.Width != d.width || in.Height != d.height {
		d.otherSize++
		return
	}
	for i, row := range [][]byte{npz.Append(nil, in.X...), npz.Append(nil, in.S...), npz.Append(nil, in.Mask...), npz.Append(nil, in.P...)} {
		if _, err = d.streams[i].Write(row); err != nil {
			return
		}
	}
	d.ptsList = append(d.ptsList, src.PTS)
	d.decodeIndex = append(d.decodeIndex, int32(src.DecodeIndex))
	d.types = append(d.types, uint8(src.Picture.Syntax.CodingType))
	d.found[src.PTS] = true
	return
}

// missing returns the chosen time stamps that were not dumped.
func (d *dumper) missing() (out []int64) {
	out = []int64{}
	for pts := range d.pts {
		if !d.found[pts] {
			out = append(out, pts)
		}
	}
	slices.Sort(out)
	return
}

// write writes the archive of the dumped inputs.
func (d *dumper) write(z *npz.Writer, s *session, meta map[string]any) (err error) {
	if err = d.err; err != nil {
		return
	}
	if d.streams == nil {
		err = errors.New("no picture to dump ran the network")
		return
	}
	for i, name := range []string{"x", "s", "mask", "p"} {
		if err = z.AddStream(name, d.streams[i]); err != nil {
			return
		}
	}
	n := len(d.ptsList)
	if err = npz.AddValues(z, "pts", []int{n}, d.ptsList); err != nil {
		return
	}
	if err = npz.AddValues(z, "decode_index", []int{n}, d.decodeIndex); err != nil {
		return
	}
	if err = npz.AddValues(z, "coding_type", []int{n}, d.types); err != nil {
		return
	}
	m := map[string]any{}
	maps.Copy(m, meta)
	m["tool"] = "m2vcrun -dump"
	m["width"], m["height"] = d.width, d.height
	m["channels"] = feature.ChannelNames
	m["scalars"] = feature.ScalarNames
	m["model_channels"], m["model_scalars"] = s.header.Channels, s.header.Scalars
	m["missing"] = d.missing()
	m["other_size"] = d.otherSize
	err = addMeta(z, m)
	return
}

// remove deletes the temporary files.
func (d *dumper) remove() (err error) {
	for _, stream := range d.streams {
		err = errors.Join(err, stream.Remove())
	}
	return
}

// parseList parses a comma-separated list of integers, or the integers of a
// file, one per line, if s is @file. It returns nil for an empty s.
func parseList(s string) (set map[int64]bool, err error) {
	if s == "" {
		return
	}
	var items []string
	if name, ok := strings.CutPrefix(s, "@"); ok {
		var data []byte
		if data, err = os.ReadFile(name); err != nil {
			return
		}
		items = strings.Split(string(data), "\n")
	} else {
		items = strings.Split(s, ",")
	}
	set = map[int64]bool{}
	for _, item := range items {
		if item = strings.TrimSpace(item); item == "" {
			continue
		}
		var v int64
		if v, err = strconv.ParseInt(item, 10, 64); err != nil {
			return
		}
		set[v] = true
	}
	return
}

// versions returns the entries of the meta JSON that describe the binary:
// the Go version and the versions of the modules, with the commit of the
// m2vconceal working tree it was built from and whether it had uncommitted
// changes.
func versions() (m map[string]any) {
	m = map[string]any{"tool": "m2vcrun", "go": runtime.Version()}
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
