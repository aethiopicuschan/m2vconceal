// Command m2vcrun runs the Estimator of m2vconceal on the video of a
// transport stream, normally the output of tsfixer --video trim, and writes
// its estimates to a .npz archive whose rows match those of m2vcdata.
//
// Usage:
//
//	m2vcrun -i trim.ts -o pred.npz [-weights model-a.m2vcnn] [-parallelism 1]
//	        [-frames - [-frame-weights model-b.m2vcnn] [-min-paired 0.9]]
//	        [-pid 0x111] [-level 1] [-tmp dir]
//	        [-dump-features N | -dump-pts LIST] [-dump-o features.npz]
//	        [-dump-model A|B]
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
//   - model uint8 [N]: Result.Model, 0 where model A produced visible and
//     1 where model B did;
//   - meta: JSON with the threshold of model A (threshold), its header
//     without the tensors (model), the weights file and its SHA-256 digest,
//     the same for model B with -frames (threshold_b, model_b,
//     frame_weights, frame_weights_sha256), the parallelism, timings, the
//     counts of the reading and of the frames, and the versions.
//
// Without -weights, the weights of model A embedded in the module are used.
//
// With -frames, the decoded frames of the stream are read from a stream of
// the protocol M2VCFRM1 of training/internal/frames ("-" for stdin), in the
// output order of the decoder, as m2vcdata -frames reads them, and every
// picture goes to EstimateFrame or SkipFrame with its frame: model B runs
// where it can. The frames are paired with the pictures as m2vcdata pairs
// them (frames.Pairer, with no frame for a picture whose time stamp is
// ambiguous), and as a check, model B must have run for exactly the
// written pictures for which m2vcdata would have computed the pixel
// features from the same frames (displayed, with the frames of the picture
// and of both reference pictures in front of it), or m2vcrun fails. Model
// B comes from -frame-weights, or else from the module, which must embed
// it then. -frame-weights needs -weights: model A runs where model B does
// not and, with a recurrent model B, gives the values it propagates, so a
// model B of a fold goes with the model A of that fold, not with the
// embedded one, which was trained on all recordings. If fewer than
// -min-paired of the pictures whose frames were asked for got one, m2vcrun
// fails: the frames do not belong to the input, or their stream ended
// early (frames.Counts.Check).
//
// -dump-features N writes, for the first N pictures that run the network,
// and -dump-pts LIST for the pictures with the given presentation time
// stamps (comma-separated, or @file with one per line) that run it, the
// input and output of the network to the archive -dump-o, for a parity
// check against PyTorch: x float32 [M, Channels, height, width] (all
// channels of the feature package; the model uses the first ones), s float32
// [M, Scalars], mask bool [M, height, width], p float32 [M, height, width],
// pts int64 [M], decode_index int32 [M], coding_type uint8 [M] and meta.
// Only the pictures for which the model of -dump-model ran are dumped: A
// by default, and B with -frames. For model B, x and s hold all channels
// and scalars of its input (feature.LayoutB: 35 and 21) and meta.channels
// and meta.scalars name them; a chosen picture that the other model
// estimated is counted in meta.other_model.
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
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// Schema is the version of the layout of the archive, written to meta.
// Version 2 adds the array model and the meta of model B.
const Schema = 2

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
	if err := run(os.Args[1:], os.Stdin, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcrun:", err)
		os.Exit(1)
	}
}

// config holds the arguments.
type config struct {
	// input and output are the paths of the stream and of the archive.
	input, output string
	// weights is the path of the weights file of model A, empty for the
	// embedded one.
	weights string
	// frames is the path of the stream of frames, "-" for stdin, empty for
	// none; frameWeights is the path of the weights file of model B, empty
	// for the embedded one.
	frames, frameWeights string
	// stdin is the standard input, for -frames -.
	stdin io.Reader
	// minPaired is the least fraction of the pictures asked for that must
	// get a frame (frames.Counts.Check).
	minPaired float64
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
	// dumpB reports that the inputs of model B are dumped, those of model
	// A otherwise.
	dumpB bool
}

// run parses the arguments and runs the Estimator, reading frames from
// stdin with -frames -.
func run(args []string, stdin io.Reader, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcrun", flag.ContinueOnError)
	flags.SetOutput(log)
	c := config{stdin: stdin}
	flags.StringVar(&c.input, "i", "", "input transport stream (required)")
	flags.StringVar(&c.output, "o", "", "output .npz archive (required)")
	flags.StringVar(&c.weights, "weights", "", "weights file of model A (default: the embedded one)")
	flags.StringVar(&c.frames, "frames", "", `stream of decoded frames (protocol M2VCFRM1) to run model B with, "-" for stdin`)
	flags.StringVar(&c.frameWeights, "frame-weights", "", "weights file of model B, with -frames (default: the embedded one)")
	flags.Float64Var(&c.minPaired, "min-paired", frames.DefaultMinPaired, "least fraction of the pictures asked for that must get a frame, with -frames, 0 for any")
	dumpModel := flags.String("dump-model", "", "model whose inputs are dumped, A or B (default: B with -frames, A otherwise)")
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
	case c.frameWeights != "" && c.frames == "":
		err = errors.New("-frame-weights goes with -frames")
	case c.frameWeights != "" && c.weights == "":
		err = errors.New("-frame-weights needs -weights: the model A of the same fold, not the embedded one")
	case *dumpModel != "" && *dumpModel != "A" && *dumpModel != "B" || *dumpModel != "" && !dumping:
		err = errors.New("-dump-model is A or B, and goes with -dump-features or -dump-pts")
	case *dumpModel == "B" && c.frames == "":
		err = errors.New("-dump-model B needs -frames")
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
	c.dumpB = *dumpModel == "B" || *dumpModel == "" && c.frames != ""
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
	if s.pairer != nil {
		fc := s.frameCounts
		fmt.Fprintf(log, "m2vcrun: model B for %d written pictures (%d ran its network); %d frames read (%d without PTS), %d paired, %d dropped, %d left, at most %d buffered\n",
			s.modelB, s.networkB, fc.Read, fc.NoPTS, fc.Paired, fc.Dropped, fc.Left, fc.MaxBuffered)
	}
	if s.dump != nil {
		fmt.Fprintf(log, "m2vcrun: %d pictures dumped, %d chosen time stamps not found, %d chosen pictures of another size, %d of the other model\n",
			len(s.dump.ptsList), len(s.dump.missing()), s.dump.otherSize, s.dump.otherModel)
	}
	return
}

// session is the state of a run.
type session struct {
	// config holds the arguments.
	config config
	// estimator estimates the pictures; header is the header of the
	// weights of model A and digest the SHA-256 digest of the weights file,
	// empty for the embedded one; headerB and digestB are those of model
	// B, with -frames.
	estimator       *m2vconceal.Estimator
	header, headerB nn.Header
	digest, digestB string
	// pairer pairs the decoded frames with the pictures, nil without
	// -frames; frameCounts are its counts once done.
	pairer      *frames.Pairer
	frameCounts frames.Counts
	// ambiguous holds the decode indices of the pictures whose time stamp
	// is ambiguous, which get no frame.
	ambiguous map[int]bool
	// served is the frame of the picture last passed to the Estimator,
	// which extract.Run asks for next (Frame), and servedPTS its time
	// stamp, -1 if extract.Run may not ask for one.
	served    *pixel.Frame
	servedPTS int64
	// frame is the frame passed to the Estimator.
	frame m2vconceal.Frame
	// slices is a buffer of the slices of a picture.
	slices []m2vconceal.Slice
	// result is the result of the picture last estimated and index its
	// decode index, -1 if none.
	result m2vconceal.Result
	index  int
	// current is the picture being estimated, for the inspection.
	current *extract.Source
	// estimated, network and skipped count the calls of Estimate, the
	// pictures that ran the network, and the calls of Skip; networkB
	// counts those of the network of model B, and modelB the written
	// pictures that model B estimated. estimateTime is the time spent in
	// Estimate.
	estimated, network, skipped int
	networkB, modelB            int
	estimateTime                time.Duration
	// visible holds the rows of visible; pts, decodeIndex, displayed and
	// types the other columns.
	visible     *npz.Stream
	pts         []int64
	decodeIndex []int32
	displayed   []bool
	types       []uint8
	models      []uint8
	// width and height are the size of the written pictures.
	width, height int
	// halves is a buffer of a row of visible.
	halves []npz.Float16
	// dump collects the dumped network inputs, nil without dumping.
	dump *dumper
}

// estimate reads the stream and writes the archives.
func estimate(c config) (s *session, err error) {
	s = &session{config: c, index: -1, servedPTS: -1}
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
		layout, header := feature.LayoutA, s.header
		if c.dumpB {
			layout, header = feature.LayoutB, s.headerB
		}
		s.dump = &dumper{count: c.dumpCount, pts: c.dumpPTS, dir: c.tmp, found: map[int64]bool{}, modelB: c.dumpB, layout: layout, header: header}
	}
	inspect.Attach(s.estimator, s.inspect)
	in, err := os.Open(c.input)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()
	options := extract.Options{PID: c.pid, Source: s.source, Visit: s.visit}
	if c.frames != "" {
		var r io.Reader
		if r, err = c.openFrames(); err != nil {
			return
		}
		if closer, ok := r.(io.Closer); ok {
			defer func() {
				err = errors.Join(err, closer.Close())
			}()
		}
		s.pairer = frames.NewPairer(r, frames.Options{})
		// extract.Run follows the frames as m2vcdata does, from those that
		// the session hands the Estimator, for the check in visit.
		options.Frames = s
		if err = options.PrepareValues(in); err != nil {
			return
		}
		s.ambiguous = options.Ambiguous
	}
	counts, err := extract.Run(bufio.NewReaderSize(in, 1<<20), nil, options)
	if err != nil {
		return
	}
	if s.pairer != nil {
		if err = s.pairer.Drain(); err != nil {
			return
		}
		s.frameCounts = s.pairer.Counts()
		if err = s.frameCounts.Check(c.minPaired); err != nil {
			return
		}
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
			err = s.dump.write(z, meta)
			return
		})
	}
	return
}

// openFrames opens the stream of frames: stdin for "-", else the file,
// which the caller closes.
func (c config) openFrames() (r io.Reader, err error) {
	if c.frames == "-" {
		r = c.stdin
		return
	}
	r, err = os.Open(c.frames)
	return
}

// open creates the Estimator from the weights files, or the embedded
// weights. With -frames, it needs model B.
func (s *session) open() (err error) {
	options := []m2vconceal.Option{m2vconceal.WithParallelism(s.config.parallelism)}
	var option m2vconceal.Option
	if s.header, s.digest, option, err = weightsOf(s.config.weights, weights.Embedded, m2vconceal.WithWeights); err != nil {
		return
	}
	options = append(options, option)
	if s.config.frames != "" {
		if s.headerB, s.digestB, option, err = weightsOf(s.config.frameWeights, weights.EmbeddedB, m2vconceal.WithFrameWeights); err != nil {
			err = errors.Join(err, errors.New("-frames needs model B: -frame-weights, or weights embedded in the module"))
			return
		}
		options = append(options, option)
	}
	if s.estimator, err = m2vconceal.New(options...); err != nil {
		return
	}
	if s.config.frames != "" && !s.estimator.TakesFrames() {
		// The embedded model B is not the one whose header was read.
		err = errors.New("the Estimator has no model B")
	}
	return
}

// weightsOf reads the weights file at path, or takes the embedded weights
// if path is empty, and returns their header without the tensors, the
// SHA-256 digest of the file (empty for the embedded weights) and the
// option that gives them to New, made with with.
func weightsOf(path string, embedded func() (w *nn.Weights, err error), with func(r io.Reader) (o m2vconceal.Option)) (h nn.Header, digest string, o m2vconceal.Option, err error) {
	var w *nn.Weights
	if path == "" {
		if w, err = embedded(); err != nil {
			return
		}
		// New takes the embedded weights itself.
		o = with(nil)
	} else {
		var data []byte
		if data, err = os.ReadFile(path); err != nil {
			return
		}
		if w, err = nn.Parse(data); err != nil {
			return
		}
		sum := sha256.Sum256(data)
		digest = hex.EncodeToString(sum[:])
		o = with(bytes.NewReader(data))
	}
	h = w.Header
	h.Tensors = nil
	return
}

// frameOf returns the frame of a picture from the pairer, nil without
// -frames, for a picture without a time stamp, or for one whose time stamp
// is ambiguous. It asks the pairer for the frame of every picture with a
// time stamp, so that extract.Run can ask for it next (Frame).
func (s *session) frameOf(src *extract.Source) (f *m2vconceal.Frame, err error) {
	s.served, s.servedPTS = nil, -1
	if s.pairer == nil || src.PTS < 0 {
		return
	}
	p, err := s.pairer.Frame(src.PTS)
	if err != nil {
		return
	}
	s.served, s.servedPTS = p, src.PTS
	if p == nil || s.ambiguous[src.DecodeIndex] {
		return
	}
	s.frame = m2vconceal.Frame{Width: p.Width, Height: p.Height, Y: p.Y, Cb: p.Cb, Cr: p.Cr, YStride: p.YStride, CStride: p.CStride}
	f = &s.frame
	return
}

// Frame is the extract.FrameSource of extract.Run: it returns the frame
// that the pairer gave the picture last passed to the Estimator, which
// extract.Run asks for right after the session's source, if at all. Every
// call must ask for the time stamp of that picture.
func (s *session) Frame(pts int64) (f *pixel.Frame, err error) {
	if pts != s.servedPTS {
		err = errors.Join(ErrMismatch, fmt.Errorf("m2vcdata asks for the frame of PTS %d, but the Estimator got that of PTS %d", pts, s.servedPTS))
		return
	}
	f = s.served
	s.served, s.servedPTS = nil, -1
	return
}

// source is Options.Source: it passes the picture to the Estimator, with
// its frame if there is one.
func (s *session) source(src *extract.Source) (err error) {
	f, err := s.frameOf(src)
	if err != nil {
		return
	}
	if src.Skip {
		s.estimator.SkipFrame(src.PTS, src.DTS, m2vconceal.Anchor(src.Anchor), f)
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
	s.result, err = s.estimator.EstimateFrame(&p, f)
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
	if in.ModelB {
		s.networkB++
	}
	if s.dump != nil && s.current != nil {
		s.dump.err = errors.Join(s.dump.err, s.dump.add(s.current, in))
	}
}

// visit is Options.Visit: it checks the result of the picture against the
// tracking of m2vcdata, and with frames whether model B ran where m2vcdata
// would compute the pixel features, and writes it.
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
	case !equal(r.Lost, o.Lost):
		err = fmt.Errorf("picture %d: lost macroblocks differ", p.DecodeIndex)
	case !equal(r.Reach, o.Reach):
		err = fmt.Errorf("picture %d: reach differs", p.DecodeIndex)
	case (r.Model == m2vconceal.ModelB) != (s.pairer != nil && o.Displayed && pixel.Ready(p.Frame, p.Anchors[0], p.Anchors[1], p.Grid.Width, p.Grid.Height)):
		err = fmt.Errorf("picture %d: model %v, but m2vcdata has frames for model B: %v", p.DecodeIndex, r.Model, r.Model == m2vconceal.ModelA)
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
	for i := range r.Visible.Width * r.Visible.Height {
		v := float32(0)
		if r.Visible.Values != nil {
			v = r.Visible.Values[i]
		}
		s.halves = append(s.halves, npz.NewFloat16(v))
	}
	if _, err = s.visible.Write(npz.Append(nil, s.halves...)); err != nil {
		return
	}
	s.pts = append(s.pts, p.PTS)
	s.decodeIndex = append(s.decodeIndex, int32(p.DecodeIndex))
	s.displayed = append(s.displayed, r.Displayed)
	s.types = append(s.types, uint8(r.CodingType))
	s.models = append(s.models, uint8(r.Model))
	if r.Model == m2vconceal.ModelB {
		s.modelB++
	}
	return
}

// equal reports whether the map values are 1 where flags are set and 0
// elsewhere. A map without values (a picture without damage) is 0
// everywhere.
func equal(m m2vconceal.Map, flags []bool) (ok bool) {
	ok = m.Width*m.Height == len(flags) && (m.Values == nil || len(m.Values) == len(flags))
	for i := 0; ok && i < len(flags); i++ {
		want, got := float32(0), float32(0)
		if flags[i] {
			want = 1
		}
		if m.Values != nil {
			got = m.Values[i]
		}
		ok = got == want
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
	// estimator_recurrent is whether the Estimator carried its estimates
	// on (model A or model B, also an embedded B without -frames): the
	// value channel and scalar of a dump hold them then.
	m["estimator_recurrent"] = s.estimator.Recurrent()
	m["feature_schema"] = feature.Schema
	if s.pairer != nil {
		frameWeights := s.config.frameWeights
		if frameWeights == "" {
			frameWeights = "embedded"
		}
		m["frames"] = s.config.frames
		m["frame_weights"] = frameWeights
		m["frame_weights_sha256"] = s.digestB
		m["threshold_b"] = s.headerB.Threshold
		m["model_b"] = s.headerB
		m["recurrent_b"] = s.headerB.Channels == feature.LayoutB.Channels
		m["feature_schema_b"] = feature.SchemaB
		m["pixel_schema"] = pixel.Schema
		m["frame_counts"] = s.frameCounts
	}
	m["parallelism"] = s.config.parallelism
	m["width"], m["height"] = s.width, s.height
	m["counts"] = counts
	m["pictures"] = map[string]int{"written": len(s.pts), "estimated": s.estimated, "network": s.network, "skipped": s.skipped,
		"model_b": s.modelB, "network_b": s.networkB}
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
	if err = npz.AddValues(z, "model", []int{n}, s.models); err != nil {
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
	// modelB reports that the inputs of model B are dumped, those of model
	// A otherwise; layout is the layout of the inputs of that model and
	// header the header of its weights.
	modelB bool
	layout feature.Layout
	header nn.Header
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
	// otherSize counts the chosen pictures not dumped for their size, and
	// otherModel those not dumped since the other model estimated them.
	otherSize, otherModel int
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
	if in.ModelB != d.modelB {
		d.otherModel++
		return
	}
	if d.streams == nil {
		d.width, d.height = in.Width, in.Height
		for _, a := range []struct {
			dtype npz.DType
			inner []int
		}{
			{npz.F4, []int{d.layout.Channels, in.Height, in.Width}},
			{npz.F4, []int{d.layout.Scalars}},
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
func (d *dumper) write(z *npz.Writer, meta map[string]any) (err error) {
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
	m["dump_model"] = m2vconceal.ModelA.String()
	if d.modelB {
		m["dump_model"] = m2vconceal.ModelB.String()
	}
	m["feature_schema"] = d.layout.Schema
	m["channels"] = d.layout.ChannelNames()
	m["scalars"] = d.layout.ScalarNames()
	m["model_channels"], m["model_scalars"] = d.header.Channels, d.header.Scalars
	m["missing"] = d.missing()
	m["other_size"] = d.otherSize
	m["other_model"] = d.otherModel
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
