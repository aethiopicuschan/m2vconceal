// Package extract reads the video of a transport stream, normally the output
// of tsfixer's trim mode, and writes what the bitstream tells about every
// picture and macroblock to a .npz archive: the syntax, the reference
// tracking of internal/state and the baselines.
//
// The stream is demultiplexed with tsfixer's pkg/ts. Every PES packet of the
// video stream is cut into pictures with internal/es; each picture is laid
// out with internal/grid, scored with internal/baseline and passed to
// internal/state in decode order. All slices count as intact, since trim
// removes every slice that is not.
//
// Values (Options.Values), such as the labels of visible damage, can be fed
// back into the tracker for every reference picture it stores, so that the
// archive holds what a recurrent estimator sees (Output.PropValue). Values
// are found by presentation time stamp, so the pictures whose time stamp is
// ambiguous (Ambiguous) keep their reach instead.
//
// The decoded frames of the pictures (Options.Frames) can be given as
// well. Run then stores the frame of every reference picture in the tracker,
// as the Estimator of the root package does, and passes the frames of every
// picture and of its anchors to Options.Visit, for the pixel features of
// internal/pixel.
package extract

import (
	"encoding/json"
	"errors"
	"io"
	"maps"
	"slices"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/aethiopicuschan/tsfixer/pkg/ts"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
	"github.com/aethiopicuschan/m2vconceal/training/internal/es"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// Schema is the version of the layout of the archive, written to meta.
// Schema 2 added the concealment sources and the propagated values
// (src_motion, src_intra, src_lost, src_damage, prop_value, src_unknown) to
// the columns of schema 1, which are unchanged. Schema 3 has the same
// columns; the values of reference pictures with an ambiguous time stamp
// (Options.Ambiguous) are no longer set, which changes prop_value, and the
// counts gained anchors_ambiguous_pts.
const Schema = 3

// timestampModulo is the wrap-around point of a 33-bit time stamp.
const timestampModulo = int64(1) << 33

// ErrNoVideo reports a stream without the MPEG-2 video stream asked for.
var ErrNoVideo = errors.New("extract: no MPEG-2 video stream")

// Options configures Run.
type Options struct {
	// PID selects the video stream by its PID. A negative value selects the
	// first MPEG-2 video stream (stream_type 0x02) in PMT order.
	PID int
	// TempDir is the directory of the temporary files, os.TempDir if empty.
	TempDir string
	// Level is the Deflate compression level of the archive.
	Level int
	// Meta holds entries to add to the meta JSON, such as versions.
	Meta map[string]any
	// Values, if not nil, gives the values of the reference pictures. Run
	// passes them, set to 0 outside the Reach of the picture, to
	// Tracker.SetValues for every reference picture that the tracker
	// stores, that is written, whose time stamp is known and not in
	// Ambiguous, and that Values has a map for. The other reference
	// pictures keep their reach as values.
	Values Values
	// Ambiguous holds the decode indices of the pictures whose time stamp
	// does not tell them apart from other pictures, as Ambiguous returns
	// them. Values are not looked up for them, and they get no frame.
	Ambiguous map[int]bool
	// Frames, if not nil, gives the decoded frames of the pictures. Run
	// asks it for the frame of every picture that it steps the tracker with
	// and that is displayed, and of every picture that it passes to
	// Tracker.Skip, in decode order, if the time stamp of the picture is
	// known. A picture in Ambiguous gets no frame, although its frame is
	// asked for, so that it is used up. Run stores the frame of every
	// reference picture with Tracker.SetFrame or Tracker.SkipFrame, and
	// passes the frames to Visit (Picture.Frame and Picture.Anchors).
	Frames FrameSource
	// Visit, if not nil, is called for every picture that is written (or
	// would be written, without an archive), in decode order, after its
	// values were set. An error it returns ends Run.
	Visit func(p *Picture) (err error)
	// Source, if not nil, is called for every picture that Run passes to
	// the tracker, in decode order, before it does: for those it steps the
	// tracker with, and for those it passes to Tracker.Skip. Pictures in
	// front of the first sequence header and the second field of a pair of
	// field pictures are not passed. It lets a caller follow the stream
	// with its own tracking, such as the Estimator of the root package; for
	// a picture it steps with, Visit follows if the picture is written. An
	// error it returns ends Run.
	Source func(s *Source) (err error)
}

// FrameSource gives the decoded frames of pictures, as frames.Pairer does.
type FrameSource interface {
	// Frame returns the frame of the next picture in decode order that is
	// presented at pts, or nil if there is none. The frame must stay valid
	// until the next call.
	Frame(pts int64) (f *pixel.Frame, err error)
}

// Source is a picture as Run passes it to the tracker, for Options.Source.
// It is valid during the call only.
type Source struct {
	// DecodeIndex is the index of the picture among all pictures of the
	// stream in decode order (decode_index).
	DecodeIndex int
	// PTS and DTS are its time stamps as Run passes them to the tracker, -1
	// if unknown; a PTS may be derived (pts_derived).
	PTS, DTS int64
	// Picture is the picture as internal/es found it.
	Picture *es.Picture
	// Skip reports that Run passes the picture to Tracker.Skip with Anchor;
	// otherwise it steps the tracker with it.
	Skip   bool
	Anchor state.Anchor
}

// Picture is what Run knows about a picture, for Options.Visit. It is valid
// during the call only.
type Picture struct {
	// DecodeIndex is the index of the picture among all pictures of the
	// stream in decode order (decode_index).
	DecodeIndex int
	// PTS is its presentation time stamp, -1 if unknown.
	PTS int64
	// CodingType is picture_coding_type.
	CodingType m2vsyntax.PictureCodingType
	// Activity and ActivityKnown are those of baseline.Auto.Score.
	Activity      int64
	ActivityKnown bool
	// Grid and Output describe the picture and its damage.
	Grid   *grid.Grid
	Output *state.Output
	// Frame is the decoded frame of the picture, nil if Options.Frames is
	// nil or gave none. Anchors are the frames of its anchors A1 and A2
	// that the tracker holds (Tracker.Frames), nil where there is none.
	// They must not be changed.
	Frame   *pixel.Frame
	Anchors [2]*pixel.Frame
}

// Counts tells what Run found.
type Counts struct {
	// Units is the number of PES packets of the video stream, with split
	// pieces joined.
	Units int `json:"units"`
	// UnitsHeaderLost counts those whose PES header was lost. Their data
	// is not read.
	UnitsHeaderLost int `json:"units_headerlost"`
	// UnitsWithoutPictures counts those that hold no picture_start_code.
	UnitsWithoutPictures int `json:"units_without_pictures"`
	// UnitsWithGaps counts those in which the demultiplexer found lost
	// packets of the video stream. Trim output has none, except maybe in the
	// end-of-stream unit that trim keeps verbatim. Their slices are still
	// taken as intact, so a count above that means the input was not trim
	// output and the lost, reach and baseline arrays understate the damage.
	UnitsWithGaps int `json:"units_with_gaps"`
	// GapAtEnd reports that the last unit is one of UnitsWithGaps.
	GapAtEnd bool `json:"gap_at_end"`
	// UnitsWithSuspects counts those in which a loss on another PID, a
	// transport error or a loss of synchronization was observed. Trim output
	// can have them, since trim passes the other streams through.
	UnitsWithSuspects int `json:"units_with_suspects"`
	// Continuations counts pieces of PES packets that the demultiplexer
	// split and that were joined again.
	Continuations int `json:"continuations"`
	// Discontinuities counts PES packets with a discontinuity_indicator or a
	// PCR discontinuity in front of them. The time stamps of the pictures
	// around them may not be comparable.
	Discontinuities int `json:"discontinuities"`
	// Pictures is the number of picture_start_codes, the length of the
	// decode order that decode_index counts in.
	Pictures int `json:"pictures"`
	// NoSequence counts the pictures in front of the first
	// sequence_header. They are left out, and the decoder does not decode
	// them either.
	NoSequence int `json:"pictures_presequence"`
	// Unsupported counts pictures that cannot be described (field pictures,
	// other chroma formats, MPEG-1, missing extensions, sizes out of
	// range). They are left out and passed to Tracker.Skip.
	Unsupported int `json:"pictures_unsupported"`
	// Invalid counts pictures whose headers could not be parsed. They are
	// left out and passed to Tracker.Skip as possible reference pictures.
	Invalid int `json:"pictures_invalid"`
	// Resized counts pictures whose size in macroblocks differs from that of
	// the first written picture. They are tracked but not written.
	Resized int `json:"pictures_resized"`
	// Written is the number of pictures in the archive.
	Written int `json:"pictures_written"`
	// Stray counts slices in front of the first picture of a PES packet.
	Stray int `json:"stray_slices"`
	// InvalidHeaders counts sequence and group of pictures headers that
	// could not be parsed.
	InvalidHeaders int `json:"invalid_headers"`
	// AnchorsStored counts the reference pictures that the tracker stored,
	// those whose values can be set.
	AnchorsStored int `json:"anchors_stored"`
	// AnchorsWithValues counts those whose values were set from
	// Options.Values.
	AnchorsWithValues int `json:"anchors_with_values"`
	// AnchorsWithoutValues counts those whose values were not set although
	// Options.Values was given: they have no known PTS, an ambiguous one,
	// another size than the written pictures, or Options.Values has no map
	// for them. They keep their reach as values.
	AnchorsWithoutValues int `json:"anchors_without_values"`
	// AnchorsAmbiguous counts those of AnchorsWithoutValues whose PTS is in
	// Options.Ambiguous.
	AnchorsAmbiguous int `json:"anchors_ambiguous_pts"`
	// FramesPaired counts the pictures that got a frame from
	// Options.Frames; FramesMissing those whose frame was asked for and
	// that got none, or that have no PTS; FramesAmbiguous those whose frame
	// was asked for but dropped since their PTS is ambiguous.
	// AnchorsWithFrames counts the reference pictures whose frames the
	// tracker stored. All are 0 without Options.Frames and then left out
	// of the meta.
	FramesPaired      int `json:"frames_paired,omitempty"`
	FramesMissing     int `json:"frames_missing,omitempty"`
	FramesAmbiguous   int `json:"frames_ambiguous_pts,omitempty"`
	AnchorsWithFrames int `json:"anchors_with_frames,omitempty"`
}

// Run reads the transport stream r and writes the archive to w, or no
// archive if w is nil. It returns what it found; on error the archive is
// incomplete.
func Run(r io.Reader, w io.Writer, o Options) (c Counts, err error) {
	x := &extractor{options: o, pid: -1, tracker: state.New(), archive: w != nil}
	defer func() {
		err = errors.Join(err, x.remove())
	}()
	t := ts.NewTransformer(r, ts.Config{Select: x.selectStream})
	if _, err = io.Copy(io.Discard, t); err != nil {
		return
	}
	if err = x.err; err != nil {
		return
	}
	if x.pid < 0 {
		err = ErrNoVideo
		return
	}
	x.counts.Stray, x.counts.InvalidHeaders = x.parser.Stray(), x.parser.Invalid()
	c = x.counts
	if x.archive {
		err = x.write(w)
	}
	return
}

// pending is a PES packet held back until the next one shows whether it is
// the last.
type pending struct {
	// unit is the first piece of the packet.
	unit *ts.Unit
	// payload is the payload of all pieces.
	payload []byte
	// gaps and suspects report that a piece has Gaps or Suspects.
	gaps, suspects bool
}

// extractor is the ts.Handler of the video stream and the state of Run.
type extractor struct {
	// options are those of Run.
	options Options
	// pid is the selected PID, -1 before a stream was selected.
	pid int
	// held is the PES packet held back, or nil.
	held *pending
	// parser, auto and tracker follow the stream.
	parser  es.Parser
	auto    baseline.Auto
	tracker *state.Tracker
	// firstField reports that the previous picture was the first field of
	// an unsupported field picture pair.
	firstField bool
	// counts are those of Run.
	counts Counts
	// width, height and framePeriod are those of the first written picture;
	// sequence is its sequence.
	width, height int
	framePeriod   int64
	sequence      es.Sequence
	// archive reports that the archive is written.
	archive bool
	// opened reports that the size of the pictures is known.
	opened bool
	// streams hold the columns once the first picture is written.
	streams []*npz.Stream
	// values is the buffer of the values of a reference picture.
	values []float32
	// scan reports that the pictures are only listed in times, for
	// Ambiguous.
	scan  bool
	times []pictureTime
	// encoder encodes the rows.
	encoder encoder
	// err is the first error of the handler.
	err error
}

// selectStream selects the video stream for Config.Select.
func (x *extractor) selectStream(program ts.Program, stream ts.Stream) (h ts.Handler) {
	switch {
	case x.pid >= 0:
		if int(stream.PID) == x.pid {
			h = x
		}
	case x.options.PID >= 0:
		if int(stream.PID) == x.options.PID {
			x.pid, h = x.options.PID, x
		}
	case stream.Type == ts.StreamTypeMPEG2Video:
		x.pid, h = int(stream.PID), x
	}
	return
}

// Unit takes the next PES packet of the video stream.
func (x *extractor) Unit(u *ts.Unit, e *ts.Emitter) (err error) {
	if err = e.Keep(u); err != nil {
		return
	}
	if u.Continuation && x.held != nil {
		x.counts.Continuations++
		x.held.payload = append(slices.Clip(x.held.payload), u.Payload...)
		x.held.gaps = x.held.gaps || len(u.Gaps) > 0
		x.held.suspects = x.held.suspects || len(u.Suspects) > 0
		return
	}
	err = x.release(false)
	x.held = &pending{unit: u, payload: u.Payload, gaps: len(u.Gaps) > 0, suspects: len(u.Suspects) > 0}
	return
}

// Flush processes the PES packet held back when the stream ends or leaves.
func (x *extractor) Flush(e *ts.Emitter, reason ts.FlushReason) (err error) {
	if reason == ts.FlushPressure {
		return
	}
	err = x.release(reason == ts.FlushEndOfStream)
	return
}

// release processes the PES packet held back, if any.
func (x *extractor) release(last bool) (err error) {
	p := x.held
	if p == nil {
		return
	}
	x.held = nil
	if err = x.unit(p, last); err != nil && x.err == nil {
		x.err = err
	}
	return
}

// unit processes the pictures of a PES packet.
func (x *extractor) unit(p *pending, last bool) (err error) {
	u := p.unit
	index := x.counts.Units
	x.counts.Units++
	if u.Discontinuity || u.PCRDiscontinuity {
		x.counts.Discontinuities++
	}
	if p.gaps {
		x.counts.UnitsWithGaps++
		x.counts.GapAtEnd = last
	}
	if p.suspects {
		x.counts.UnitsWithSuspects++
	}
	if u.HeaderLost {
		x.counts.UnitsHeaderLost++
		return
	}
	pictures := x.parser.Parse(p.payload)
	if len(pictures) == 0 {
		x.counts.UnitsWithoutPictures++
	}
	pts0, dts0 := int64(-1), int64(-1)
	if u.Header.PTS.Valid() {
		pts0 = int64(u.Header.PTS)
		dts0 = int64(u.Header.DecodeTime())
	}
	for i := range pictures {
		pic := &pictures[i]
		r := record{
			decodeIndex:       x.counts.Pictures,
			unitIndex:         index,
			pts:               pts0,
			dts:               dts0,
			codingType:        pic.Syntax.CodingType,
			temporalReference: pic.TemporalReference,
			eos:               last,
		}
		x.counts.Pictures++
		if i > 0 {
			r.pts, r.dts = derive(pts0, pic.TemporalReference-pictures[0].TemporalReference, pic.Sequence.FramePeriod()), -1
			r.derived = r.pts >= 0
		}
		if x.scan {
			x.list(pic, &r)
			continue
		}
		if err = x.picture(pic, &r); err != nil {
			return
		}
	}
	return
}

// derive returns the presentation time of a picture that follows the first
// picture of a PES packet, presented at pts, by trDelta pictures in display
// order; -1 if unknown. temporal_reference wraps at 1024, so trDelta is taken
// modulo 1024 as a signed value in [-512, 511]: a B picture that follows its
// reference picture in decode order is presented before it (P5 B3 gives -2),
// and 1023 followed by 0 gives +1. The result wraps at 33 bits.
func derive(pts int64, trDelta int, period int64) (derived int64) {
	derived = -1
	if pts < 0 || period <= 0 {
		return
	}
	steps := int64((trDelta%1024 + 1024) % 1024)
	if steps >= 512 {
		steps -= 1024
	}
	derived = ((pts+steps*period)%timestampModulo + timestampModulo) % timestampModulo
	return
}

// anchor returns whether a picture that cannot be described is a reference
// picture.
func anchor(t m2vsyntax.PictureCodingType) (a state.Anchor) {
	switch t {
	case m2vsyntax.PictureI, m2vsyntax.PictureP:
		a = state.AnchorYes
	case m2vsyntax.PictureB:
		a = state.AnchorNo
	}
	return
}

// skip passes a picture that cannot be described to the tracker. The two
// fields of a pair of field pictures make one frame, which is passed once.
func (x *extractor) skip(pic *es.Picture, r *record) (err error) {
	field := pic.CodingExtension && pic.Syntax.Structure != m2vsyntax.FramePicture
	if field && x.firstField {
		x.firstField = false
		return
	}
	x.firstField = field
	a := anchor(pic.Syntax.CodingType)
	if errors.Is(pic.Err, es.ErrInvalid) {
		a = state.AnchorUnknown
	}
	if x.options.Source != nil {
		if err = x.options.Source(&Source{DecodeIndex: r.decodeIndex, PTS: r.pts, DTS: r.dts, Picture: pic, Skip: true, Anchor: a}); err != nil {
			return
		}
	}
	if x.options.Frames == nil {
		x.tracker.Skip(r.pts, r.dts, a)
		return
	}
	f, err := x.frameOf(r)
	if err != nil {
		return
	}
	if x.tracker.SkipFrame(r.pts, r.dts, a, f) {
		x.counts.AnchorsWithFrames++
	}
	return
}

// frameOf returns the frame of a picture from Options.Frames, or nil if it
// has none or its PTS is unknown or ambiguous.
func (x *extractor) frameOf(r *record) (f *pixel.Frame, err error) {
	if r.pts < 0 {
		x.counts.FramesMissing++
		return
	}
	if f, err = x.options.Frames.Frame(r.pts); err != nil {
		return
	}
	switch {
	case x.options.Ambiguous[r.decodeIndex]:
		f = nil
		x.counts.FramesAmbiguous++
	case f == nil:
		x.counts.FramesMissing++
	default:
		x.counts.FramesPaired++
	}
	return
}

// frame takes the frames of a picture that the tracker stepped, if
// Options.Frames is set: those of its anchors, and its own if it is
// displayed, which the tracker stores if it is a reference picture.
func (x *extractor) frame(r *record) (err error) {
	if x.options.Frames == nil {
		return
	}
	r.anchors[0], r.anchors[1] = x.tracker.Frames()
	if !r.output.Displayed {
		return
	}
	if r.frame, err = x.frameOf(r); err != nil || r.frame == nil {
		return
	}
	if x.tracker.SetFrame(r.frame) {
		x.counts.AnchorsWithFrames++
	}
	return
}

// picture processes one picture.
func (x *extractor) picture(pic *es.Picture, r *record) (err error) {
	switch {
	case errors.Is(pic.Err, es.ErrNoSequence):
		x.counts.NoSequence++
		return
	case errors.Is(pic.Err, es.ErrInvalid):
		x.counts.Invalid++
		err = x.skip(pic, r)
		return
	case pic.Err != nil:
		x.counts.Unsupported++
		err = x.skip(pic, r)
		return
	}
	g, buildErr := grid.Build(grid.Input{Syntax: pic.Syntax, MBHeight: pic.MBHeight, Slices: pic.Slices})
	if buildErr != nil {
		x.counts.Unsupported++
		err = x.skip(pic, r)
		return
	}
	x.firstField = false
	if x.options.Source != nil {
		if err = x.options.Source(&Source{DecodeIndex: r.decodeIndex, PTS: r.pts, DTS: r.dts, Picture: pic}); err != nil {
			return
		}
	}
	period := pic.Sequence.FramePeriod()
	r.score, r.activity, r.activityKnown = x.auto.Score(&g, pic.Syntax.CodingType, r.pts)
	r.grid = &g
	r.output = x.tracker.Step(state.Picture{
		Grid:          &g,
		CodingType:    pic.Syntax.CodingType,
		TopFieldFirst: pic.TopFieldFirst,
		PTS:           r.pts,
		DTS:           r.dts,
		FramePeriod:   period,
		Score:         r.score,
	})
	if !x.opened {
		x.opened = true
		x.width, x.height, x.framePeriod, x.sequence = g.Width, g.Height, period, pic.Sequence
		if x.archive {
			if err = x.open(); err != nil {
				return
			}
		}
	}
	if err = x.setValues(r); err != nil {
		return
	}
	if err = x.frame(r); err != nil {
		return
	}
	if g.Width != x.width || g.Height != x.height {
		x.counts.Resized++
		return
	}
	for i := range x.streams {
		if _, err = x.streams[i].Write(x.encoder.encode(&columns[i], r)); err != nil {
			return
		}
	}
	x.counts.Written++
	if x.options.Visit != nil {
		err = x.options.Visit(&Picture{
			DecodeIndex:   r.decodeIndex,
			PTS:           r.pts,
			CodingType:    r.codingType,
			Activity:      r.activity,
			ActivityKnown: r.activityKnown,
			Grid:          r.grid,
			Output:        &r.output,
			Frame:         r.frame,
			Anchors:       r.anchors,
		})
	}
	return
}

// setValues sets the values of a reference picture that the tracker stored,
// from Options.Values, masked by its reach. Pictures that are not written
// for their size have no values, since the maps have the size of the
// written ones.
func (x *extractor) setValues(r *record) (err error) {
	o, g := &r.output, r.grid
	if !o.Displayed || r.codingType == m2vsyntax.PictureB {
		return
	}
	x.counts.AnchorsStored++
	if x.options.Values == nil {
		return
	}
	x.values = slices.Grow(x.values[:0], len(o.Reach))[:len(o.Reach)]
	ok := false
	switch {
	case x.options.Ambiguous[r.decodeIndex]:
		x.counts.AnchorsAmbiguous++
	case r.pts >= 0 && g.Width == x.width && g.Height == x.height:
		if ok, err = x.options.Values.Values(r.pts, g.Width, g.Height, x.values); err != nil {
			return
		}
	}
	if !ok {
		x.counts.AnchorsWithoutValues++
		return
	}
	for i, reach := range o.Reach {
		if !reach {
			x.values[i] = 0
		}
	}
	x.tracker.SetValues(x.values)
	x.counts.AnchorsWithValues++
	return
}

// open creates the streams of the columns.
func (x *extractor) open() (err error) {
	x.streams = make([]*npz.Stream, len(columns))
	for i := range columns {
		c := &columns[i]
		if x.streams[i], err = npz.NewStream(x.options.TempDir, c.dtype, c.inner(x.width, x.height), x.options.Level); err != nil {
			return
		}
	}
	return
}

// remove deletes the temporary files.
func (x *extractor) remove() (err error) {
	for _, s := range x.streams {
		if s != nil {
			err = errors.Join(err, s.Remove())
		}
	}
	return
}

// write writes the archive: the columns, then meta.
func (x *extractor) write(w io.Writer) (err error) {
	if !x.opened {
		// No picture was written: the arrays are empty, with a size of 0
		// macroblocks.
		if err = x.open(); err != nil {
			return
		}
	}
	z := npz.NewWriter(w, x.options.Level)
	for i := range columns {
		if err = z.AddStream(columns[i].name, x.streams[i]); err != nil {
			return
		}
	}
	meta, err := x.meta()
	if err != nil {
		return
	}
	if err = npz.AddValues(z, "meta", []int{len(meta)}, meta); err != nil {
		return
	}
	err = z.Close()
	return
}

// meta returns the meta JSON.
func (x *extractor) meta() (data []byte, err error) {
	m := map[string]any{}
	maps.Copy(m, x.options.Meta)
	m["schema"] = Schema
	m["feature_schema"] = feature.Schema
	m["pid"] = x.pid
	m["width"] = x.width
	m["height"] = x.height
	m["horizontal_size"] = x.sequence.HorizontalSize
	m["vertical_size"] = x.sequence.VerticalSize
	m["progressive_sequence"] = x.sequence.Progressive
	m["frame_period"] = x.framePeriod
	m["counts"] = x.counts
	m["columns"] = columnNames()
	if data, err = json.Marshal(m); err != nil {
		err = errors.Join(err, errors.New("cannot encode meta"))
	}
	return
}

// columnNames returns the names of the columns.
func columnNames() (names []string) {
	for _, c := range columns {
		names = append(names, c.name)
	}
	return
}
