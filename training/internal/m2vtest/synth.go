package m2vtest

import (
	"math/rand/v2"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/aethiopicuschan/tsfixer/pkg/ts"
	"github.com/aethiopicuschan/tsfixer/pkg/ts/tstest"
)

// The layout of a synthetic transport stream.
const (
	// VideoPID carries the video.
	VideoPID = 0x111
	// FramePeriod is the frame period at 29.97 frames per second.
	FramePeriod = 3003
	// BasePTS is the presentation time of the first frame.
	BasePTS = 900000
)

// The damage of a synthetic stream, as probabilities.
const (
	// dropAnchor is that of a missing I or P picture (never the first one).
	dropAnchor = 0.06
	// dropB is that of a missing B picture.
	dropB = 0.05
	// splitRow is that of a row in two slices.
	splitRow = 0.3
	// dropSlice is that of a missing slice.
	dropSlice = 0.12
)

// Synthetic describes a synthetic transport stream with damage.
type Synthetic struct {
	// Seed seeds the random choices.
	Seed uint64
	// GOPs is the number of groups of pictures, Anchors the number of
	// reference pictures in each. Both are at least 1.
	GOPs, Anchors int
	// Width and Height are the size in macroblocks of horizontal_size and
	// vertical_size; Width is at least 2.
	Width, Height int
}

// Rows returns the number of macroblock rows of the pictures: the sequence
// is interlaced, so a frame picture has an even number, as 1080 lines code
// 68 rows.
func (s Synthetic) Rows() (n int) {
	n = (s.Height + 1) / 2 * 2
	return
}

// Synthesize returns a transport stream with the video of s on VideoPID,
// and the presentation time stamps of its pictures in decode order.
//
// The stream holds groups of pictures I B B P B B P ... in decode order, as
// a broadcast does, each I picture with a sequence header and an open group
// of pictures header, with frame and field predicted, skipped and intra
// coded macroblocks with random vectors at half sample positions and random
// quantisers. Damage is cut out as tsfixer's trim mode does: some slices are
// missing, so that rows or parts of rows are lost, and some pictures are
// missing entirely, so that the following pictures are predicted from the
// wrong reference picture. Everything follows from the seed.
func Synthesize(s Synthetic) (stream []byte, pts []int64) {
	y := &synthesizer{s: s, r: rand.New(rand.NewPCG(s.Seed, 0x6d327663))}
	b := tstest.NewBuilder()
	b.AddProgram(ts.Program{Number: 1, PMTPID: 0x1F0, PCRPID: VideoPID, Streams: []ts.Stream{{PID: VideoPID, Type: ts.StreamTypeMPEG2Video}}}).PSI()
	length := 3 * s.Anchors
	for g := range s.GOPs {
		start := g * length
		for i := range s.Anchors {
			tr := 3*i + 2
			t := m2vsyntax.PictureP
			if i == 0 {
				t = m2vsyntax.PictureI
			}
			for j, p := range []struct {
				t      m2vsyntax.PictureCodingType
				tr     int
				anchor bool
			}{{t, tr, true}, {m2vsyntax.PictureB, tr - 2, false}, {m2vsyntax.PictureB, tr - 1, false}} {
				first := g == 0 && i == 0 && j == 0
				drop := dropB
				if p.anchor {
					drop = dropAnchor
				}
				if !first && y.r.Float64() < drop {
					continue
				}
				es := y.picture(p.t, p.tr)
				if i == 0 && j == 0 {
					es = append(append(SequenceHeader(Sequence{Width: 16 * s.Width, Height: 16 * s.Height, FrameRateCode: 4}),
						GOPHeader(false, false)...), es...)
				}
				header := ts.PESHeader{StreamID: 0xE0, PTS: ts.Timestamp(BasePTS + int64(start+p.tr)*FramePeriod), DTS: ts.NoTimestamp, Unbounded: true}
				if p.anchor {
					header.DTS = ts.Timestamp(BasePTS + int64(start+p.tr-3)*FramePeriod)
				}
				b.PES(VideoPID, ts.PES{Header: header, Payload: es})
				pts = append(pts, int64(header.PTS))
			}
		}
	}
	stream = b.Bytes()
	return
}

// synthesizer holds the random source of a stream.
type synthesizer struct {
	// s describes the stream.
	s Synthetic
	// r is the random source.
	r *rand.Rand
}

// syntax returns the syntax of a frame picture of the stream.
func (y *synthesizer) syntax(t m2vsyntax.PictureCodingType) (p m2vsyntax.Picture) {
	p = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      y.s.Width,
		FCode:        [2][2]uint8{{15, 15}, {15, 15}},
	}
	switch t {
	case m2vsyntax.PictureP:
		p.FCode[0] = [2]uint8{3, 3}
	case m2vsyntax.PictureB:
		p.FCode = [2][2]uint8{{3, 3}, {3, 3}}
	}
	return
}

// picture returns a coded picture with some of its slices left out.
func (y *synthesizer) picture(t m2vsyntax.PictureCodingType, tr int) (es []byte) {
	p := y.syntax(t)
	es = PictureHeader(Picture{TemporalReference: tr, Syntax: p, TopFieldFirst: true})
	for row := range y.s.Rows() {
		cuts := []int{0, y.s.Width}
		if y.r.Float64() < splitRow {
			cuts = []int{0, 1 + y.r.IntN(y.s.Width-1), y.s.Width}
		}
		for k := range len(cuts) - 1 {
			slice := y.slice(p, cuts[k], cuts[k+1])
			if y.r.Float64() < dropSlice {
				continue
			}
			es = append(es, SliceElement(row, slice)...)
		}
	}
	return
}

// slice returns a slice of the macroblocks from column first up to last.
func (y *synthesizer) slice(p m2vsyntax.Picture, first int, last int) (data []byte) {
	w := NewSliceWriter(p, 1+y.r.IntN(31), first)
	previous := Intra
	for column := first; column < last; column++ {
		mb := y.macroblock(p.CodingType)
		// A slice begins and ends with a coded macroblock. A skipped
		// macroblock of a B picture repeats the prediction of the one in
		// front of it, which must not be intra coded; it is kept to frame
		// prediction here.
		canSkip := column > first && column < last-1 &&
			(p.CodingType == m2vsyntax.PictureP || !previous.Intra && previous.Prediction == m2vsyntax.FramePrediction)
		if mb.Skipped && !canSkip {
			mb = Intra
		}
		w.Add(mb)
		if !mb.Skipped {
			previous = mb
		}
	}
	data = w.Bytes()
	return
}

// macroblock returns a random macroblock of a picture of type t.
func (y *synthesizer) macroblock(t m2vsyntax.PictureCodingType) (mb MB) {
	x := y.r.Float64()
	switch {
	case t == m2vsyntax.PictureI || x < 0.08:
		mb = Intra
	case x < 0.25:
		mb = Skip
	default:
		forward, backward := true, false
		if t == m2vsyntax.PictureB {
			switch y.r.IntN(3) {
			case 0:
				backward = true
			case 1:
				forward, backward = false, true
			}
		}
		mb = MB{Forward: forward, Backward: backward, Prediction: m2vsyntax.FramePrediction}
		field := y.r.Float64() < 0.35
		if field {
			mb.Prediction = m2vsyntax.FieldPrediction
		}
		for d, used := range [2]bool{forward, backward} {
			if !used {
				continue
			}
			if !field {
				mb.Vectors[0][d] = m2vsyntax.MotionVector{X: int16(y.r.IntN(61) - 30), Y: int16(y.r.IntN(61) - 30)}
				continue
			}
			for r := range 2 {
				mb.Vectors[r][d] = m2vsyntax.MotionVector{X: int16(y.r.IntN(61) - 30), Y: int16(y.r.IntN(31) - 15)}
				mb.FieldSelect[r][d] = uint8(y.r.IntN(2))
			}
		}
	}
	return
}
