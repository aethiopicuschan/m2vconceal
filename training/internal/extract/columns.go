package extract

import (
	"encoding/binary"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// The extent of a column beyond the picture: one value, one value per
// direction, one per macroblock row, or one (or four) per macroblock.
const (
	perPicture = iota
	perDirection
	perRow
	perMB
	perMBVector
)

// column is an array of the output with one row per picture.
type column struct {
	// name is the name of the array in the archive.
	name string
	// dtype is its data type.
	dtype npz.DType
	// extent is one of perPicture to perMBVector.
	extent int
}

// The columns of the output, in the order of the archive.
var columns = []column{
	{"decode_index", npz.I4, perPicture},
	{"unit_index", npz.I4, perPicture},
	{"pts", npz.I8, perPicture},
	{"dts", npz.I8, perPicture},
	{"pts_derived", npz.B1, perPicture},
	{"coding_type", npz.U1, perPicture},
	{"tr", npz.I2, perPicture},
	{"displayed", npz.B1, perPicture},
	{"eos", npz.B1, perPicture},
	{"misref", npz.B1, perDirection},
	{"distance", npz.I1, perDirection},
	{"lost_rows", npz.I2, perPicture},
	{"intact_mbs", npz.I4, perPicture},
	{"activity", npz.I4, perPicture},
	{"activity_known", npz.B1, perPicture},
	{"b3_picture", npz.F4, perPicture},
	{"quantiser", npz.U1, perRow},
	{"lost", npz.U1, perMB},
	{"reach", npz.U1, perMB},
	{"frac", npz.F2, perMB},
	{"max", npz.F2, perMB},
	{"b3", npz.F2, perMB},
	{"intra", npz.U1, perMB},
	{"skipped", npz.U1, perMB},
	{"coded", npz.U1, perMB},
	{"fwd", npz.U1, perMB},
	{"bwd", npz.U1, perMB},
	{"field", npz.U1, perMB},
	{"mv", npz.I2, perMBVector},
	{"mvdiff", npz.I2, perMB},
	{"bits", npz.I2, perMB},
	{"src_motion", npz.F2, perMB},
	{"src_intra", npz.U1, perMB},
	{"src_lost", npz.U1, perMB},
	{"src_damage", npz.F2, perMB},
	{"prop_value", npz.F2, perMB},
	{"src_unknown", npz.B1, perPicture},
}

// inner returns the shape of a row of the column for pictures of width by
// height macroblocks.
func (c *column) inner(width int, height int) (shape []int) {
	switch c.extent {
	case perDirection:
		shape = []int{2}
	case perRow:
		shape = []int{height}
	case perMB:
		shape = []int{height, width}
	case perMBVector:
		shape = []int{height, width, 4}
	}
	return
}

// record is everything the output holds about a picture.
type record struct {
	// decodeIndex is the index of the picture among all pictures of the
	// stream in decode order, including those that are not written.
	decodeIndex int
	// unitIndex is the index of the PES packet the picture came in.
	unitIndex int
	// pts and dts are its time stamps, -1 if unknown.
	pts, dts int64
	// derived reports that pts was derived from temporal_reference.
	derived bool
	// codingType is picture_coding_type.
	codingType m2vsyntax.PictureCodingType
	// temporalReference is temporal_reference.
	temporalReference int
	// eos reports a picture of the last PES packet.
	eos bool
	// activity and activityKnown are the baseline 3 activity, and score its
	// score for the picture.
	activity      int64
	activityKnown bool
	score         float32
	// grid and output describe the picture and its damage.
	grid   *grid.Grid
	output state.Output
	// frame is the decoded frame of the picture and anchors the frames of
	// its anchors, as Picture holds them.
	frame   *pixel.Frame
	anchors [2]*pixel.Frame
}

// encoder turns records into rows of the columns, reusing its buffer.
type encoder struct {
	// buffer is reused for each row.
	buffer []byte
}

// encode returns the row of column c for record r. The result is valid up to
// the next call.
func (e *encoder) encode(c *column, r *record) (row []byte) {
	b := e.buffer[:0]
	g, o := r.grid, &r.output
	switch c.name {
	case "decode_index":
		b = npz.Append(b, int32(r.decodeIndex))
	case "unit_index":
		b = npz.Append(b, int32(r.unitIndex))
	case "pts":
		b = npz.Append(b, r.pts)
	case "dts":
		b = npz.Append(b, r.dts)
	case "pts_derived":
		b = npz.Append(b, r.derived)
	case "coding_type":
		b = npz.Append(b, uint8(r.codingType))
	case "tr":
		b = npz.Append(b, int16(r.temporalReference))
	case "displayed":
		b = npz.Append(b, o.Displayed)
	case "eos":
		b = npz.Append(b, r.eos)
	case "misref":
		b = npz.Append(b, o.Misref[0], o.Misref[1])
	case "distance":
		b = npz.Append(b, int8(o.Distance[0]), int8(o.Distance[1]))
	case "lost_rows":
		b = npz.Append(b, int16(g.LostRows))
	case "intact_mbs":
		b = npz.Append(b, int32(g.Intact))
	case "activity":
		b = npz.Append(b, int32(r.activity))
	case "activity_known":
		b = npz.Append(b, r.activityKnown)
	case "b3_picture":
		b = npz.Append(b, r.score)
	case "quantiser":
		b = npz.Append(b, g.Quantiser...)
	case "lost":
		b = appendFlags(b, o.Lost)
	case "reach":
		b = appendFlags(b, o.Reach)
	case "frac":
		b = appendHalves(b, o.Frac)
	case "max":
		b = appendHalves(b, o.Max)
	case "b3":
		b = appendHalves(b, o.Score)
	case "mv":
		for i := range g.MBs {
			v, _ := grid.FrameVectors(&g.MBs[i])
			for _, x := range v {
				b = binary.LittleEndian.AppendUint16(b, uint16(x))
			}
		}
	case "mvdiff":
		for i := range g.MBs {
			_, d := grid.FrameVectors(&g.MBs[i])
			b = binary.LittleEndian.AppendUint16(b, uint16(d))
		}
	case "bits":
		for i := range g.MBs {
			b = binary.LittleEndian.AppendUint16(b, uint16(min(g.MBs[i].Bits, feature.MaxBits)))
		}
	case "src_motion":
		b = appendHalves(b, o.SrcMotion)
	case "src_intra":
		b = appendCounts(b, o.SrcIntra, r.codingType)
	case "src_lost":
		b = appendCounts(b, o.SrcLost, r.codingType)
	case "src_damage":
		b = appendHalves(b, o.SrcDamage)
	case "prop_value":
		b = appendHalves(b, o.PropValue)
	case "src_unknown":
		b = npz.Append(b, o.SrcUnknown)
	default:
		for i := range g.MBs {
			b = npz.Append(b, mbFlag(c.name, &g.MBs[i]))
		}
	}
	e.buffer = b
	row = b
	return
}

// mbFlag returns a flag of a macroblock as 0 or 1.
func mbFlag(name string, mb *grid.MB) (v uint8) {
	var set bool
	switch name {
	case "intra":
		set = mb.Intra
	case "skipped":
		set = mb.Skipped
	case "coded":
		set = mb.Coded
	case "fwd":
		set = mb.Forward
	case "bwd":
		set = mb.Backward
	case "field":
		set = mb.Prediction == m2vsyntax.FieldPrediction || mb.Prediction == m2vsyntax.DualPrime
	}
	if set {
		v = 1
	}
	return
}

// appendFlags appends flags as bytes of 0 or 1.
func appendFlags(b []byte, flags []bool) (out []byte) {
	out = b
	for _, f := range flags {
		v := byte(0)
		if f {
			v = 1
		}
		out = append(out, v)
	}
	return
}

// appendCounts appends means over the concealment sources of a picture of
// the given type as the number of sources, a byte each: SrcIntra and SrcLost
// times state.Sources.
func appendCounts(b []byte, means []float32, t m2vsyntax.PictureCodingType) (out []byte) {
	out = b
	n := float32(state.Sources(t))
	for _, m := range means {
		out = append(out, byte(m*n+0.5))
	}
	return
}

// appendHalves appends values as half precision numbers.
func appendHalves(b []byte, values []float32) (out []byte) {
	out = b
	for _, v := range values {
		out = binary.LittleEndian.AppendUint16(out, uint16(npz.NewFloat16(v)))
	}
	return
}
