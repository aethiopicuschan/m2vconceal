// Package grid lays out what the intact slices of a coded frame picture tell
// about its macroblocks.
//
// Every macroblock starts out lost. The intact slices of the picture are
// parsed with m2vsyntax, and each one that parses without an error fills in
// the macroblocks it covers. Whatever no such slice covers stays lost: the
// decoder conceals it.
package grid

import (
	"errors"
	"fmt"
	"sync"

	"github.com/aethiopicuschan/m2vsyntax"
)

const (
	// MaxWidth is the greatest number of macroblocks in a row, the limit of
	// m2vsyntax.
	MaxWidth = 1024
	// MaxHeight is the greatest number of macroblock rows: 175 rows of 16
	// lines fit in 2800 lines, beyond which slice_vertical_position_extension
	// changes the slice syntax.
	MaxHeight = 175
)

// Slice is one coded slice.
type Slice struct {
	// Row is the macroblock row of the slice, from 0: the last byte of its
	// slice_start_code minus 1.
	Row int
	// Data holds the bytes behind the slice_start_code, up to the next start
	// code. Zero bytes at the end are allowed.
	Data []byte
	// Intact reports that no data of the slice was lost. Slices that are not
	// intact are ignored.
	Intact bool
}

// Input describes one coded frame picture.
type Input struct {
	// Syntax holds what the syntax of the slices depends on, including the
	// width of the picture in macroblocks.
	Syntax m2vsyntax.Picture
	// MBHeight is the number of macroblock rows of the picture.
	MBHeight int
	// Slices are the slices of the picture, in the order of the stream.
	Slices []Slice
}

// MB is what is known about one macroblock.
type MB struct {
	// Lost reports that no intact slice that parsed covers the macroblock.
	// All other fields are zero for a lost macroblock.
	Lost bool
	// Intra reports an intra coded macroblock.
	Intra bool
	// Skipped reports a skipped macroblock.
	Skipped bool
	// Coded reports a macroblock with coded blocks: an intra one, or one
	// with a coded_block_pattern.
	Coded bool
	// Forward reports prediction from the forward reference, as m2vsyntax
	// reports it: also set for skipped and No-MC macroblocks of P pictures.
	Forward bool
	// Backward reports prediction from the backward reference.
	Backward bool
	// Prediction is the type of prediction.
	Prediction m2vsyntax.Prediction
	// Vectors are the motion vectors [r][s] in half samples. The vertical
	// component counts half lines of the frame for frame prediction and half
	// lines of the field for field and dual prime prediction. They are zero
	// for intra macroblocks, whose concealment motion vectors are dropped.
	Vectors [2][2]m2vsyntax.MotionVector
	// FieldSelect holds motion_vertical_field_select[r][s] of a field
	// prediction.
	FieldSelect [2][2]uint8
	// DMVector is dmvector of a dual prime prediction.
	DMVector [2]int8
	// Bits is the size of the macroblock in the bitstream, End-Start. It is
	// 0 for skipped macroblocks.
	Bits int
}

// Grid is what is known about all macroblocks of a picture.
type Grid struct {
	// Width is the number of macroblocks in a row.
	Width int
	// Height is the number of macroblock rows.
	Height int
	// MBs holds the macroblocks row by row; MBs[row*Width+column]. Its length
	// is Width*Height.
	MBs []MB
	// Quantiser holds for every row the quantiser_scale_code of the first
	// intact slice of the row that parsed, or 0 if there is none.
	Quantiser []uint8
	// LostRows is the number of rows with at least one lost macroblock.
	LostRows int
	// Intact is the number of macroblocks that are not lost.
	Intact int
}

// At returns the macroblock at the given column and row.
func (g *Grid) At(column int, row int) (mb *MB) {
	mb = &g.MBs[row*g.Width+column]
	return
}

// slices holds parsers to reuse, so that Build does not allocate the
// macroblocks of every slice anew.
var slices = sync.Pool{New: func() any { return new(m2vsyntax.Slice) }}

// Build parses the intact slices of a picture and lays out its macroblocks.
// It returns an error that wraps ErrUnsupported if the picture is no frame
// picture of the 4:2:0 format with a picture coding type of I, P or B, or if
// its size is out of range. Slices that cannot be parsed, that are not
// intact, or whose row is out of range only leave their macroblocks lost.
// Where slices overlap, the earlier one wins.
func Build(in Input) (g Grid, err error) {
	err = BuildInto(&g, in)
	return
}

// BuildInto is Build into g, reusing the buffers of g, so that building
// grids of one size does not allocate. What g held before is lost, also
// when it returns an error.
func BuildInto(g *Grid, in Input) (err error) {
	if err = Check(in); err != nil {
		return
	}
	width, height := in.Syntax.MBWidth, in.MBHeight
	*g = Grid{
		Width:     width,
		Height:    height,
		MBs:       resize(g.MBs, width*height),
		Quantiser: resize(g.Quantiser, height),
	}
	for i := range g.MBs {
		g.MBs[i].Lost = true
	}
	s := slices.Get().(*m2vsyntax.Slice)
	defer slices.Put(s)
	for i := range in.Slices {
		slice := &in.Slices[i]
		if !slice.Intact || slice.Row < 0 || slice.Row >= height || s.Parse(slice.Data, in.Syntax) != nil {
			continue
		}
		g.fill(slice, s)
	}
	for row := range height {
		lost := false
		for _, mb := range g.MBs[row*width : (row+1)*width] {
			if mb.Lost {
				lost = true
				continue
			}
			g.Intact++
		}
		if lost {
			g.LostRows++
		}
	}
	return
}

// resize returns s with length n and all elements zero, reallocated if its
// capacity is smaller.
func resize[T any](s []T, n int) (out []T) {
	if cap(s) < n {
		s = make([]T, n)
	}
	out = s[:n]
	clear(out)
	return
}

// Check returns the error of Build for a picture out of the scope of Build,
// nil for one that Build takes. It does not look at the slices.
func Check(in Input) (err error) {
	p := &in.Syntax
	var detail string
	switch {
	case p.CodingType < m2vsyntax.PictureI || p.CodingType > m2vsyntax.PictureB:
		detail = fmt.Sprintf("picture_coding_type %d", p.CodingType)
	case p.Structure != m2vsyntax.FramePicture:
		detail = fmt.Sprintf("picture_structure %d is not a frame picture", p.Structure)
	case p.ChromaFormat != m2vsyntax.Chroma420:
		detail = fmt.Sprintf("chroma_format %d is not 4:2:0", p.ChromaFormat)
	case p.MBWidth < 1 || p.MBWidth > MaxWidth:
		detail = fmt.Sprintf("%d macroblocks in a row", p.MBWidth)
	case in.MBHeight < 1 || in.MBHeight > MaxHeight:
		detail = fmt.Sprintf("%d macroblock rows", in.MBHeight)
	default:
		return
	}
	err = errors.Join(ErrUnsupported, errors.New(detail))
	return
}

// fill enters the macroblocks of a parsed slice into its row, leaving those
// that an earlier slice filled alone.
func (g *Grid) fill(slice *Slice, s *m2vsyntax.Slice) {
	row := g.MBs[slice.Row*g.Width : (slice.Row+1)*g.Width]
	for i := range s.Macroblocks {
		m := &s.Macroblocks[i]
		mb := &row[m.Column]
		if !mb.Lost {
			continue
		}
		*mb = MB{
			Intra:       m.Intra,
			Skipped:     m.Skipped,
			Coded:       m.Coded,
			Forward:     m.MotionForward,
			Backward:    m.MotionBackward,
			Prediction:  m.Prediction,
			Vectors:     m.Vectors,
			FieldSelect: m.FieldSelect,
			DMVector:    m.DMVector,
			Bits:        m.End - m.Start,
		}
		if m.Intra {
			// Concealment motion vectors are no prediction.
			mb.Vectors = [2][2]m2vsyntax.MotionVector{}
		}
	}
	if g.Quantiser[slice.Row] == 0 {
		g.Quantiser[slice.Row] = slice.Data[0] >> 3
	}
}
