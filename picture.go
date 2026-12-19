package m2vconceal

import (
	"errors"
	"fmt"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// Limits of the fields of a Picture.
const (
	// maxSliceRow is the greatest Slice.Row: slice_start_codes 0x01 to 0xAF
	// code the rows 0 to 174.
	maxSliceRow = 0xAF - 1
	// maxTemporalReference is the greatest temporal_reference, a field of
	// 10 bits.
	maxTemporalReference = 1<<10 - 1
	// maxTimestamp is the greatest time stamp, a field of 33 bits.
	maxTimestamp = int64(1)<<33 - 1
)

// Slice is one coded slice of a picture.
type Slice struct {
	// Row is the macroblock row of the slice, from 0: the last byte of its
	// slice_start_code minus 1 (slice_vertical_position - 1), so 0 to 174.
	// Slices below the picture (Row >= Picture.MBHeight) are ignored, as
	// decoders ignore them.
	Row int
	// Data holds the bytes behind the slice_start_code, up to the next start
	// code. Zero bytes at the end are allowed.
	Data []byte
	// Intact is the caller's verdict that no data of the slice was lost.
	// Slices that are not intact are ignored: their macroblocks are lost
	// unless another intact slice covers them. Slices that m2vsyntax cannot
	// parse are ignored as well.
	Intact bool
}

// Picture describes one coded frame picture. Pictures are given in decode
// order.
type Picture struct {
	// Syntax holds what the syntax of the slices depends on, as
	// m2vsyntax.Slice.Parse takes it: picture_coding_type, f_code,
	// picture_structure, the flags of the picture_coding_extension, the
	// chroma format and the width in macroblocks (mb_width).
	Syntax m2vsyntax.Picture
	// MBHeight is the number of macroblock rows of the frame: (vertical_size
	// + 15) / 16 of a progressive sequence, 2 * ((vertical_size + 31) / 32)
	// of an interlaced one, such as 68 for 1080 lines.
	MBHeight int
	// Height is vertical_size in lines, or 0 if unknown. It is checked
	// against MBHeight and otherwise informational.
	Height int
	// TopFieldFirst is top_field_first of the picture_coding_extension.
	TopFieldFirst bool
	// TemporalReference is temporal_reference. It is reported in Result.
	TemporalReference int
	// FramePeriod is the duration of a frame in 90 kHz units, as the
	// sequence's frame_rate_code and frame_rate_extension give it (3003 at
	// 29.97 frames per second), or 0 if unknown.
	FramePeriod int64
	// PTS and DTS are the presentation and decoding time stamps in 90 kHz
	// units, or -1 if unknown. See the package documentation for pictures
	// that share a PES packet.
	PTS, DTS int64
	// Slices are the slices of the picture, in the order of the stream.
	Slices []Slice
}

// check returns an error that wraps ErrInvalidPicture if p contradicts
// itself. A MBHeight above grid.MaxHeight is left to grid.Build, which
// reports it as unsupported.
func (p *Picture) check() (err error) {
	var detail string
	switch {
	case p == nil:
		detail = "no picture"
	case p.MBHeight < 1:
		detail = fmt.Sprintf("%d macroblock rows", p.MBHeight)
	case p.Height < 0 || p.MBHeight <= grid.MaxHeight && p.Height != 0 && (p.Height > 16*p.MBHeight || p.Height <= 16*p.MBHeight-32):
		detail = fmt.Sprintf("vertical size of %d lines for %d macroblock rows", p.Height, p.MBHeight)
	case p.TemporalReference < 0 || p.TemporalReference > maxTemporalReference:
		detail = fmt.Sprintf("temporal_reference %d", p.TemporalReference)
	case p.FramePeriod < 0:
		detail = fmt.Sprintf("frame period %d", p.FramePeriod)
	case !timestamp(p.PTS):
		detail = fmt.Sprintf("PTS %d", p.PTS)
	case !timestamp(p.DTS):
		detail = fmt.Sprintf("DTS %d", p.DTS)
	default:
		for i := range p.Slices {
			if row := p.Slices[i].Row; row < 0 || row > maxSliceRow {
				detail = fmt.Sprintf("slice %d in row %d", i, row)
				break
			}
		}
		if detail == "" {
			return
		}
	}
	err = errors.Join(ErrInvalidPicture, errors.New(detail))
	return
}

// timestamp reports whether t is a time stamp of 33 bits or -1 for unknown.
func timestamp(t int64) (ok bool) {
	ok = t >= -1 && t <= maxTimestamp
	return
}
