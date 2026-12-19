package m2vconceal_test

import (
	"errors"
	"fmt"
	"os"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal"
)

// The example estimates an I picture of 32x32 lines (2 by 2 macroblocks)
// whose second slice was damaged, and the P picture after it, which copies
// the I picture with zero motion. It uses a weights file with random weights
// from the tests; a real caller uses the embedded weights and New() without
// options.
func Example() {
	f, err := os.Open("testdata/nn/c8-9x7.m2vcnn")
	if err != nil {
		fmt.Println(err)
		return
	}
	defer f.Close()
	e, err := m2vconceal.New(m2vconceal.WithWeights(f))
	if err != nil {
		fmt.Println(err)
		return
	}
	header := func(t m2vsyntax.PictureCodingType) (p m2vsyntax.Picture) {
		p = m2vsyntax.Picture{
			CodingType:   t,
			Structure:    m2vsyntax.FramePicture,
			FCode:        [2][2]uint8{{3, 3}, {3, 3}},
			ChromaFormat: m2vsyntax.Chroma420,
			MBWidth:      2,
		}
		return
	}
	// The data behind the slice_start_codes: two intra macroblocks, and two
	// macroblocks predicted with a zero vector.
	intraRow := []byte{0x43, 0x4a, 0x52, 0x91, 0x16, 0x94, 0xa5, 0x22, 0x20}
	copyRow := []byte{0x42, 0x6e, 0x6c}
	pictures := []*m2vconceal.Picture{
		{
			Syntax: header(m2vsyntax.PictureI), MBHeight: 2, Height: 32, TemporalReference: 0,
			FramePeriod: 3003, PTS: 903003, DTS: 900000,
			Slices: []m2vconceal.Slice{{Row: 0, Data: intraRow, Intact: true}, {Row: 1, Data: intraRow, Intact: false}},
		},
		{
			Syntax: header(m2vsyntax.PictureP), MBHeight: 2, Height: 32, TemporalReference: 1,
			FramePeriod: 3003, PTS: 906006, DTS: 903003,
			Slices: []m2vconceal.Slice{{Row: 0, Data: copyRow, Intact: true}, {Row: 1, Data: copyRow, Intact: true}},
		},
	}
	for _, p := range pictures {
		r, err := e.Estimate(p)
		switch {
		case errors.Is(err, m2vconceal.ErrUnsupported), errors.Is(err, m2vconceal.ErrInvalidPicture):
			// The decoder still decodes the picture: account for it, as a
			// reference picture unless it is a B picture.
			anchor := m2vconceal.AnchorUnknown
			switch p.Syntax.CodingType {
			case m2vsyntax.PictureI, m2vsyntax.PictureP:
				anchor = m2vconceal.AnchorYes
			case m2vsyntax.PictureB:
				anchor = m2vconceal.AnchorNo
			}
			e.Skip(p.PTS, p.DTS, anchor)
			continue
		case err != nil:
			fmt.Println(err)
			return
		}
		outside := 0
		for i, v := range r.Visible.Values {
			if r.Reach.Values[i] == 0 && v != 0 {
				outside++
			}
		}
		fmt.Printf("picture %d (%c): lost %v, reach %v, %d estimates outside reach\n",
			r.Index, "?IPB"[r.CodingType], r.Lost.Values, r.Reach.Values, outside)
		_ = r.Visible.Mask(e.Threshold()) // the macroblocks the model calls broken
	}
	// Output:
	// picture 0 (I): lost [0 0 1 1], reach [0 0 1 1], 0 estimates outside reach
	// picture 1 (P): lost [0 0 0 0], reach [0 0 1 1], 0 estimates outside reach
}
