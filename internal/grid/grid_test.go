package grid_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// write writes a slice that begins at column with the given macroblocks.
func write(p m2vsyntax.Picture, quantiser uint32, column int, mbs ...testMB) (w *sliceWriter) {
	w = newSliceWriter(p, quantiser)
	for _, mb := range mbs {
		w.add(column, mb)
	}
	return
}

// skip is a skipped macroblock.
var skip = testMB{skipped: true}

// intra is an intra macroblock.
var intra = testMB{intra: true}

// field returns a field predicted macroblock with the vectors [r] and field
// selects [r] of one direction.
func field(s int, top m2vsyntax.MotionVector, topSelect uint8, bottom m2vsyntax.MotionVector, bottomSelect uint8) (mb testMB) {
	mb.prediction = m2vsyntax.FieldPrediction
	mb.forward, mb.backward = s == m2vsyntax.Forward, s == m2vsyntax.Backward
	mb.vectors[0][s], mb.vectors[1][s] = top, bottom
	mb.fieldSelect[0][s], mb.fieldSelect[1][s] = topSelect, bottomSelect
	return
}

func TestSliceWriter(t *testing.T) {
	t.Parallel()

	p, b := testPicture(m2vsyntax.PictureP, 90), testPicture(m2vsyntax.PictureB, 90)
	dualPrime := testMB{forward: true, prediction: m2vsyntax.DualPrime, dmVector: [2]int8{1, -1}}
	dualPrime.vectors[0][m2vsyntax.Forward] = mv(3, -5)
	both := field(m2vsyntax.Forward, mv(7, -3), 1, mv(-2, 4), 0)
	both.backward = true
	both.vectors[0][m2vsyntax.Backward], both.vectors[1][m2vsyntax.Backward] = mv(1, 1), mv(-9, -2)
	both.fieldSelect[0][m2vsyntax.Backward] = 1
	testcases := []struct {
		name    string
		picture m2vsyntax.Picture
		column  int
		mbs     []testMB
	}{
		{
			name: "P frame vectors and skips", picture: p,
			mbs: []testMB{frame(new(mv(2, -3)), nil), skip, skip, frame(new(mv(5, 1)), nil), frame(new(mv(5, 1)), nil)},
		},
		{
			name: "P intra between predicted", picture: p, column: 10,
			mbs: []testMB{frame(new(mv(-17, 30)), nil), intra, frame(new(mv(-17, 30)), nil)},
		},
		{
			name: "P field and dual prime", picture: p, column: 40,
			mbs: []testMB{field(m2vsyntax.Forward, mv(4, -3), 1, mv(5, 2), 0), dualPrime, skip, frame(new(mv(-64, 63)), nil)},
		},
		{
			name: "P vectors at the ends of the range", picture: p, column: 89,
			mbs: []testMB{frame(new(mv(-64, 63)), nil)},
		},
		{
			name: "B directions with inherited skips", picture: b,
			mbs: []testMB{frame(new(mv(3, 2)), new(mv(-6, -4))), skip, frame(nil, new(mv(1, 0))), skip, skip, frame(new(mv(0, 1)), nil)},
		},
		{
			name: "B skip behind field", picture: b, column: 5,
			mbs: []testMB{field(m2vsyntax.Backward, mv(-3, 3), 0, mv(-3, -1), 1), skip, both, intra, frame(new(mv(2, 2)), nil)},
		},
		{
			name: "B after an address escape", picture: b, column: 70,
			mbs: []testMB{intra, frame(new(mv(-1, -1)), new(mv(1, 1))), skip},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			mbs := tc.mbs
			if mbs[len(mbs)-1].skipped {
				mbs = append(mbs[:len(mbs):len(mbs)], frame(new(mv(0, 0)), nil))
			}
			w := write(tc.picture, 4, tc.column, mbs...)
			var s m2vsyntax.Slice
			err := s.Parse(w.bytes(), tc.picture)
			assert.NoError(t, err)
			assert.Equal(t, w.want, s.Macroblocks)
			assert.Equal(t, tc.column, s.FirstColumn)
			assert.Equal(t, tc.column+len(mbs)-1, s.LastColumn)
		})
	}
}

// fill notes the columns first to last of a row that a slice fills.
type fill struct {
	// slice is the index of the slice in the test picture.
	slice int
	// first and last are the columns it fills.
	first, last int
}

// testSlice is a slice of a test picture.
type testSlice struct {
	// row is the macroblock row of the slice.
	row int
	// intact is Slice.Intact.
	intact bool
	// w has written the slice.
	w *sliceWriter
	// data replaces the data of w if it is not nil.
	data []byte
}

// gridMB converts what m2vsyntax finds into what Build should report.
func gridMB(m m2vsyntax.Macroblock) (mb grid.MB) {
	mb = grid.MB{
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
	return
}

func TestBuild(t *testing.T) {
	t.Parallel()

	const width, height = 4, 3
	p, b := testPicture(m2vsyntax.PictureP, width), testPicture(m2vsyntax.PictureB, width)
	still := frame(new(mv(0, 0)), nil)
	row0 := write(p, 7, 0, frame(new(mv(2, -3)), nil), skip, skip, frame(new(mv(5, 1)), nil))
	left := write(p, 9, 0, intra, frame(new(mv(-4, 0)), nil))
	right := write(p, 12, 2, still, field(m2vsyntax.Forward, mv(4, -3), 1, mv(5, 2), 0))
	head := write(p, 3, 0, still, still, still)
	tail := write(p, 21, 1, frame(new(mv(8, 8)), nil), frame(new(mv(8, 8)), nil), frame(new(mv(1, 1)), nil))
	full := write(p, 5, 0, still, still, still, still)
	bRow := write(b, 6, 0, frame(new(mv(3, 2)), new(mv(-6, -4))), skip, field(m2vsyntax.Backward, mv(-3, 3), 0, mv(-3, -1), 1), intra)
	dual := testMB{forward: true, prediction: m2vsyntax.DualPrime, dmVector: [2]int8{-1, 0}}
	dual.vectors[0][m2vsyntax.Forward] = mv(-2, 6)
	dualRow := write(p, 30, 1, dual, skip, still)
	cut := full.bytes()[:len(full.bytes())/2]
	trailing := append(append([]byte{}, full.bytes()...), 0x00, 0x40)
	testcases := []struct {
		name      string
		picture   m2vsyntax.Picture
		slices    []testSlice
		fills     []fill
		quantiser []uint8
		lostRows  int
		intact    int
	}{
		{
			name: "no slices", picture: p,
			quantiser: []uint8{0, 0, 0}, lostRows: 3, intact: 0,
		},
		{
			name: "full row, split row, missing row", picture: p,
			slices:    []testSlice{{row: 0, intact: true, w: row0}, {row: 1, intact: true, w: left}, {row: 1, intact: true, w: right}},
			fills:     []fill{{0, 0, 3}, {1, 0, 1}, {2, 2, 3}},
			quantiser: []uint8{7, 9, 0}, lostRows: 1, intact: 8,
		},
		{
			name: "earlier slice wins where slices overlap", picture: p,
			slices:    []testSlice{{row: 2, intact: true, w: head}, {row: 2, intact: true, w: tail}},
			fills:     []fill{{0, 0, 2}, {1, 3, 3}},
			quantiser: []uint8{0, 0, 3}, lostRows: 2, intact: 4,
		},
		{
			name: "slices that are not intact are ignored", picture: p,
			slices:    []testSlice{{row: 0, intact: false, w: full}, {row: 0, intact: true, w: tail}, {row: 1, intact: false, w: full}},
			fills:     []fill{{1, 1, 3}},
			quantiser: []uint8{21, 0, 0}, lostRows: 3, intact: 3,
		},
		{
			name: "slices that do not parse are ignored as a whole", picture: p,
			slices: []testSlice{
				{row: 0, intact: true, w: full, data: []byte{0x00, 0x00}},
				{row: 0, intact: true, w: full, data: cut},
				{row: 0, intact: true, w: full, data: trailing},
				{row: 0, intact: true, w: full, data: []byte{}},
				{row: 0, intact: true, w: tail},
				{row: 1, intact: true, w: full, data: cut},
			},
			fills:     []fill{{4, 1, 3}},
			quantiser: []uint8{21, 0, 0}, lostRows: 3, intact: 3,
		},
		{
			name: "rows out of range are ignored", picture: p,
			slices:    []testSlice{{row: -1, intact: true, w: full}, {row: height, intact: true, w: full}, {row: 1, intact: true, w: full}},
			fills:     []fill{{2, 0, 3}},
			quantiser: []uint8{0, 5, 0}, lostRows: 2, intact: 4,
		},
		{
			name: "all rows", picture: p,
			slices:    []testSlice{{row: 2, intact: true, w: full}, {row: 0, intact: true, w: row0}, {row: 1, intact: true, w: full}},
			fills:     []fill{{0, 0, 3}, {1, 0, 3}, {2, 0, 3}},
			quantiser: []uint8{7, 5, 5}, lostRows: 0, intact: 12,
		},
		{
			name: "B picture", picture: b,
			slices:    []testSlice{{row: 1, intact: true, w: bRow}},
			fills:     []fill{{0, 0, 3}},
			quantiser: []uint8{0, 6, 0}, lostRows: 2, intact: 4,
		},
		{
			name: "dual prime", picture: p,
			slices:    []testSlice{{row: 0, intact: true, w: dualRow}},
			fills:     []fill{{0, 1, 3}},
			quantiser: []uint8{30, 0, 0}, lostRows: 3, intact: 3,
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			in := grid.Input{Syntax: tc.picture, MBHeight: height}
			for _, s := range tc.slices {
				data := s.data
				if data == nil {
					data = s.w.bytes()
				}
				in.Slices = append(in.Slices, grid.Slice{Row: s.row, Data: data, Intact: s.intact})
			}
			want := grid.Grid{Width: width, Height: height, MBs: make([]grid.MB, width*height)}
			for i := range want.MBs {
				want.MBs[i].Lost = true
			}
			for _, f := range tc.fills {
				s := tc.slices[f.slice]
				first := s.w.want[0].Column
				for c := f.first; c <= f.last; c++ {
					want.MBs[s.row*width+c] = gridMB(s.w.want[c-first])
				}
			}
			want.Quantiser, want.LostRows, want.Intact = tc.quantiser, tc.lostRows, tc.intact
			g, err := grid.Build(in)
			assert.NoError(t, err)
			assert.Equal(t, want, g)
		})
	}
}

func TestBuild_Values(t *testing.T) {
	t.Parallel()

	p := testPicture(m2vsyntax.PictureP, 3)
	p.ConcealmentMotionVectors = false
	g, err := grid.Build(grid.Input{Syntax: p, MBHeight: 1, Slices: []grid.Slice{
		{Row: 0, Intact: true, Data: write(p, 17, 0, frame(new(mv(0, 0)), nil), skip, intra).bytes()},
	}})
	assert.NoError(t, err)
	// address 1 (1 bit), MC Not Coded (3), frame_motion_type (2), two
	// motion_code 0 (1 each).
	assert.Equal(t, grid.MB{Forward: true, Prediction: m2vsyntax.FramePrediction, Bits: 8}, *g.At(0, 0))
	assert.Equal(t, grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}, *g.At(1, 0))
	// address 2 (3 bits), Intra (5), dct_type (1), four luminance blocks
	// of 3+2 bits and two chrominance blocks of 2+2 bits.
	assert.Equal(t, grid.MB{Intra: true, Coded: true, Bits: 3 + 5 + 1 + 4*5 + 2*4}, *g.At(2, 0))
	assert.Equal(t, []uint8{17}, g.Quantiser)
}

func TestBuild_ConcealmentVectors(t *testing.T) {
	t.Parallel()

	// An intra macroblock with concealment_motion_vectors: address 1,
	// Intra, dct_type 0, a zero vector (two motion_code 0), marker_bit,
	// and blocks of a DC of size 0.
	w := &bitWriter{}
	w.write(9, 5)
	w.flag(false)
	w.code(addressIncrements[1])
	w.code(macroblockTypes[m2vsyntax.PictureI][mbType{intra: true}])
	w.flag(false)
	w.code(motionCodes[1])
	w.flag(false) // +1 horizontally
	w.code(motionCodes[0])
	w.flag(true) // marker_bit
	for i := range 6 {
		if i < 4 {
			w.code(lumaDCSizeZero)
		} else {
			w.code(chromaDCSizeZero)
		}
		w.code(endOfBlock)
	}
	picture := testPicture(m2vsyntax.PictureI, 1)
	picture.FCode = [2][2]uint8{{1, 1}, {15, 15}}
	picture.ConcealmentMotionVectors = true
	var s m2vsyntax.Slice
	assert.NoError(t, s.Parse(w.data, picture))
	assert.Equal(t, mv(1, 0), s.Macroblocks[0].Vectors[0][m2vsyntax.Forward])
	g, err := grid.Build(grid.Input{Syntax: picture, MBHeight: 1, Slices: []grid.Slice{{Row: 0, Intact: true, Data: w.data}}})
	assert.NoError(t, err)
	assert.Equal(t, grid.MB{Intra: true, Coded: true, Bits: s.Macroblocks[0].End - s.Macroblocks[0].Start}, *g.At(0, 0))
}

func TestBuild_Unsupported(t *testing.T) {
	t.Parallel()

	valid := testPicture(m2vsyntax.PictureP, 90)
	testcases := []struct {
		name   string
		modify func(in *grid.Input)
		want   bool
	}{
		{name: "valid", modify: func(in *grid.Input) {}, want: false},
		{name: "largest", modify: func(in *grid.Input) { in.Syntax.MBWidth, in.MBHeight = grid.MaxWidth, grid.MaxHeight }, want: false},
		{name: "smallest", modify: func(in *grid.Input) { in.Syntax.MBWidth, in.MBHeight = 1, 1 }, want: false},
		{name: "top field", modify: func(in *grid.Input) { in.Syntax.Structure = m2vsyntax.TopField }, want: true},
		{name: "bottom field", modify: func(in *grid.Input) { in.Syntax.Structure = m2vsyntax.BottomField }, want: true},
		{name: "no structure", modify: func(in *grid.Input) { in.Syntax.Structure = 0 }, want: true},
		{name: "4:2:2", modify: func(in *grid.Input) { in.Syntax.ChromaFormat = m2vsyntax.Chroma422 }, want: true},
		{name: "4:4:4", modify: func(in *grid.Input) { in.Syntax.ChromaFormat = m2vsyntax.Chroma444 }, want: true},
		{name: "no coding type", modify: func(in *grid.Input) { in.Syntax.CodingType = 0 }, want: true},
		{name: "D picture", modify: func(in *grid.Input) { in.Syntax.CodingType = 4 }, want: true},
		{name: "width 0", modify: func(in *grid.Input) { in.Syntax.MBWidth = 0 }, want: true},
		{name: "width too large", modify: func(in *grid.Input) { in.Syntax.MBWidth = grid.MaxWidth + 1 }, want: true},
		{name: "height 0", modify: func(in *grid.Input) { in.MBHeight = 0 }, want: true},
		{name: "height negative", modify: func(in *grid.Input) { in.MBHeight = -1 }, want: true},
		{name: "height too large", modify: func(in *grid.Input) { in.MBHeight = grid.MaxHeight + 1 }, want: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			in := grid.Input{Syntax: valid, MBHeight: 68}
			tc.modify(&in)
			g, err := grid.Build(in)
			if !tc.want {
				assert.NoError(t, err)
				assert.Len(t, g.MBs, in.Syntax.MBWidth*in.MBHeight)
				assert.Equal(t, in.MBHeight, g.LostRows)
				return
			}
			assert.ErrorIs(t, err, grid.ErrUnsupported)
			assert.NotEqual(t, grid.ErrUnsupported, err)
			assert.Equal(t, grid.Grid{}, g)
		})
	}
}

func TestBuild_Concurrent(t *testing.T) {
	t.Parallel()

	p := testPicture(m2vsyntax.PictureP, 4)
	data := write(p, 5, 0, frame(new(mv(1, 1)), nil), skip, skip, frame(new(mv(3, 3)), nil)).bytes()
	in := grid.Input{Syntax: p, MBHeight: 2, Slices: []grid.Slice{{Row: 1, Data: data, Intact: true}}}
	want, err := grid.Build(in)
	assert.NoError(t, err)
	for i := range 8 {
		t.Run(string(rune('a'+i)), func(t *testing.T) {
			t.Parallel()

			for range 50 {
				g, err := grid.Build(in)
				assert.NoError(t, err)
				assert.Equal(t, want, g)
			}
		})
	}
}
