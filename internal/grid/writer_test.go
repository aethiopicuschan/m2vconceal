package grid_test

import (
	"github.com/aethiopicuschan/m2vsyntax"
)

// This file holds a small writer of MPEG-2 slices for the tests: P and B
// slices of frame pictures (frame_pred_frame_dct 0, 4:2:0) with skipped
// macroblocks, macroblocks that are predicted with frame, field or dual
// prime vectors and have no coded blocks, and intra macroblocks whose blocks
// hold nothing but a DC of size 0. It follows ISO/IEC 13818-2 on its own and
// notes the macroblocks a parser should find; TestSliceWriter checks it
// against m2vsyntax.

// codeword is a variable length code: the low bits bits of code.
type codeword struct {
	// code holds the code in its low bits.
	code uint32
	// bits is the length of the code.
	bits int
}

// addressIncrements is table B.1, macroblock_address_increment, by value.
var addressIncrements = [34]codeword{
	1: {0b1, 1}, 2: {0b011, 3}, 3: {0b010, 3}, 4: {0b0011, 4}, 5: {0b0010, 4},
	6: {0b00011, 5}, 7: {0b00010, 5}, 8: {0b0000111, 7}, 9: {0b0000110, 7},
	10: {0b00001011, 8}, 11: {0b00001010, 8}, 12: {0b00001001, 8}, 13: {0b00001000, 8},
	14: {0b00000111, 8}, 15: {0b00000110, 8}, 16: {0b0000010111, 10}, 17: {0b0000010110, 10},
	18: {0b0000010101, 10}, 19: {0b0000010100, 10}, 20: {0b0000010011, 10}, 21: {0b0000010010, 10},
	22: {0b00000100011, 11}, 23: {0b00000100010, 11}, 24: {0b00000100001, 11}, 25: {0b00000100000, 11},
	26: {0b00000011111, 11}, 27: {0b00000011110, 11}, 28: {0b00000011101, 11}, 29: {0b00000011100, 11},
	30: {0b00000011011, 11}, 31: {0b00000011010, 11}, 32: {0b00000011001, 11}, 33: {0b00000011000, 11},
}

// addressEscape is macroblock_escape of table B.1, which adds 33.
var addressEscape = codeword{0b00000001000, 11}

// mbType selects a row of the tables B.2 to B.4 that has no
// macroblock_quant and no coded_block_pattern.
type mbType struct {
	// intra, forward and backward are the macroblock_intra,
	// macroblock_motion_forward and macroblock_motion_backward flags.
	intra, forward, backward bool
}

// macroblockTypes are the codes of macroblock_type of the tables B.2 (I
// pictures), B.3 (P pictures) and B.4 (B pictures) for the types the writer
// uses.
var macroblockTypes = map[m2vsyntax.PictureCodingType]map[mbType]codeword{
	m2vsyntax.PictureI: {
		{intra: true}: {0b1, 1}, // Intra
	},
	m2vsyntax.PictureP: {
		{forward: true}: {0b001, 3},   // MC, Not Coded
		{intra: true}:   {0b00011, 5}, // Intra
	},
	m2vsyntax.PictureB: {
		{forward: true, backward: true}: {0b10, 2},    // Interp, Not Coded
		{backward: true}:                {0b010, 3},   // Bwd, Not Coded
		{forward: true}:                 {0b0010, 4},  // Fwd, Not Coded
		{intra: true}:                   {0b00011, 5}, // Intra
	},
}

// motionCodes is table B.10, motion_code, by magnitude and without the sign.
var motionCodes = [17]codeword{
	{0b1, 1}, {0b01, 2}, {0b001, 3}, {0b0001, 4}, {0b000011, 6}, {0b0000101, 7},
	{0b0000100, 7}, {0b0000011, 7}, {0b000001011, 9}, {0b000001010, 9}, {0b000001001, 9},
	{0b0000010001, 10}, {0b0000010000, 10}, {0b0000001111, 10}, {0b0000001110, 10},
	{0b0000001101, 10}, {0b0000001100, 10},
}

// Codes of the blocks of an intra macroblock whose blocks are all DC of size
// 0: dct_dc_size_luminance 0 (table B.12), dct_dc_size_chrominance 0 (table
// B.13), and End of Block of table B.14.
var (
	lumaDCSizeZero   = codeword{0b100, 3}
	chromaDCSizeZero = codeword{0b00, 2}
	endOfBlock       = codeword{0b10, 2}
)

// bitWriter appends bit fields, most significant bit first.
type bitWriter struct {
	// data holds the bits written so far, padded with zeros to a byte.
	data []byte
	// bits is the number of bits written.
	bits int
}

// write appends the n low bits of v.
func (w *bitWriter) write(v uint32, n int) {
	for i := n - 1; i >= 0; i-- {
		if w.bits&7 == 0 {
			w.data = append(w.data, 0)
		}
		w.data[w.bits>>3] |= byte(v>>i&1) << (7 - w.bits&7)
		w.bits++
	}
}

// flag appends a single bit.
func (w *bitWriter) flag(set bool) {
	v := uint32(0)
	if set {
		v = 1
	}
	w.write(v, 1)
}

// code appends a codeword.
func (w *bitWriter) code(c codeword) {
	w.write(c.code, c.bits)
}

// testMB describes a macroblock to write.
type testMB struct {
	// skipped writes no macroblock, but increments the address of the next.
	skipped bool
	// intra writes an intra macroblock.
	intra bool
	// forward and backward are the directions of prediction.
	forward, backward bool
	// prediction is FramePrediction, FieldPrediction or DualPrime.
	prediction m2vsyntax.Prediction
	// vectors are the vectors [r][s] as m2vsyntax reports them.
	vectors [2][2]m2vsyntax.MotionVector
	// fieldSelect is motion_vertical_field_select[r][s].
	fieldSelect [2][2]uint8
	// dmVector is dmvector of a dual prime prediction.
	dmVector [2]int8
}

// sliceWriter writes a slice and notes the macroblocks a parser should find.
type sliceWriter struct {
	// bitWriter holds the bits of the slice.
	bitWriter
	// picture is the picture the slice belongs to.
	picture m2vsyntax.Picture
	// want are the macroblocks so far, including the skipped ones.
	want []m2vsyntax.Macroblock
	// skipped is the number of skipped macroblocks not followed by a coded one.
	skipped int
	// pmv are the predictors PMV[r][s][t], vertical in half lines of the frame.
	pmv [2][2][2]int
}

// newSliceWriter returns a writer that has written the header of a slice
// with the given quantiser_scale_code.
func newSliceWriter(picture m2vsyntax.Picture, quantiser uint32) (w *sliceWriter) {
	w = &sliceWriter{picture: picture}
	w.write(quantiser, 5)
	w.flag(false) // extra_bit_slice
	return
}

// add writes a macroblock. column is that of the first macroblock of the
// slice and ignored for the others, which follow without a gap.
func (w *sliceWriter) add(column int, mb testMB) {
	if n := len(w.want); n > 0 {
		column = w.want[n-1].Column + 1
	}
	want := m2vsyntax.Macroblock{Column: column}
	if mb.skipped {
		want.Skipped = true
		want.Prediction = m2vsyntax.FramePrediction
		if w.picture.CodingType == m2vsyntax.PictureP {
			// A skipped macroblock of a P picture has a zero vector and
			// resets the predictors (7.6.6.1).
			want.MotionForward = true
			w.pmv = [2][2][2]int{}
		} else {
			// One of a B picture repeats the directions and vectors of the
			// macroblock before it (7.6.6.2).
			previous := w.want[len(w.want)-1]
			want.MotionForward, want.MotionBackward = previous.MotionForward, previous.MotionBackward
			for s, used := range [2]bool{want.MotionForward, want.MotionBackward} {
				if used {
					want.Vectors[0][s] = m2vsyntax.MotionVector{X: int16(w.pmv[0][s][0]), Y: int16(w.pmv[0][s][1])}
				}
			}
		}
		w.want = append(w.want, want)
		w.skipped++
		return
	}
	want.Start = w.bits
	for i := range w.skipped {
		skipped := &w.want[len(w.want)-1-i]
		skipped.Start, skipped.End = w.bits, w.bits
	}
	increment := w.skipped + 1
	if len(w.want) == 0 {
		increment = column + 1
	}
	for ; increment > 33; increment -= 33 {
		w.code(addressEscape)
	}
	w.code(addressIncrements[increment])
	w.skipped = 0
	w.code(macroblockTypes[w.picture.CodingType][mbType{intra: mb.intra, forward: mb.forward, backward: mb.backward}])
	if mb.intra {
		want.Intra, want.Coded = true, true
		w.flag(false) // dct_type
		w.pmv = [2][2][2]int{}
		for i := range 6 {
			if i < 4 {
				w.code(lumaDCSizeZero)
			} else {
				w.code(chromaDCSizeZero)
			}
			w.code(endOfBlock)
		}
	} else {
		want.MotionForward, want.MotionBackward = mb.forward, mb.backward
		want.Prediction = mb.prediction
		w.write(map[m2vsyntax.Prediction]uint32{
			m2vsyntax.FieldPrediction: 0b01,
			m2vsyntax.FramePrediction: 0b10,
			m2vsyntax.DualPrime:       0b11,
		}[mb.prediction], 2) // frame_motion_type
		for s, used := range [2]bool{mb.forward, mb.backward} {
			if used {
				w.vectors(mb, s, &want)
			}
		}
	}
	want.End = w.bits
	w.want = append(w.want, want)
}

// vectors writes motion_vectors(s) and updates the predictors (7.6.3.1).
func (w *sliceWriter) vectors(mb testMB, s int, want *m2vsyntax.Macroblock) {
	count := 1
	if mb.prediction == m2vsyntax.FieldPrediction {
		count = 2
	}
	field := mb.prediction != m2vsyntax.FramePrediction
	for r := range count {
		if count == 2 {
			w.write(uint32(mb.fieldSelect[r][s]), 1)
			want.FieldSelect[r][s] = mb.fieldSelect[r][s]
		}
		v := mb.vectors[r][s]
		want.Vectors[r][s] = v
		for t, value := range [2]int{int(v.X), int(v.Y)} {
			prediction := w.pmv[r][s][t]
			if field && t == 1 {
				prediction >>= 1 // DIV rounds towards minus infinity
			}
			w.difference(value-prediction, int(w.picture.FCode[s][t]))
			if mb.prediction == m2vsyntax.DualPrime {
				w.dmVector(mb.dmVector[t])
				want.DMVector[t] = mb.dmVector[t]
			}
			if field && t == 1 {
				value *= 2
			}
			w.pmv[r][s][t] = value
		}
	}
	if count == 1 {
		w.pmv[1][s] = w.pmv[0][s]
	}
}

// difference writes motion_code and motion_residual for the difference of a
// vector component from its prediction (7.6.3.1).
func (w *sliceWriter) difference(delta int, fCode int) {
	f := 1 << (fCode - 1)
	for delta < -16*f {
		delta += 32 * f
	}
	for delta > 16*f-1 {
		delta -= 32 * f
	}
	if delta == 0 {
		w.code(motionCodes[0])
		return
	}
	magnitude := max(delta, -delta) - 1
	w.code(motionCodes[magnitude/f+1])
	w.flag(delta < 0)
	w.write(uint32(magnitude%f), fCode-1)
}

// dmVector writes a component of dmvector (table B.11).
func (w *sliceWriter) dmVector(v int8) {
	switch v {
	case 0:
		w.write(0b0, 1)
	case 1:
		w.write(0b10, 2)
	default:
		w.write(0b11, 2)
	}
}

// bytes returns the slice, padded with zero bits to a whole byte. It panics
// if the slice ends with skipped macroblocks, which the syntax forbids.
func (w *sliceWriter) bytes() (data []byte) {
	if w.skipped > 0 {
		panic("a slice cannot end with a skipped macroblock")
	}
	data = w.data
	return
}

// testPicture returns the syntax of a frame picture of the given type and
// width, with f_code 3 in all directions.
func testPicture(t m2vsyntax.PictureCodingType, width int) (p m2vsyntax.Picture) {
	p = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		FCode:        [2][2]uint8{{3, 3}, {3, 3}},
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      width,
	}
	return
}

// mv returns a motion vector.
func mv(x int16, y int16) (v m2vsyntax.MotionVector) {
	v = m2vsyntax.MotionVector{X: x, Y: y}
	return
}

// frame returns a frame predicted macroblock with vectors in the given
// directions; a nil vector leaves its direction unused.
func frame(forward *m2vsyntax.MotionVector, backward *m2vsyntax.MotionVector) (mb testMB) {
	mb.prediction = m2vsyntax.FramePrediction
	if forward != nil {
		mb.forward = true
		mb.vectors[0][m2vsyntax.Forward] = *forward
	}
	if backward != nil {
		mb.backward = true
		mb.vectors[0][m2vsyntax.Backward] = *backward
	}
	return
}
