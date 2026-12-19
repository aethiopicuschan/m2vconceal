package m2vtest

import (
	"github.com/aethiopicuschan/m2vsyntax"
)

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
// B.13), and End of Block of table B.14 (intra_vlc_format 0).
var (
	lumaDCSizeZero   = codeword{0b100, 3}
	chromaDCSizeZero = codeword{0b00, 2}
	endOfBlock       = codeword{0b10, 2}
)

// code appends a codeword.
func (w *BitWriter) code(c codeword) {
	w.Write(c.code, c.bits)
}

// MB describes a macroblock to write.
type MB struct {
	// Skipped writes no macroblock, but increments the address of the next.
	Skipped bool
	// Intra writes an intra macroblock.
	Intra bool
	// Forward and Backward are the directions of prediction.
	Forward, Backward bool
	// Prediction is FramePrediction or FieldPrediction.
	Prediction m2vsyntax.Prediction
	// Vectors are the vectors [r][s] as m2vsyntax reports them.
	Vectors [2][2]m2vsyntax.MotionVector
	// FieldSelect is motion_vertical_field_select[r][s].
	FieldSelect [2][2]uint8
}

// Skip is a skipped macroblock.
var Skip = MB{Skipped: true}

// Intra is an intra macroblock.
var Intra = MB{Intra: true}

// Frame returns a frame predicted macroblock with vectors in the given
// directions; a nil vector leaves its direction unused.
func Frame(forward *m2vsyntax.MotionVector, backward *m2vsyntax.MotionVector) (mb MB) {
	mb.Prediction = m2vsyntax.FramePrediction
	if forward != nil {
		mb.Forward = true
		mb.Vectors[0][m2vsyntax.Forward] = *forward
	}
	if backward != nil {
		mb.Backward = true
		mb.Vectors[0][m2vsyntax.Backward] = *backward
	}
	return
}

// MV returns a pointer to a motion vector.
func MV(x int16, y int16) (v *m2vsyntax.MotionVector) {
	v = &m2vsyntax.MotionVector{X: x, Y: y}
	return
}

// SliceWriter writes the data of a slice (behind its start code) of a frame
// picture with frame_pred_frame_dct 0 and concealment_motion_vectors 0.
type SliceWriter struct {
	// BitWriter holds the bits of the slice.
	BitWriter
	// picture is the picture the slice belongs to.
	picture m2vsyntax.Picture
	// column is the column of the next macroblock.
	column int
	// coded reports that a macroblock was coded.
	coded bool
	// skipped is the number of skipped macroblocks not followed by a coded
	// one.
	skipped int
	// pmv are the predictors PMV[r][s][t], vertical in half lines of the
	// frame.
	pmv [2][2][2]int
}

// NewSliceWriter returns a writer that has written the header of a slice
// with the given quantiser_scale_code and whose first macroblock is in the
// given column.
func NewSliceWriter(picture m2vsyntax.Picture, quantiser int, column int) (w *SliceWriter) {
	w = &SliceWriter{picture: picture, column: column}
	w.Write(uint32(quantiser), 5)
	w.Flag(false) // extra_bit_slice
	return
}

// Add writes the next macroblock. The first one must not be skipped.
func (w *SliceWriter) Add(mb MB) {
	if mb.Skipped {
		if !w.coded {
			panic("m2vtest: a slice cannot begin with a skipped macroblock")
		}
		if w.picture.CodingType == m2vsyntax.PictureP {
			// A skipped macroblock of a P picture resets the predictors
			// (7.6.3.4).
			w.pmv = [2][2][2]int{}
		}
		w.skipped++
		w.column++
		return
	}
	increment := w.skipped + 1
	if !w.coded {
		increment = w.column + 1
	}
	for ; increment > 33; increment -= 33 {
		w.code(addressEscape)
	}
	w.code(addressIncrements[increment])
	w.skipped, w.coded = 0, true
	w.column++
	w.code(macroblockTypes[w.picture.CodingType][mbType{intra: mb.Intra, forward: mb.Forward, backward: mb.Backward}])
	if mb.Intra {
		w.Flag(false) // dct_type
		w.pmv = [2][2][2]int{}
		for i := range 6 {
			if i < 4 {
				w.code(lumaDCSizeZero)
			} else {
				w.code(chromaDCSizeZero)
			}
			w.code(endOfBlock)
		}
		return
	}
	w.Write(map[m2vsyntax.Prediction]uint32{
		m2vsyntax.FieldPrediction: 0b01,
		m2vsyntax.FramePrediction: 0b10,
	}[mb.Prediction], 2) // frame_motion_type
	for s, used := range [2]bool{mb.Forward, mb.Backward} {
		if used {
			w.vectors(mb, s)
		}
	}
}

// vectors writes motion_vectors(s) and updates the predictors (7.6.3.1).
func (w *SliceWriter) vectors(mb MB, s int) {
	count := 1
	field := mb.Prediction == m2vsyntax.FieldPrediction
	if field {
		count = 2
	}
	for r := range count {
		if field {
			w.Write(uint32(mb.FieldSelect[r][s]), 1)
		}
		v := mb.Vectors[r][s]
		for t, value := range [2]int{int(v.X), int(v.Y)} {
			prediction := w.pmv[r][s][t]
			if field && t == 1 {
				prediction >>= 1 // DIV rounds towards minus infinity
			}
			w.difference(value-prediction, int(w.picture.FCode[s][t]))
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
func (w *SliceWriter) difference(delta int, fCode int) {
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
	w.Flag(delta < 0)
	w.Write(uint32(magnitude%f), fCode-1)
}

// Slice returns the data of a slice with the given macroblocks, the first of
// which is in the given column.
func Slice(picture m2vsyntax.Picture, quantiser int, column int, mbs ...MB) (data []byte) {
	w := NewSliceWriter(picture, quantiser, column)
	for _, mb := range mbs {
		w.Add(mb)
	}
	if w.skipped > 0 {
		panic("m2vtest: a slice cannot end with a skipped macroblock")
	}
	data = w.Bytes()
	return
}
