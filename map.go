package m2vconceal

import "fmt"

// Map holds one value per macroblock of a picture.
type Map struct {
	// Width and Height are the size of the picture in macroblocks.
	Width, Height int
	// Values holds the values row by row: Values[row*Width+column]. Its
	// length is Width*Height.
	Values []float32
}

// newMap returns a map of zeros.
func newMap(width int, height int) (m Map) {
	m = Map{Width: width, Height: height, Values: make([]float32, width*height)}
	return
}

// At returns the value of the macroblock at the given column and row. It
// panics if they are out of range.
func (m Map) At(column int, row int) (v float32) {
	if column < 0 || column >= m.Width || row < 0 || row >= m.Height {
		panic(fmt.Sprintf("m2vconceal: macroblock (%d, %d) outside a map of %dx%d", column, row, m.Width, m.Height))
	}
	v = m.Values[row*m.Width+column]
	return
}

// Mask returns, for every macroblock, whether its value exceeds threshold.
// Values equal to threshold are not included, so that Mask(0) selects the
// macroblocks with a value above 0.
func (m Map) Mask(threshold float32) (mask []bool) {
	mask = make([]bool, len(m.Values))
	for i, v := range m.Values {
		mask[i] = v > threshold
	}
	return
}

// Coverage returns the share of the macroblocks whose value exceeds
// threshold, from 0 to 1; 0 for an empty map.
func (m Map) Coverage(threshold float32) (share float64) {
	if len(m.Values) == 0 {
		return
	}
	count := 0
	for _, v := range m.Values {
		if v > threshold {
			count++
		}
	}
	share = float64(count) / float64(len(m.Values))
	return
}
