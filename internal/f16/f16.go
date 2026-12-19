// Package f16 converts between single and IEEE 754 half precision numbers.
//
// The training data stores some per-macroblock values as half precision
// (NumPy float16). The features of the estimator round the same values to
// half precision, so that features computed in Go from the bitstream and in
// Python from the training data are equal.
package f16

import (
	"math"
)

// Float16 is an IEEE 754 half precision number, held as its bits.
type Float16 uint16

// New converts f to the nearest half precision number, rounding ties to
// even, as NumPy does. Values beyond the range become infinities, NaN stays
// NaN.
func New(f float32) (h Float16) {
	b := math.Float32bits(f)
	sign := uint32(b>>16) & 0x8000
	exponent := int(b >> 23 & 0xFF)
	mantissa := b & 0x7FFFFF
	if exponent == 0xFF {
		h = Float16(sign | 0x7C00)
		if mantissa != 0 {
			h |= 0x200
		}
		return
	}
	e := exponent - 127 + 15
	switch {
	case e >= 0x1F:
		h = Float16(sign | 0x7C00)
	case e <= 0:
		if e < -10 {
			h = Float16(sign)
			return
		}
		// A subnormal half has the value m * 2^-24.
		mantissa |= 0x800000
		shift := uint(14 - e)
		m := mantissa >> shift
		rest, half := mantissa&(1<<shift-1), uint32(1)<<(shift-1)
		if rest > half || rest == half && m&1 == 1 {
			m++
		}
		h = Float16(sign | m)
	default:
		v := uint32(e)<<10 | mantissa>>13
		rest := mantissa & 0x1FFF
		if rest > 0x1000 || rest == 0x1000 && v&1 == 1 {
			// A carry into the exponent is right, up to infinity.
			v++
		}
		h = Float16(sign | v)
	}
	return
}

// Float32 returns the value of h.
func (h Float16) Float32() (f float32) {
	sign := uint32(h&0x8000) << 16
	exponent := uint32(h >> 10 & 0x1F)
	mantissa := uint32(h & 0x3FF)
	switch {
	case exponent == 0x1F:
		f = math.Float32frombits(sign | 0x7F800000 | mantissa<<13)
	case exponent == 0:
		f = float32(mantissa) / (1 << 24)
		if sign != 0 {
			f = -f
		}
	default:
		f = math.Float32frombits(sign | (exponent+127-15)<<23 | mantissa<<13)
	}
	return
}

// Round returns f rounded to the nearest half precision number, as
// numpy.float32(numpy.float16(f)) does.
func Round(f float32) (r float32) {
	r = New(f).Float32()
	return
}
