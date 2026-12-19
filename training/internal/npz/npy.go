// Package npz writes NumPy .npz archives: zip files of .npy arrays.
//
// It supports what the training tools write: little-endian arrays of a few
// fixed-size data types in C order, compressed with Deflate (as
// numpy.savez_compressed does), in .npy format version 1.0. A Stream builds
// an array whose first dimension is not known in advance in a compressed
// temporary file, so that arrays far larger than memory can be written.
//
// It also reads such archives back, for tests and checks.
package npz

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
)

// DType is a NumPy data type, as written in the descr field of a .npy
// header.
type DType string

// The supported data types.
const (
	// U1 is uint8.
	U1 DType = "|u1"
	// I1 is int8.
	I1 DType = "|i1"
	// I2 is little-endian int16.
	I2 DType = "<i2"
	// I4 is little-endian int32.
	I4 DType = "<i4"
	// I8 is little-endian int64.
	I8 DType = "<i8"
	// F2 is little-endian IEEE 754 half precision (float16).
	F2 DType = "<f2"
	// F4 is little-endian IEEE 754 single precision (float32).
	F4 DType = "<f4"
	// B1 is bool, one byte of 0 or 1.
	B1 DType = "|b1"
)

// Size returns the number of bytes of an element, or 0 for an unsupported
// data type.
func (d DType) Size() (n int) {
	switch d {
	case U1, I1, B1:
		n = 1
	case I2, F2:
		n = 2
	case I4, F4:
		n = 4
	case I8:
		n = 8
	}
	return
}

// Float16 is an IEEE 754 half precision number, held as its bits. It is
// that of internal/f16, which the features of the estimator round with.
type Float16 = f16.Float16

// NewFloat16 converts f to the nearest half precision number, rounding
// ties to even. Values beyond the range become infinities, NaN stays NaN.
func NewFloat16(f float32) (h Float16) {
	h = f16.New(f)
	return
}

// Element is the constraint of the Go types that map to a DType.
type Element interface {
	uint8 | int8 | int16 | int32 | int64 | Float16 | float32 | bool
}

// DTypeOf returns the data type of the Go type T.
func DTypeOf[T Element]() (d DType) {
	var zero T
	switch any(zero).(type) {
	case uint8:
		d = U1
	case int8:
		d = I1
	case int16:
		d = I2
	case int32:
		d = I4
	case int64:
		d = I8
	case Float16:
		d = F2
	case float32:
		d = F4
	case bool:
		d = B1
	}
	return
}

// Append appends the little-endian encoding of values to dst and returns the
// result.
func Append[T Element](dst []byte, values ...T) (out []byte) {
	out = dst
	switch v := any(values).(type) {
	case []uint8:
		out = append(out, v...)
	case []int8:
		for _, x := range v {
			out = append(out, byte(x))
		}
	case []int16:
		for _, x := range v {
			out = binary.LittleEndian.AppendUint16(out, uint16(x))
		}
	case []int32:
		for _, x := range v {
			out = binary.LittleEndian.AppendUint32(out, uint32(x))
		}
	case []int64:
		for _, x := range v {
			out = binary.LittleEndian.AppendUint64(out, uint64(x))
		}
	case []Float16:
		for _, x := range v {
			out = binary.LittleEndian.AppendUint16(out, uint16(x))
		}
	case []float32:
		for _, x := range v {
			out = binary.LittleEndian.AppendUint32(out, math.Float32bits(x))
		}
	case []bool:
		for _, x := range v {
			b := byte(0)
			if x {
				b = 1
			}
			out = append(out, b)
		}
	}
	return
}

// Decode returns the values of little-endian data of the Go type T. A
// partial element at the end is ignored.
func Decode[T Element](data []byte) (values []T) {
	n := DTypeOf[T]().Size()
	values = make([]T, len(data)/n)
	switch v := any(values).(type) {
	case []uint8:
		copy(v, data)
	case []int8:
		for i := range v {
			v[i] = int8(data[i])
		}
	case []int16:
		for i := range v {
			v[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
		}
	case []int32:
		for i := range v {
			v[i] = int32(binary.LittleEndian.Uint32(data[4*i:]))
		}
	case []int64:
		for i := range v {
			v[i] = int64(binary.LittleEndian.Uint64(data[8*i:]))
		}
	case []Float16:
		for i := range v {
			v[i] = Float16(binary.LittleEndian.Uint16(data[2*i:]))
		}
	case []float32:
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
		}
	case []bool:
		for i := range v {
			v[i] = data[i] != 0
		}
	}
	return
}

// magic starts every .npy file: the magic string and format version 1.0.
const magic = "\x93NUMPY\x01\x00"

// headerAlignment is the multiple that the length of a .npy header is padded
// to, as NumPy does, so that the data is aligned.
const headerAlignment = 64

// Header returns the .npy header of an array: magic string, version 1.0, the
// length, and the dictionary padded with spaces and a newline to a multiple
// of 64 bytes.
func Header(dtype DType, shape []int) (header []byte) {
	var dims strings.Builder
	for i, n := range shape {
		if i > 0 {
			dims.WriteString(", ")
		}
		dims.WriteString(strconv.Itoa(n))
	}
	if len(shape) == 1 {
		dims.WriteString(",")
	}
	dict := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", dtype, dims.String())
	total := len(magic) + 2 + len(dict) + 1
	padding := (headerAlignment - total%headerAlignment) % headerAlignment
	header = append(header, magic...)
	header = binary.LittleEndian.AppendUint16(header, uint16(len(dict)+padding+1))
	header = append(header, dict...)
	header = append(header, strings.Repeat(" ", padding)...)
	header = append(header, '\n')
	return
}

// Array is an array read from a .npy file.
type Array struct {
	// DType is its data type.
	DType DType
	// Shape is its shape.
	Shape []int
	// Data holds its elements in C order.
	Data []byte
}

// Len returns the number of elements the shape calls for.
func (a *Array) Len() (n int) {
	n = product(a.Shape)
	return
}

// product returns the product of the dimensions, 1 for none.
func product(shape []int) (n int) {
	n = 1
	for _, d := range shape {
		n *= d
	}
	return
}

// ParseNPY reads a .npy file of format version 1.0 or 2.0 in C order. Data
// aliases b.
func ParseNPY(b []byte) (a Array, err error) {
	fail := func(detail string) {
		err = errors.Join(ErrFormat, errors.New(detail))
	}
	if len(b) < 10 || string(b[:6]) != magic[:6] {
		fail("no .npy magic string")
		return
	}
	start, length := 10, int(binary.LittleEndian.Uint16(b[8:]))
	switch b[6] {
	case 1:
	case 2:
		if len(b) < 12 {
			fail("truncated header")
			return
		}
		start, length = 12, int(binary.LittleEndian.Uint32(b[8:]))
	default:
		fail(fmt.Sprintf("format version %d", b[6]))
		return
	}
	if len(b) < start+length {
		fail("truncated header")
		return
	}
	dict := string(b[start : start+length])
	descr, ok := field(dict, "descr")
	if !ok || len(descr) < 2 || descr[0] != '\'' || descr[len(descr)-1] != '\'' {
		fail("no descr")
		return
	}
	a.DType = DType(descr[1 : len(descr)-1])
	if a.DType.Size() == 0 {
		fail("data type " + string(a.DType))
		return
	}
	if order, _ := field(dict, "fortran_order"); order != "False" {
		fail("not in C order")
		return
	}
	shape, ok := field(dict, "shape")
	if !ok || len(shape) < 2 || shape[0] != '(' || shape[len(shape)-1] != ')' {
		fail("no shape")
		return
	}
	for d := range strings.SplitSeq(shape[1:len(shape)-1], ",") {
		if d = strings.TrimSpace(d); d == "" {
			continue
		}
		n, convErr := strconv.Atoi(d)
		if convErr != nil || n < 0 {
			fail("shape " + shape)
			return
		}
		a.Shape = append(a.Shape, n)
	}
	a.Data = b[start+length:]
	if len(a.Data) != a.Len()*a.DType.Size() {
		err = errors.Join(ErrSize, fmt.Errorf("%d bytes for shape %v of %s", len(a.Data), a.Shape, a.DType))
	}
	return
}

// field returns the value of a key of a .npy header dictionary, as written:
// a quoted string, a word, or a parenthesised tuple.
func field(dict string, key string) (value string, ok bool) {
	at := strings.Index(dict, "'"+key+"':")
	if at < 0 {
		return
	}
	rest := strings.TrimSpace(dict[at+len(key)+3:])
	end := -1
	switch {
	case strings.HasPrefix(rest, "'"):
		if i := strings.Index(rest[1:], "'"); i >= 0 {
			end = i + 2
		}
	case strings.HasPrefix(rest, "("):
		if i := strings.Index(rest, ")"); i >= 0 {
			end = i + 1
		}
	default:
		end = strings.IndexAny(rest, ",}")
	}
	if end < 0 {
		return
	}
	value, ok = strings.TrimSpace(rest[:end]), true
	return
}
