package npz

import (
	"archive/zip"
	"bufio"
	"bytes"
	"compress/flate"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"time"
)

// modified is the time stamp of every member, so that equal arrays give
// equal archives.
var modified = time.Date(1980, 1, 1, 0, 0, 0, 0, time.UTC)

// Writer writes a .npz archive. Arrays are added one after the other; it is
// not safe for concurrent use.
type Writer struct {
	// zip is the archive.
	zip *zip.Writer
	// level is the Deflate compression level.
	level int
	// names holds the names of the arrays added so far.
	names map[string]bool
}

// NewWriter returns a Writer that writes to w with the given Deflate
// compression level (flate.BestSpeed to flate.BestCompression, or
// flate.DefaultCompression).
func NewWriter(w io.Writer, level int) (nw *Writer) {
	nw = &Writer{zip: zip.NewWriter(w), level: level, names: map[string]bool{}}
	nw.zip.RegisterCompressor(zip.Deflate, func(out io.Writer) (io.WriteCloser, error) {
		return flate.NewWriter(out, level)
	})
	return
}

// claim reserves the name of an array.
func (w *Writer) claim(name string) (err error) {
	if name == "" || w.names[name] {
		err = errors.Join(ErrName, fmt.Errorf("%q", name))
		return
	}
	w.names[name] = true
	return
}

// Add writes an array named name (without the .npy suffix) of the given data
// type and shape, whose little-endian elements in C order are data.
func (w *Writer) Add(name string, dtype DType, shape []int, data []byte) (err error) {
	if want := product(shape) * dtype.Size(); len(data) != want || dtype.Size() == 0 {
		err = errors.Join(ErrSize, fmt.Errorf("%s: %d bytes for shape %v of %s", name, len(data), shape, dtype))
		return
	}
	if err = w.claim(name); err != nil {
		return
	}
	out, err := w.zip.CreateHeader(&zip.FileHeader{Name: name + ".npy", Method: zip.Deflate, Modified: modified})
	if err != nil {
		return
	}
	if _, err = out.Write(Header(dtype, shape)); err != nil {
		return
	}
	_, err = out.Write(data)
	return
}

// AddValues writes an array of the given shape whose elements are values.
func AddValues[T Element](w *Writer, name string, shape []int, values []T) (err error) {
	err = w.Add(name, DTypeOf[T](), shape, Append(nil, values...))
	return
}

// AddStream writes the array that s holds under the given name and removes
// s. The first dimension of the array is the number of rows written to s.
func (w *Writer) AddStream(name string, s *Stream) (err error) {
	defer func() {
		err = errors.Join(err, s.Remove())
	}()
	if err = s.finish(); err != nil {
		return
	}
	if s.rowSize == 0 && s.size != 0 || s.rowSize != 0 && s.size%int64(s.rowSize) != 0 {
		err = errors.Join(ErrSize, fmt.Errorf("%s: %d bytes are no whole number of rows of %d", name, s.size, s.rowSize))
		return
	}
	if err = w.claim(name); err != nil {
		return
	}
	header := Header(s.dtype, append([]int{s.Rows()}, s.inner...))
	// The header is compressed on its own and flushed without ending the
	// Deflate stream, so that the compressed data of s can follow it.
	var compressed bytes.Buffer
	f, err := flate.NewWriter(&compressed, w.level)
	if err != nil {
		return
	}
	if _, err = f.Write(header); err != nil {
		return
	}
	if err = f.Flush(); err != nil {
		return
	}
	stored, err := s.file.Seek(0, io.SeekEnd)
	if err != nil {
		return
	}
	out, err := w.zip.CreateRaw(&zip.FileHeader{
		Name:               name + ".npy",
		Method:             zip.Deflate,
		Modified:           modified,
		CRC32:              crc32Combine(crc32.ChecksumIEEE(header), s.crc, s.size),
		CompressedSize64:   uint64(compressed.Len()) + uint64(stored),
		UncompressedSize64: uint64(len(header)) + uint64(s.size),
	})
	if err != nil {
		return
	}
	if _, err = out.Write(compressed.Bytes()); err != nil {
		return
	}
	if _, err = s.file.Seek(0, io.SeekStart); err != nil {
		return
	}
	_, err = io.Copy(out, s.file)
	return
}

// Close finishes the archive. It does not close the underlying writer.
func (w *Writer) Close() (err error) {
	err = w.zip.Close()
	return
}

// Stream collects the rows of an array, whose number is not known in
// advance, compressed in a temporary file. Write the little-endian elements
// of whole rows to it, then pass it to Writer.AddStream, or Remove it.
type Stream struct {
	// dtype is the data type.
	dtype DType
	// inner is the shape of a row, the dimensions after the first.
	inner []int
	// rowSize is the number of bytes of a row.
	rowSize int
	// file is the temporary file, buffered by buffer and fed by deflate.
	file    *os.File
	buffer  *bufio.Writer
	deflate *flate.Writer
	// crc is the CRC-32 of the data written so far, and size its length.
	crc  uint32
	size int64
	// finished reports that deflate was closed and buffer flushed.
	finished bool
}

// NewStream creates a Stream with a temporary file in dir (os.TempDir if
// empty) for an array of the given data type whose rows have the shape
// inner, compressed with the given Deflate level.
func NewStream(dir string, dtype DType, inner []int, level int) (s *Stream, err error) {
	if dtype.Size() == 0 {
		err = errors.Join(ErrSize, fmt.Errorf("data type %q", dtype))
		return
	}
	file, err := os.CreateTemp(dir, "npz-*.tmp")
	if err != nil {
		return
	}
	s = &Stream{
		dtype:   dtype,
		inner:   append([]int(nil), inner...),
		rowSize: product(inner) * dtype.Size(),
		file:    file,
		buffer:  bufio.NewWriterSize(file, 1<<16),
	}
	if s.deflate, err = flate.NewWriter(s.buffer, level); err != nil {
		err = errors.Join(err, s.Remove())
		s = nil
	}
	return
}

// Write appends raw little-endian elements. Rows may be split across calls.
func (s *Stream) Write(p []byte) (n int, err error) {
	if s.finished {
		err = ErrClosed
		return
	}
	s.crc = crc32.Update(s.crc, crc32.IEEETable, p)
	s.size += int64(len(p))
	n, err = s.deflate.Write(p)
	return
}

// Rows returns the number of whole rows written so far. It is 0 for rows of
// no elements, since their number cannot be told.
func (s *Stream) Rows() (n int) {
	if s.rowSize > 0 {
		n = int(s.size / int64(s.rowSize))
	}
	return
}

// finish ends the compressed data.
func (s *Stream) finish() (err error) {
	if s.finished {
		err = ErrClosed
		return
	}
	s.finished = true
	if err = s.deflate.Close(); err != nil {
		return
	}
	err = s.buffer.Flush()
	return
}

// Remove closes and deletes the temporary file. It may be called more than
// once.
func (s *Stream) Remove() (err error) {
	s.finished = true
	if s.file == nil {
		return
	}
	name := s.file.Name()
	err = errors.Join(s.file.Close(), os.Remove(name))
	s.file = nil
	return
}

// crc32Combine returns the CRC-32 (IEEE) of the concatenation of two pieces
// of data, given the CRC of the first, the CRC of the second and the length
// of the second. It is crc32_combine of zlib: appending len2 zero bytes to
// the first piece is a linear map over GF(2), applied by repeated squaring of
// the operator that appends one zero bit.
func crc32Combine(crc1 uint32, crc2 uint32, len2 int64) (crc uint32) {
	crc = crc1
	if len2 <= 0 {
		crc ^= crc2
		return
	}
	var even, odd [32]uint32
	// odd is the operator for one zero bit.
	odd[0] = crc32.IEEE
	row := uint32(1)
	for n := 1; n < 32; n++ {
		odd[n] = row
		row <<= 1
	}
	gf2Square(&even, &odd) // two zero bits
	gf2Square(&odd, &even) // four zero bits
	for {
		// The first square gives the operator for one zero byte.
		gf2Square(&even, &odd)
		if len2&1 != 0 {
			crc = gf2Times(&even, crc)
		}
		if len2 >>= 1; len2 == 0 {
			break
		}
		gf2Square(&odd, &even)
		if len2&1 != 0 {
			crc = gf2Times(&odd, crc)
		}
		if len2 >>= 1; len2 == 0 {
			break
		}
	}
	crc ^= crc2
	return
}

// gf2Times multiplies the 32x32 matrix over GF(2) by vector.
func gf2Times(matrix *[32]uint32, vector uint32) (sum uint32) {
	for i := 0; vector != 0; i, vector = i+1, vector>>1 {
		if vector&1 != 0 {
			sum ^= matrix[i]
		}
	}
	return
}

// gf2Square sets square to the square of matrix.
func gf2Square(square *[32]uint32, matrix *[32]uint32) {
	for n := range 32 {
		square[n] = gf2Times(matrix, matrix[n])
	}
}
