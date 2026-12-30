// Package frames reads and writes the decoded frames that the training
// tools receive from the decoder of the Python side, and pairs them with
// the coded pictures by presentation time stamp.
//
// # Protocol M2VCFRM1
//
// The stream starts with the 8 bytes "M2VCFRM1". One record follows per
// frame that the decoder outputs, in output order; the stream ends with
// the end of the input. All integers are little endian. A record is:
//
//	int64  pts     presentation time stamp in 90 kHz units, wrapped to 33 bits, or -1 if unknown
//	int32  width   luminance width in samples, even, 2 to MaxSize
//	int32  height  luminance height in lines, even, 2 to MaxSize
//	Y      width*height bytes, row by row, no padding
//	Cb     (width/2)*(height/2) bytes
//	Cr     (width/2)*(height/2) bytes
//
// The frames are 8-bit 4:2:0 with both fields interleaved, as FFmpeg
// decodes MPEG-2 video.
//
// # Pairing
//
// The coded pictures are processed in decode order, while the decoder
// outputs frames in display order: an I or P picture comes out only after
// the next one is decoded, and B pictures right away. A Pairer therefore
// reads frames ahead and keeps them in a small buffer until the picture
// they belong to asks for them (Pairer.Frame); see Options for when it
// gives up on a picture.
package frames

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// Magic starts a stream of frames.
const Magic = "M2VCFRM1"

// MaxSize is the greatest width and height of a frame.
const MaxSize = 8192

// headerSize is the size of the header of a record.
const headerSize = 16

var (
	// ErrMagic reports a stream that does not start with Magic.
	ErrMagic = errors.New("frames: not a stream of frames (no M2VCFRM1 magic)")
	// ErrRecord reports a record that is truncated or has an invalid size.
	ErrRecord = errors.New("frames: invalid frame record")
	// ErrBuffer reports that a Pairer would have to buffer more frames than
	// it may.
	ErrBuffer = errors.New("frames: too many frames buffered")
	// ErrPairing reports that too few pictures got a frame (Counts.Check).
	ErrPairing = errors.New("frames: too few pictures paired with a frame")
)

// Reader reads the frames of a stream.
type Reader struct {
	// r is the stream.
	r *bufio.Reader
	// started reports that the magic was read.
	started bool
	// header is the buffer of a record header.
	header [headerSize]byte
}

// NewReader returns a Reader of the stream r.
func NewReader(r io.Reader) (fr *Reader) {
	fr = &Reader{r: bufio.NewReaderSize(r, 1<<20)}
	return
}

// Next reads the next frame into f, reusing its planes, and returns its
// time stamp. The frame is packed (strides equal to the widths) and has the
// ID 0. Next returns io.EOF at the end of the stream, an error that wraps
// ErrMagic if the stream does not start with Magic, and one that wraps
// ErrRecord if a record is truncated or invalid.
func (fr *Reader) Next(f *pixel.Frame) (pts int64, err error) {
	if !fr.started {
		magic := make([]byte, len(Magic))
		if _, err = io.ReadFull(fr.r, magic); err != nil || string(magic) != Magic {
			err = errors.Join(ErrMagic, err)
			return
		}
		fr.started = true
	}
	n, err := io.ReadFull(fr.r, fr.header[:])
	if err == io.EOF {
		return
	}
	if err != nil {
		err = errors.Join(ErrRecord, fmt.Errorf("record header of %d bytes", n), err)
		return
	}
	pts = int64(binary.LittleEndian.Uint64(fr.header[0:]))
	w := int(int32(binary.LittleEndian.Uint32(fr.header[8:])))
	h := int(int32(binary.LittleEndian.Uint32(fr.header[12:])))
	if w < 2 || h < 2 || w > MaxSize || h > MaxSize || w%2 != 0 || h%2 != 0 || pts < -1 {
		err = errors.Join(ErrRecord, fmt.Errorf("frame of %dx%d with time stamp %d", w, h, pts))
		return
	}
	cw, ch := w/2, h/2
	f.Width, f.Height, f.YStride, f.CStride, f.ID = w, h, w, cw, 0
	f.Y, f.Cb, f.Cr = resize(f.Y, w*h), resize(f.Cb, cw*ch), resize(f.Cr, cw*ch)
	for _, plane := range [][]byte{f.Y, f.Cb, f.Cr} {
		if _, err = io.ReadFull(fr.r, plane); err != nil {
			err = errors.Join(ErrRecord, fmt.Errorf("frame of %dx%d with time stamp %d is truncated", w, h, pts), err)
			return
		}
	}
	return
}

// resize returns b with length n, reallocated if its capacity is smaller.
func resize(b []byte, n int) (out []byte) {
	if cap(b) < n {
		b = make([]byte, n)
	}
	out = b[:n]
	return
}

// Writer writes a stream of frames.
type Writer struct {
	// w is the stream.
	w io.Writer
	// started reports that the magic was written.
	started bool
}

// NewWriter returns a Writer to w. Nothing is written until Write or
// Close.
func NewWriter(w io.Writer) (fw *Writer) {
	fw = &Writer{w: w}
	return
}

// start writes the magic once.
func (fw *Writer) start() (err error) {
	if !fw.started {
		fw.started = true
		_, err = io.WriteString(fw.w, Magic)
	}
	return
}

// Write writes a frame with the time stamp pts (-1 if unknown). The frame
// must be Valid, with a size that Reader accepts; its strides may exceed
// its widths.
func (fw *Writer) Write(pts int64, f *pixel.Frame) (err error) {
	if !f.Valid() || f.Width > MaxSize || f.Height > MaxSize || pts < -1 {
		err = errors.Join(ErrRecord, errors.New("cannot write an invalid frame"))
		return
	}
	if err = fw.start(); err != nil {
		return
	}
	var header [headerSize]byte
	binary.LittleEndian.PutUint64(header[0:], uint64(pts))
	binary.LittleEndian.PutUint32(header[8:], uint32(f.Width))
	binary.LittleEndian.PutUint32(header[12:], uint32(f.Height))
	if _, err = fw.w.Write(header[:]); err != nil {
		return
	}
	cw, ch := f.Width/2, f.Height/2
	planes := []struct {
		data         []byte
		w, h, stride int
	}{{f.Y, f.Width, f.Height, f.YStride}, {f.Cb, cw, ch, f.CStride}, {f.Cr, cw, ch, f.CStride}}
	for _, p := range planes {
		for y := range p.h {
			if _, err = fw.w.Write(p.data[y*p.stride : y*p.stride+p.w]); err != nil {
				return
			}
		}
	}
	return
}

// Close writes the magic if no frame was written, so that the stream is
// valid and empty. It does not close the underlying writer.
func (fw *Writer) Close() (err error) {
	err = fw.start()
	return
}
