package pixel

import (
	"sync/atomic"
)

// Frame is a decoded 8-bit 4:2:0 frame, both fields interleaved, as FFmpeg
// outputs it: a luminance plane of Width by Height samples and two
// chrominance planes of Width/2 by Height/2 samples. Rows start Stride bytes
// apart.
type Frame struct {
	// Width and Height are the size of the luminance plane in samples.
	Width, Height int
	// Y, Cb and Cr are the planes, row by row.
	Y, Cb, Cr []byte
	// YStride is the distance in bytes between the starts of two rows of
	// Y, and CStride that of Cb and Cr.
	YStride, CStride int
	// ID identifies the content of the frame: CopyFrom gives every copy a
	// new ID, unique in the process and never 0. Computer caches what it
	// computes from two anchor frames by their IDs. A frame whose content
	// can change without a new ID, such as one that the caller fills, must
	// have the ID 0, which is never cached.
	ID uint64
}

// lastID is the ID of the last copy that CopyFrom made.
var lastID atomic.Uint64

// Valid reports whether the frame has an even, positive size, strides of at
// least its rows, and planes that hold all of its rows.
func (f *Frame) Valid() (ok bool) {
	if f == nil || f.Width <= 0 || f.Height <= 0 || f.Width%2 != 0 || f.Height%2 != 0 {
		return
	}
	cw, ch := f.Width/2, f.Height/2
	ok = holds(f.Y, f.Width, f.Height, f.YStride) &&
		holds(f.Cb, cw, ch, f.CStride) && holds(f.Cr, cw, ch, f.CStride)
	return
}

// holds reports whether stride is at least w and plane holds h rows of w
// samples that start stride bytes apart. It divides instead of multiplying,
// so that no size or stride overflows; h must be positive.
func holds(plane []byte, w int, h int, stride int) (ok bool) {
	ok = stride >= w && len(plane) >= w && (len(plane)-w)/stride >= h-1
	return
}

// Fits reports whether the frame is Valid and is that of a picture of width
// by height macroblocks: Width is 16*width, and Height lies between
// 16*height-15 and 16*height, so that every macroblock row has at least one
// visible line (1080 lines for 68 rows).
func (f *Frame) Fits(width int, height int) (ok bool) {
	ok = f.Valid() && width > 0 && height > 0 && f.Width == 16*width &&
		f.Height > 16*(height-1) && f.Height <= 16*height
	return
}

// Ready reports whether Computer.Compute can compute the features of a
// picture of width by height macroblocks from the frames: each of them Fits
// the picture, and they have the same number of lines.
func Ready(cur *Frame, a1 *Frame, a2 *Frame, width int, height int) (ok bool) {
	ok = cur.Fits(width, height) && a1.Fits(width, height) && a2.Fits(width, height) &&
		cur.Height == a1.Height && cur.Height == a2.Height
	return
}

// CopyFrom makes f a copy of src with rows packed tightly (strides equal to
// the widths) and a new ID. It reuses the planes of f if they are large
// enough, so that copies of frames of one size do not allocate. It returns
// false and leaves f unchanged if src is not Valid.
func (f *Frame) CopyFrom(src *Frame) (ok bool) {
	if !src.Valid() {
		return
	}
	w, h := src.Width, src.Height
	cw, ch := w/2, h/2
	f.Width, f.Height, f.YStride, f.CStride = w, h, w, cw
	f.Y = copyPlane(f.Y, src.Y, w, h, src.YStride)
	f.Cb = copyPlane(f.Cb, src.Cb, cw, ch, src.CStride)
	f.Cr = copyPlane(f.Cr, src.Cr, cw, ch, src.CStride)
	f.ID = lastID.Add(1)
	ok = true
	return
}

// copyPlane copies a plane of w by h samples with the given stride into dst,
// packed, growing dst if needed.
func copyPlane(dst []byte, src []byte, w int, h int, stride int) (out []byte) {
	if cap(dst) < w*h {
		dst = make([]byte, w*h)
	}
	out = dst[:w*h]
	if stride == w {
		copy(out, src[:w*h])
		return
	}
	for y := range h {
		copy(out[y*w:(y+1)*w], src[y*stride:y*stride+w])
	}
	return
}
