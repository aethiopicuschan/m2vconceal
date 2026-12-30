package m2vtest

import (
	"bytes"
	"math/rand/v2"
	"slices"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
)

// Frames returns a stream of decoded frames (the protocol M2VCFRM1 of
// training/internal/frames) for the pictures of a synthetic stream that
// are presented at pts, in display order as a decoder outputs them: one
// frame per time stamp of 16*Width samples by 16*Height lines (the
// horizontal_size and vertical_size of the stream). The content is smooth
// with noisy blocks, so that every pixel feature varies, and follows from
// the seed and the time stamp. A stream with an odd Height codes one more
// macroblock row than its frames cover, so that its frames fit no picture.
func Frames(s Synthetic, pts []int64) (stream []byte) {
	order := slices.Clone(pts)
	slices.Sort(order)
	var b bytes.Buffer
	w := frames.NewWriter(&b)
	width, height := 16*s.Width, 16*s.Height
	for _, t := range order {
		f := DecodedFrame(width, height, s.Seed^uint64(t))
		// Writing to a bytes.Buffer cannot fail, and the frames are valid.
		_ = w.Write(t, f)
	}
	_ = w.Close()
	stream = b.Bytes()
	return
}

// DecodedFrame returns a packed decoded frame of width by height samples
// (both even) with content that follows from the seed: smooth gradients
// with noisy blocks.
func DecodedFrame(width int, height int, seed uint64) (f *pixel.Frame) {
	r := rand.New(rand.NewPCG(seed, 0x6672616d))
	f = &pixel.Frame{Width: width, Height: height, YStride: width, CStride: width / 2}
	f.Y = make([]byte, width*height)
	f.Cb = make([]byte, width*height/4)
	f.Cr = make([]byte, width*height/4)
	offset := r.IntN(64)
	fill := func(plane []byte, w int, size int) {
		for i := range plane {
			x, y := i%w, i/w
			v := offset + 2*x + y
			if (x/size+y/size+offset)%3 == 0 {
				v = r.IntN(256)
			}
			plane[i] = byte(v)
		}
	}
	fill(f.Y, width, 16)
	fill(f.Cb, width/2, 8)
	fill(f.Cr, width/2, 8)
	return
}
