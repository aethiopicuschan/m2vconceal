package m2vconceal

import (
	"strconv"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// Frame is a decoded 8-bit 4:2:0 frame, both fields interleaved, as FFmpeg
// outputs it: the decoder's output for one coded picture, which
// Estimator.EstimateFrame and Estimator.SkipFrame take besides the
// bitstream.
//
// Y holds Height rows of Width luminance samples, Cb and Cr hold Height/2
// rows of Width/2 chrominance samples each; rows start YStride bytes apart
// in Y and CStride bytes apart in Cb and Cr. Width and Height are the
// visible size, such as 1440x1080 for a picture of 90 by 68 macroblocks:
// Width must be 16 times the macroblocks in a row, Height lie between 16
// times the macroblock rows minus 15 and 16 times the macroblock rows, and
// both must be even. A frame that does not fit is taken as missing. Model B
// also needs the frames of a picture and of its two reference pictures to
// have the same number of lines.
//
// The Estimator copies what it keeps and never retains a Frame or its
// planes after a call returns.
type Frame struct {
	// Width and Height are the size of the luminance plane in samples.
	Width, Height int
	// Y, Cb and Cr are the planes, row by row.
	Y, Cb, Cr []byte
	// YStride is the distance in bytes between the starts of two rows of
	// Y, and CStride that of Cb and Cr.
	YStride, CStride int
}

// pixelFrame returns f as internal/pixel takes it, with the ID 0, which
// marks a frame whose content the caller owns.
func (f *Frame) pixelFrame() (p pixel.Frame) {
	p = pixel.Frame{
		Width: f.Width, Height: f.Height,
		Y: f.Y, Cb: f.Cb, Cr: f.Cr,
		YStride: f.YStride, CStride: f.CStride,
	}
	return
}

// Model names the network that produced Result.Visible.
type Model uint8

// The models of the package.
const (
	// ModelA takes the bitstream alone. It produces every result of
	// Estimate, and those of EstimateFrame for which model B cannot run.
	ModelA Model = iota
	// ModelB takes the decoded frames of the picture and of its two
	// reference pictures besides the bitstream (EstimateFrame).
	ModelB
)

// String returns "A" or "B", or "Model(n)" for another value.
func (m Model) String() (s string) {
	switch m {
	case ModelA:
		s = "A"
	case ModelB:
		s = "B"
	default:
		s = "Model(" + strconv.Itoa(int(m)) + ")"
	}
	return
}
