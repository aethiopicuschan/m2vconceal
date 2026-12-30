package feature

import (
	"errors"
	"fmt"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// SchemaB is the feature schema of model B, which takes the decoded frames
// besides the bitstream: the channels and scalars of schema 1 without their
// recurrent tail, then the pixel features of internal/pixel, then the
// recurrent tail of schema 1 (LayoutB).
const SchemaB = 2

// Layout tells how the input of a model is made of the parts of the
// features: the non-recurrent channels and scalars of schema 1 (the base),
// the pixel features, if any, and the recurrent tail (ChannelPropValue and
// ScalarPropValue), in this order. A model without recurrence takes the
// input without the tail (NonRecurrent).
type Layout struct {
	// Schema is the feature schema of the layout, as the header of a
	// weights file gives it.
	Schema int
	// Channels and Scalars are the numbers of channels and scalars, the
	// recurrent tail included.
	Channels, Scalars int
	// BaseChannels and BaseScalars are the numbers of channels and scalars
	// of schema 1 at the start of the input: all but the recurrent tail.
	BaseChannels, BaseScalars int
	// PixelChannels and PixelScalars are the numbers of channels and
	// scalars of internal/pixel that follow them, 0 if the model takes no
	// frames.
	PixelChannels, PixelScalars int
	// RecurrentChannels and RecurrentScalars are the lengths of the
	// recurrent tail at the end.
	RecurrentChannels, RecurrentScalars int
}

// LayoutA is the layout of model A, feature schema 1: all channels and
// scalars of this package in their order.
var LayoutA = Layout{
	Schema: Schema, Channels: Channels, Scalars: Scalars,
	BaseChannels: Channels - 1, BaseScalars: Scalars - 1,
	RecurrentChannels: 1, RecurrentScalars: 1,
}

// LayoutB is the layout of model B, feature schema 2: 35 channels and 21
// scalars.
var LayoutB = Layout{
	Schema: SchemaB, Channels: Channels - 1 + pixel.Channels + 1, Scalars: Scalars - 1 + pixel.Scalars + 1,
	BaseChannels: Channels - 1, BaseScalars: Scalars - 1,
	PixelChannels: pixel.Channels, PixelScalars: pixel.Scalars,
	RecurrentChannels: 1, RecurrentScalars: 1,
}

// ErrLayout reports buffers that do not match a layout.
var ErrLayout = errors.New("feature: buffers do not match the layout")

// NonRecurrent returns the numbers of channels and scalars of a model
// without recurrence: the input without the recurrent tail.
func (l Layout) NonRecurrent() (channels int, scalars int) {
	channels, scalars = l.Channels-l.RecurrentChannels, l.Scalars-l.RecurrentScalars
	return
}

// PixelChannelOffset returns the first channel of the pixel features in
// the input.
func (l Layout) PixelChannelOffset() (offset int) {
	offset = l.BaseChannels
	return
}

// PixelScalarOffset returns the first scalar of the pixel features in the
// input.
func (l Layout) PixelScalarOffset() (offset int) {
	offset = l.BaseScalars
	return
}

// ChannelNames returns the names of the channels in the order of the
// input, the recurrent tail included.
func (l Layout) ChannelNames() (names []string) {
	names = append(names, ChannelNames[:l.BaseChannels]...)
	names = append(names, pixel.ChannelNames[:l.PixelChannels]...)
	names = append(names, ChannelNames[Channels-l.RecurrentChannels:]...)
	return
}

// ScalarNames returns the names of the scalars in the order of the input,
// the recurrent tail included.
func (l Layout) ScalarNames() (names []string) {
	names = append(names, ScalarNames[:l.BaseScalars]...)
	names = append(names, pixel.ScalarNames[:l.PixelScalars]...)
	names = append(names, ScalarNames[Scalars-l.RecurrentScalars:]...)
	return
}

// Assemble writes the input of a model of the layout for a picture of n
// macroblocks to x and s, from the features of schema 1 (base: Channels*n
// values as Compute writes them, and baseScalars: Scalars values) and the
// pixel features (pix: PixelChannels*n values as pixel.Computer.Compute
// writes them, and pixScalars: PixelScalars values). The channels are
// written channel by channel, as Compute writes them. With recurrent, x and
// s receive Channels*n and Scalars values; without, they receive the
// NonRecurrent numbers. It returns an error that wraps ErrLayout if a
// buffer does not have exactly the size needed.
func (l Layout) Assemble(x []float32, s []float32, base []float32, baseScalars []float32, pix []float32, pixScalars []float32, n int, recurrent bool) (err error) {
	channels, scalars := l.NonRecurrent()
	if recurrent {
		channels, scalars = l.Channels, l.Scalars
	}
	if n < 0 || len(x) != channels*n || len(s) != scalars || len(base) != Channels*n || len(baseScalars) != Scalars ||
		len(pix) != l.PixelChannels*n || len(pixScalars) != l.PixelScalars {
		err = errors.Join(ErrLayout, fmt.Errorf("%d and %d values for %d macroblocks of schema %d", len(x), len(s), n, l.Schema))
		return
	}
	copy(x, base[:l.BaseChannels*n])
	copy(x[l.BaseChannels*n:], pix)
	copy(s, baseScalars[:l.BaseScalars])
	copy(s[l.BaseScalars:], pixScalars)
	if recurrent {
		copy(x[(l.BaseChannels+l.PixelChannels)*n:], base[(Channels-l.RecurrentChannels)*n:])
		copy(s[l.BaseScalars+l.PixelScalars:], baseScalars[Scalars-l.RecurrentScalars:])
	}
	return
}
