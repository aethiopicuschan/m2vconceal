// Package nn runs the models of m2vconceal, small convolutional networks
// over the macroblock grid of a picture, and reads their weights files.
// Model A takes the features of the bitstream and model B those and the
// features of the decoded frames; both have the same architecture and differ
// in their input only.
//
// The architecture is fixed; its hyperparameters come from the header of the
// weights file. For input channels x [Cin,H,W] and scalars s [S]:
//
//	f = Linear(S->32) -> ReLU -> Linear(32->2C); gamma, beta = split(f)
//	h = ReLU(Conv1x1(Cin->C)(x) * (1 + gamma) + beta)
//	for each dilation d:
//	    h = h + ReLU(Conv1x1(C->C)(DepthwiseConv3x3(C, dilation d)(h)))
//	r = mean of h over the columns of each row, broadcast to [C,H,W]
//	z = Conv1x1(2C->1)(concat(h, r))
//	p = sigmoid(z) * mask
//
// Every convolution has a bias and zero padding, and everything is float32.
// training/m2vconceal_train/model.py holds the same network in PyTorch, and
// training/m2vconceal_train/export.py writes the weights file.
//
// # Weights file format "M2VCNN", version 1
//
// All numbers are little endian:
//
//   - bytes 0-7: "M2VCNN\x00\x00";
//   - uint32: the version, 1;
//   - uint32: the length L of the header, then L bytes of UTF-8 JSON;
//   - the tensors in header order, each as contiguous float32 values in
//     row-major order;
//   - uint32: the CRC-32 (IEEE) of everything before it.
//
// The JSON header has the keys model ("A" or "B": ModelA or ModelB),
// feature_schema, channels (Cin), scalars (S), width (C), dilations,
// threshold (the operating point on p), label_threshold, tensors (a list of
// name and shape in file order) and meta (a free-form object describing the
// training run). Each key appears exactly once and with this case, there are
// no other keys, and no JSON object in the header repeats a key; no key of
// the header is null. The tensor names and shapes are fixed by the
// architecture:
//
//	film.0.weight [32,S]      film.0.bias [32]
//	film.2.weight [2C,32]     film.2.bias [2C]
//	stem.weight [C,Cin]       stem.bias [C]
//	blocks.i.dw.weight [C,1,3,3]  blocks.i.dw.bias [C]   (for each block i)
//	blocks.i.pw.weight [C,C]      blocks.i.pw.bias [C]
//	head.weight [1,2C]        head.bias [1]
package nn

import (
	"encoding/binary"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"slices"
	"strconv"
	"unicode/utf8"
)

const (
	// Magic opens every weights file.
	Magic = "M2VCNN\x00\x00"
	// Version is the version of the weights file format that Parse reads.
	Version = 1
	// ModelA is the value of the header key "model" for model A, which
	// takes the features of the bitstream.
	ModelA = "A"
	// ModelB is the value of the header key "model" for model B, which
	// takes the features of the bitstream and of the decoded frames.
	ModelB = "B"
	// FilmHidden is the number of hidden units of the FiLM network.
	FilmHidden = 32
	// MaxSize is the size limit of a weights file in bytes.
	MaxSize = 64 << 20
	// MaxChannels limits the input channels, the scalars and the width of a
	// model.
	MaxChannels = 4096
	// MaxBlocks limits the number of residual blocks.
	MaxBlocks = 256
	// MaxDilation limits the dilation of a block.
	MaxDilation = 1 << 16
	// MaxFeatureSchema limits the feature schema version.
	MaxFeatureSchema = math.MaxInt32
	// MaxValues limits the number of tensor values, so that their bytes fit
	// within MaxSize.
	MaxValues = MaxSize / 4
)

// headerKeys lists the keys of the JSON header; each must appear exactly
// once.
var headerKeys = []string{
	"model", "feature_schema", "channels", "scalars", "width", "dilations",
	"threshold", "label_threshold", "tensors", "meta",
}

// prefixSize is the size of the magic number, the version and the header
// length.
const prefixSize = len(Magic) + 8

// TensorInfo describes a tensor of a weights file.
type TensorInfo struct {
	// Name is the name of the parameter in the PyTorch module.
	Name string `json:"name"`
	// Shape is the shape of the tensor; its values follow in row-major order.
	Shape []int `json:"shape"`
}

// Header is the JSON header of a weights file.
type Header struct {
	// Model names the model: ModelA or ModelB. Both have the architecture
	// of the package; which features a model takes is up to the caller,
	// which checks it against FeatureSchema, Channels and Scalars.
	Model string `json:"model"`
	// FeatureSchema is the version of the input features the model was
	// trained on.
	FeatureSchema int `json:"feature_schema"`
	// Channels is the number of input channels Cin: a prefix of the
	// features of the schema.
	Channels int `json:"channels"`
	// Scalars is the number of scalar inputs S: a prefix of the scalars of
	// the schema.
	Scalars int `json:"scalars"`
	// Width is the number of channels C inside the network.
	Width int `json:"width"`
	// Dilations holds the dilation of each residual block.
	Dilations []int `json:"dilations"`
	// Threshold is the operating point on the output probability.
	Threshold float64 `json:"threshold"`
	// LabelThreshold is the threshold on the mean absolute luma difference
	// that defined the training labels.
	LabelThreshold float64 `json:"label_threshold"`
	// Tensors lists the tensors in file order.
	Tensors []TensorInfo `json:"tensors"`
	// Meta describes the training run.
	Meta map[string]any `json:"meta"`
}

// Block holds the parameters of a residual block.
type Block struct {
	// DepthwiseWeight holds the 3x3 taps of each channel, [C,1,3,3].
	DepthwiseWeight []float32
	// DepthwiseBias is the bias of the depthwise convolution, [C].
	DepthwiseBias []float32
	// PointwiseWeight is the matrix of the pointwise convolution, [C,C]
	// with the output channel first.
	PointwiseWeight []float32
	// PointwiseBias is the bias of the pointwise convolution, [C].
	PointwiseBias []float32
}

// Weights is a parsed weights file.
type Weights struct {
	// Header is the JSON header.
	Header Header
	// FilmWeight1 and FilmBias1 are the first FiLM layer, [32,S] and [32].
	FilmWeight1 []float32
	// FilmBias1 is the bias of the first FiLM layer, [32].
	FilmBias1 []float32
	// FilmWeight2 is the second FiLM layer, [2C,32]; its first C outputs
	// are gamma, the others beta.
	FilmWeight2 []float32
	// FilmBias2 is the bias of the second FiLM layer, [2C].
	FilmBias2 []float32
	// StemWeight is the input convolution, [C,Cin].
	StemWeight []float32
	// StemBias is the bias of the input convolution, [C].
	StemBias []float32
	// Blocks holds the residual blocks, one per dilation.
	Blocks []Block
	// HeadWeight is the output convolution, [1,2C]: C weights of h, then C
	// weights of the row means.
	HeadWeight []float32
	// HeadBias is the bias of the output convolution, [1].
	HeadBias []float32
}

// tensor is a tensor that the architecture expects, with its destination.
type tensor struct {
	// TensorInfo is the expected name and shape.
	TensorInfo
	// dst receives the values.
	dst *[]float32
}

// layout returns the tensors that the header's hyperparameters require, in
// file order, with their destinations in w.
func layout(h *Header, w *Weights) (ts []tensor) {
	c, cin, s := h.Width, h.Channels, h.Scalars
	add := func(name string, dst *[]float32, shape ...int) {
		ts = append(ts, tensor{Name: name, Shape: shape, dst: dst})
	}
	add("film.0.weight", &w.FilmWeight1, FilmHidden, s)
	add("film.0.bias", &w.FilmBias1, FilmHidden)
	add("film.2.weight", &w.FilmWeight2, 2*c, FilmHidden)
	add("film.2.bias", &w.FilmBias2, 2*c)
	add("stem.weight", &w.StemWeight, c, cin)
	add("stem.bias", &w.StemBias, c)
	w.Blocks = make([]Block, len(h.Dilations))
	for i := range w.Blocks {
		b := &w.Blocks[i]
		prefix := "blocks." + strconv.Itoa(i) + "."
		add(prefix+"dw.weight", &b.DepthwiseWeight, c, 1, 3, 3)
		add(prefix+"dw.bias", &b.DepthwiseBias, c)
		add(prefix+"pw.weight", &b.PointwiseWeight, c, c)
		add(prefix+"pw.bias", &b.PointwiseBias, c)
	}
	add("head.weight", &w.HeadWeight, 1, 2*c)
	add("head.bias", &w.HeadBias, 1)
	return
}

// invalid returns ErrInvalidWeights joined with a formatted detail.
func invalid(format string, args ...any) (err error) {
	err = errors.Join(ErrInvalidWeights, fmt.Errorf(format, args...))
	return
}

// Read reads and parses a weights file of at most MaxSize bytes. A read error
// is returned joined with ErrInvalidWeights.
func Read(r io.Reader) (w *Weights, err error) {
	data, err := io.ReadAll(io.LimitReader(r, MaxSize+1))
	if err != nil {
		err = errors.Join(ErrInvalidWeights, err)
		return
	}
	if len(data) > MaxSize {
		err = invalid("file larger than %d bytes", MaxSize)
		return
	}
	w, err = Parse(data)
	return
}

// Parse parses a weights file. It checks the magic number, the version, the
// checksum, the header, the tensor names and shapes against the
// architecture, and that every value is finite.
func Parse(data []byte) (w *Weights, err error) {
	if len(data) < prefixSize+4 {
		err = invalid("file of %d bytes is too short", len(data))
		return
	}
	if string(data[:len(Magic)]) != Magic {
		err = invalid("bad magic number %q", data[:len(Magic)])
		return
	}
	if v := binary.LittleEndian.Uint32(data[len(Magic):]); v != Version {
		err = invalid("version %d, want %d", v, Version)
		return
	}
	end := len(data) - 4
	if sum, want := crc32.ChecksumIEEE(data[:end]), binary.LittleEndian.Uint32(data[end:]); sum != want {
		err = invalid("checksum %08x, file says %08x", sum, want)
		return
	}
	length := uint64(binary.LittleEndian.Uint32(data[len(Magic)+4:]))
	if length > uint64(end-prefixSize) {
		err = invalid("header length %d exceeds the file", length)
		return
	}
	raw := data[prefixSize : prefixSize+int(length)]
	w = &Weights{}
	if err = parseHeader(raw, &w.Header); err != nil {
		w = nil
		return
	}
	if err = readTensors(data[prefixSize+int(length):end], w); err != nil {
		w = nil
	}
	return
}

// parseHeader decodes and checks the JSON header. The JSON must be a single
// object with exactly the keys of headerKeys, matched with their case, and no
// object anywhere may repeat a key; training/m2vconceal_train/export.py
// checks the same.
func parseHeader(raw []byte, h *Header) (err error) {
	if !utf8.Valid(raw) {
		err = invalid("header is not valid UTF-8")
		return
	}
	// encoding/json/v2 rejects data after the value, duplicate keys and
	// unknown keys, and matches keys with their case.
	var keys map[string]jsontext.Value
	if err = json.Unmarshal(raw, &keys); err != nil {
		err = errors.Join(ErrInvalidWeights, err)
		return
	}
	for _, k := range headerKeys {
		v, ok := keys[k]
		switch {
		case !ok:
			err = invalid("header lacks the key %q", k)
		case v.Kind() == 'n':
			// A null would leave the zero value, a valid threshold.
			err = invalid("header key %q is null", k)
		}
		if err != nil {
			return
		}
	}
	if err = json.Unmarshal(raw, h, json.RejectUnknownMembers(true)); err != nil {
		err = errors.Join(ErrInvalidWeights, err)
		return
	}
	switch {
	case h.Model != ModelA && h.Model != ModelB:
		err = invalid("model %q, want %q or %q", h.Model, ModelA, ModelB)
	case h.FeatureSchema < 1 || h.FeatureSchema > MaxFeatureSchema:
		err = invalid("feature schema %d", h.FeatureSchema)
	case h.Channels < 1 || h.Channels > MaxChannels:
		err = invalid("%d input channels", h.Channels)
	case h.Scalars < 1 || h.Scalars > MaxChannels:
		err = invalid("%d scalars", h.Scalars)
	case h.Width < 1 || h.Width > MaxChannels:
		err = invalid("width %d", h.Width)
	case len(h.Dilations) < 1 || len(h.Dilations) > MaxBlocks:
		err = invalid("%d blocks", len(h.Dilations))
	case math.IsNaN(h.Threshold) || h.Threshold < 0 || h.Threshold > 1:
		err = invalid("threshold %v outside [0, 1]", h.Threshold)
	case math.IsNaN(h.LabelThreshold) || math.IsInf(h.LabelThreshold, 0) || h.LabelThreshold < 0:
		err = invalid("label threshold %v", h.LabelThreshold)
	}
	if err != nil {
		return
	}
	for i, d := range h.Dilations {
		if d < 1 || d > MaxDilation {
			err = invalid("dilation %d of block %d", d, i)
			return
		}
	}
	return
}

// readTensors checks the tensor list of the header against the architecture
// and decodes the values of payload into w.
func readTensors(payload []byte, w *Weights) (err error) {
	want := layout(&w.Header, w)
	if len(w.Header.Tensors) != len(want) {
		err = invalid("%d tensors, want %d", len(w.Header.Tensors), len(want))
		return
	}
	// The total is counted in uint64, as it may exceed an int of 32 bits.
	var total uint64
	for i, t := range want {
		got := w.Header.Tensors[i]
		if got.Name != t.Name || !slices.Equal(got.Shape, t.Shape) {
			err = invalid("tensor %d is %s %v, want %s %v", i, got.Name, got.Shape, t.Name, t.Shape)
			return
		}
		n := uint64(1)
		for _, s := range t.Shape {
			n *= uint64(s)
		}
		total += n
	}
	if total > MaxValues {
		err = invalid("%d tensor values, more than %d", total, MaxValues)
		return
	}
	if uint64(len(payload)) != 4*total {
		err = invalid("%d bytes of tensors, want %d", len(payload), 4*total)
		return
	}
	values := make([]float32, int(total))
	for i := range values {
		v := math.Float32frombits(binary.LittleEndian.Uint32(payload[4*i:]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			err = invalid("value %d is %v", i, v)
			return
		}
		values[i] = v
	}
	for _, t := range want {
		n := 1
		for _, s := range t.Shape {
			n *= s
		}
		*t.dst = values[:n:n]
		values = values[n:]
	}
	return
}
