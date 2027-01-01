package m2vconceal_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"strconv"
	"testing/fstest"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal"
)

// model describes a model of random weights for the tests.
type model struct {
	// kind is the header key "model", "A" if empty.
	kind string
	// schema is the feature schema of the header.
	schema int
	// channels, scalars and width are Cin, S and C.
	channels, scalars, width int
	// dilations holds the dilation of each block.
	dilations []int
	// threshold is the operating point of the header and labelThreshold
	// its label threshold, 8 if 0.
	threshold, labelThreshold float64
	// seed seeds the weights.
	seed uint64
}

// plain is a model A without recurrence; recurrent one with it. plainB and
// recurrentB are the same for model B.
var (
	plain      = model{schema: 1, channels: 21, scalars: 16, width: 8, dilations: []int{1, 2}, threshold: 0.25, seed: 1}
	recurrent  = model{schema: 1, channels: 22, scalars: 17, width: 8, dilations: []int{1, 2}, threshold: 0.5, seed: 2}
	plainB     = model{kind: "B", schema: 2, channels: 34, scalars: 20, width: 8, dilations: []int{1, 2}, threshold: 0.375, seed: 3}
	recurrentB = model{kind: "B", schema: 2, channels: 35, scalars: 21, width: 6, dilations: []int{2, 1}, threshold: 0.625, seed: 4}
)

// file returns the weights file of the model, with random weights that are
// uniform within plus or minus 1/sqrt(fan-in), as PyTorch initialises them.
func (m model) file() (data []byte) {
	type tensor struct {
		Name  string `json:"name"`
		Shape []int  `json:"shape"`
	}
	var tensors []tensor
	add := func(name string, shape ...int) {
		tensors = append(tensors, tensor{Name: name, Shape: shape})
	}
	add("film.0.weight", 32, m.scalars)
	add("film.0.bias", 32)
	add("film.2.weight", 2*m.width, 32)
	add("film.2.bias", 2*m.width)
	add("stem.weight", m.width, m.channels)
	add("stem.bias", m.width)
	for i := range m.dilations {
		p := "blocks." + strconv.Itoa(i) + "."
		add(p+"dw.weight", m.width, 1, 3, 3)
		add(p+"dw.bias", m.width)
		add(p+"pw.weight", m.width, m.width)
		add(p+"pw.bias", m.width)
	}
	add("head.weight", 1, 2*m.width)
	add("head.bias", 1)
	labelThreshold := m.labelThreshold
	if labelThreshold == 0 {
		labelThreshold = 8
	}
	kind := m.kind
	if kind == "" {
		kind = "A"
	}
	header, err := json.Marshal(map[string]any{
		"model":           kind,
		"feature_schema":  m.schema,
		"channels":        m.channels,
		"scalars":         m.scalars,
		"width":           m.width,
		"dilations":       m.dilations,
		"threshold":       m.threshold,
		"label_threshold": labelThreshold,
		"tensors":         tensors,
		"meta":            map[string]any{"data": "random weights of a test"},
	})
	if err != nil {
		panic(err)
	}
	data = append(data, "M2VCNN\x00\x00"...)
	data = binary.LittleEndian.AppendUint32(data, 1)
	data = binary.LittleEndian.AppendUint32(data, uint32(len(header)))
	data = append(data, header...)
	rng := rand.New(rand.NewPCG(m.seed, 0x6d327663))
	fanIn := 1
	for _, t := range tensors {
		n := 1
		for _, s := range t.Shape {
			n *= s
		}
		if len(t.Shape) > 1 {
			fanIn = n / t.Shape[0]
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		for range n {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32((2*rng.Float64()-1)*bound)))
		}
	}
	data = binary.LittleEndian.AppendUint32(data, crc32.ChecksumIEEE(data))
	return
}

// estimator returns an Estimator of the model A without a model B.
func (m model) estimator(options ...m2vconceal.Option) (e *m2vconceal.Estimator) {
	e, err := m2vconceal.New(append([]m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader(m.file())), m2vconceal.WithEmbedded(fstest.MapFS{})}, options...)...)
	if err != nil {
		panic(err)
	}
	return
}

// estimatorB returns an Estimator of the model A and the model B b.
func (m model) estimatorB(b model, options ...m2vconceal.Option) (e *m2vconceal.Estimator) {
	e = m.estimator(append([]m2vconceal.Option{m2vconceal.WithFrameWeights(bytes.NewReader(b.file()))}, options...)...)
	return
}

// Limits of the fields of a Picture, as the package documents them.
const (
	// maxSliceRow is the greatest slice row, that of slice_start_code 0xAF.
	maxSliceRow = 174
	// maxTemporalReference is the greatest temporal_reference.
	maxTemporalReference = 1023
	// maxTimestamp is the greatest time stamp of 33 bits.
	maxTimestamp = int64(1)<<33 - 1
)

// The time stamps of the test pictures.
const (
	// period is the frame period at 29.97 frames per second.
	period = 3003
	// base is the presentation time of the frame 0.
	base = 900000
)

// shot describes a test picture.
type shot struct {
	// t is picture_coding_type.
	t m2vsyntax.PictureCodingType
	// frame is the position in presentation order, which gives the
	// temporal_reference and the PTS; dts is the frame of the DTS, or -1
	// for none.
	frame, dts int
	// lost holds the macroblock rows that have no intact slice.
	lost []int
	// mb returns the macroblock at a column and row. Nil gives intra
	// macroblocks for I pictures and zero vectors in every direction of the
	// type for others.
	mb func(column int, row int) mb
}

// picture returns the picture of width by height macroblocks: one slice per
// row with the macroblocks of s.mb, where the slices of the lost rows are
// there but not intact.
func (s shot) picture(width int, height int) (p *m2vconceal.Picture) {
	p = &m2vconceal.Picture{
		Syntax:            syntax(s.t, width),
		MBHeight:          height,
		Height:            16 * height,
		TopFieldFirst:     true,
		TemporalReference: s.frame,
		FramePeriod:       period,
		PTS:               base + int64(s.frame)*period,
		DTS:               -1,
	}
	if s.dts >= 0 {
		p.DTS = base + int64(s.dts)*period
	}
	at := s.mb
	if at == nil {
		at = func(int, int) (m mb) {
			switch s.t {
			case m2vsyntax.PictureI:
				m = intra
			case m2vsyntax.PictureP:
				m = frame(mv(0, 0), nil)
			default:
				m = frame(mv(0, 0), mv(0, 0))
			}
			return
		}
	}
	for row := range height {
		mbs := make([]mb, width)
		for column := range width {
			mbs[column] = at(column, row)
		}
		intact := true
		for _, l := range s.lost {
			intact = intact && l != row
		}
		p.Slices = append(p.Slices, m2vconceal.Slice{Row: row, Data: slice(p.Syntax, 8, 0, mbs...), Intact: intact})
	}
	return
}

// rows returns a map of width by height that is 1 in the given rows.
func rows(width int, height int, set ...int) (values []float32) {
	values = make([]float32, width*height)
	for _, row := range set {
		for column := range width {
			values[row*width+column] = 1
		}
	}
	return
}

// dense returns the values of m, zeros for a map without values (a picture
// without damage).
func dense(m m2vconceal.Map) (values []float32) {
	values = m.Values
	if values == nil {
		values = make([]float32, m.Width*m.Height)
	}
	return
}
