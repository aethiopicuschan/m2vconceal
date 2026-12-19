package nn_test

import (
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"strconv"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// config is the set of hyperparameters of a model.
type config struct {
	// cin, scalars and width are Cin, S and C.
	cin, scalars, width int
	// dilations holds the dilation of each block.
	dilations []int
}

// tensors returns the names and shapes of the tensors of a model, written
// out independently of the package.
func (c config) tensors() (ts []nn.TensorInfo) {
	add := func(name string, shape ...int) {
		ts = append(ts, nn.TensorInfo{Name: name, Shape: shape})
	}
	add("film.0.weight", 32, c.scalars)
	add("film.0.bias", 32)
	add("film.2.weight", 2*c.width, 32)
	add("film.2.bias", 2*c.width)
	add("stem.weight", c.width, c.cin)
	add("stem.bias", c.width)
	for i := range c.dilations {
		p := "blocks." + strconv.Itoa(i) + "."
		add(p+"dw.weight", c.width, 1, 3, 3)
		add(p+"dw.bias", c.width)
		add(p+"pw.weight", c.width, c.width)
		add(p+"pw.bias", c.width)
	}
	add("head.weight", 1, 2*c.width)
	add("head.bias", 1)
	return
}

// header returns a valid header of the model as a JSON object.
func (c config) header() (h map[string]any) {
	h = map[string]any{
		"model":           "A",
		"feature_schema":  1,
		"channels":        c.cin,
		"scalars":         c.scalars,
		"width":           c.width,
		"dilations":       c.dilations,
		"threshold":       0.5,
		"label_threshold": 8,
		"tensors":         c.tensors(),
		"meta":            map[string]any{"data": "random weights of a test"},
	}
	return
}

// values returns random values for the tensors of the model, uniform within
// plus or minus 1/sqrt(fan-in) as PyTorch initialises them.
func (c config) values(rng *rand.Rand) (values []float32) {
	// A bias has the fan-in of the weight before it.
	fanIn := 1
	for _, t := range c.tensors() {
		n := 1
		for _, s := range t.Shape {
			n *= s
		}
		if len(t.Shape) > 1 {
			fanIn = n / t.Shape[0]
		}
		bound := 1 / math.Sqrt(float64(fanIn))
		for range n {
			values = append(values, float32((2*rng.Float64()-1)*bound))
		}
	}
	return
}

// assemble returns a weights file with the given magic, version, raw header
// and values, and a correct checksum.
func assemble(magic string, version uint32, header []byte, values []float32) (data []byte) {
	data = append(data, magic...)
	data = binary.LittleEndian.AppendUint32(data, version)
	data = binary.LittleEndian.AppendUint32(data, uint32(len(header)))
	data = append(data, header...)
	for _, v := range values {
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
	}
	data = binary.LittleEndian.AppendUint32(data, crc32.ChecksumIEEE(data))
	return
}

// file returns a weights file of the header and the values.
func file(h map[string]any, values []float32) (data []byte) {
	raw, err := json.Marshal(h)
	if err != nil {
		panic(err)
	}
	data = assemble(nn.Magic, nn.Version, raw, values)
	return
}

// randomWeights returns random weights of the model.
func randomWeights(rng *rand.Rand, c config) (w *nn.Weights) {
	w, err := nn.Parse(file(c.header(), c.values(rng)))
	if err != nil {
		panic(err)
	}
	return
}

// randomInput returns random inputs of a grid: channels that are 0 or 1 and
// channels in [-1, 1], scalars in [0, 1] and a mask that is true for about
// three quarters of the macroblocks.
func randomInput(rng *rand.Rand, c config, height int, width int) (x []float32, s []float32, mask []bool) {
	n := height * width
	x = make([]float32, c.cin*n)
	for i := range x {
		if i/n%3 == 0 {
			x[i] = float32(rng.IntN(2))
		} else {
			x[i] = float32(2*rng.Float64() - 1)
		}
	}
	s = make([]float32, c.scalars)
	for i := range s {
		s[i] = float32(rng.Float64())
	}
	mask = make([]bool, n)
	for i := range mask {
		mask[i] = rng.IntN(4) != 0
	}
	return
}

// reference computes the logits and the probabilities of the network with
// plain loops in float64.
func reference(w *nn.Weights, height int, width int, x []float32, s []float32, mask []bool) (z []float64, p []float64) {
	h := w.Header
	c, cin, n := h.Width, h.Channels, height*width
	hidden := make([]float64, 32)
	for k := range hidden {
		a := float64(w.FilmBias1[k])
		for i := range h.Scalars {
			a += float64(w.FilmWeight1[k*h.Scalars+i]) * float64(s[i])
		}
		hidden[k] = math.Max(a, 0)
	}
	film := make([]float64, 2*c)
	for o := range film {
		a := float64(w.FilmBias2[o])
		for k := range hidden {
			a += float64(w.FilmWeight2[o*32+k]) * hidden[k]
		}
		film[o] = a
	}
	act := make([]float64, c*n)
	for o := range c {
		for j := range n {
			a := float64(w.StemBias[o])
			for i := range cin {
				a += float64(w.StemWeight[o*cin+i]) * float64(x[i*n+j])
			}
			act[o*n+j] = math.Max(a*(1+film[o])+film[c+o], 0)
		}
	}
	u := make([]float64, c*n)
	for b, d := range h.Dilations {
		blk := w.Blocks[b]
		for ch := range c {
			for y := range height {
				for xx := range width {
					a := float64(blk.DepthwiseBias[ch])
					for ky := range 3 {
						for kx := range 3 {
							yy, xs := y+(ky-1)*d, xx+(kx-1)*d
							if yy < 0 || yy >= height || xs < 0 || xs >= width {
								continue
							}
							a += float64(blk.DepthwiseWeight[ch*9+ky*3+kx]) * act[ch*n+yy*width+xs]
						}
					}
					u[ch*n+y*width+xx] = a
				}
			}
		}
		for o := range c {
			for j := range n {
				a := float64(blk.PointwiseBias[o])
				for i := range c {
					a += float64(blk.PointwiseWeight[o*c+i]) * u[i*n+j]
				}
				act[o*n+j] += math.Max(a, 0)
			}
		}
	}
	z = make([]float64, n)
	p = make([]float64, n)
	for y := range height {
		for xx := range width {
			j := y*width + xx
			a := float64(w.HeadBias[0])
			for ch := range c {
				mean := 0.0
				for k := range width {
					mean += act[ch*n+y*width+k]
				}
				mean /= float64(width)
				a += float64(w.HeadWeight[ch])*act[ch*n+j] + float64(w.HeadWeight[c+ch])*mean
			}
			z[j] = a
			if mask == nil || mask[j] {
				p[j] = 1 / (1 + math.Exp(-a))
			}
		}
	}
	return
}
