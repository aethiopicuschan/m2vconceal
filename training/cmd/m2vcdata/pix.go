package main

import (
	"encoding/json"
	"errors"
	"io"
	"maps"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// pixSchema is the version of the layout of pix.npz, written to its meta.
// The version of the features themselves is pixel.Schema, written as
// pixel_schema.
const pixSchema = 1

// pixColumns are the arrays of pix.npz besides meta, in the order of the
// archive.
var pixColumns = []struct {
	// name is the name of the array, dtype its data type.
	name  string
	dtype npz.DType
}{
	{"decode_index", npz.I4},
	{"pts", npz.I8},
	{"has_frame", npz.B1},
	{"b_ok", npz.B1},
	{"pix", npz.F2},
	{"pix_scalars", npz.F4},
}

// pixWriter computes the pixel features of the pictures that extract.Run
// writes and collects them for pix.npz, one row per picture of bits.npz.
type pixWriter struct {
	// computer computes the features.
	computer *pixel.Computer
	// dir and level are the directory of the temporary files and the
	// Deflate level.
	dir   string
	level int
	// streams hold the arrays of pixColumns once the size is known.
	streams []*npz.Stream
	// width and height are the size of the grid in macroblocks.
	width, height int
	// x and s receive the features of a picture; row is the buffer of a
	// row.
	x, s []float32
	row  []byte
	// pictures counts the rows, ready those with b_ok and framed those
	// with a frame.
	pictures, ready, framed int
}

// newPixWriter returns a pixWriter with the given number of row bands.
func newPixWriter(dir string, level int, bands int) (w *pixWriter) {
	w = &pixWriter{computer: pixel.New(pixel.Options{Bands: bands}), dir: dir, level: level, s: make([]float32, pixel.Scalars)}
	return
}

// open creates the streams for pictures of width by height macroblocks.
func (w *pixWriter) open(width int, height int) (err error) {
	w.width, w.height = width, height
	w.x = make([]float32, pixel.Channels*width*height)
	inner := map[string][]int{"pix": {pixel.Channels, height, width}, "pix_scalars": {pixel.Scalars}}
	w.streams = make([]*npz.Stream, len(pixColumns))
	for i, c := range pixColumns {
		if w.streams[i], err = npz.NewStream(w.dir, c.dtype, inner[c.name], w.level); err != nil {
			return
		}
	}
	return
}

// visit is the extract.Options.Visit of the command: it computes the
// features of the picture if model B would run for it, and writes its row.
// Model B runs for a picture that is displayed, has lost macroblocks or
// macroblocks the damage reaches, and whose frame and anchor frames are
// pixel.Ready; the features of the other pictures are 0.
func (w *pixWriter) visit(p *extract.Picture) (err error) {
	g, o := p.Grid, p.Output
	if w.streams == nil {
		if err = w.open(g.Width, g.Height); err != nil {
			return
		}
	}
	damaged := false
	for i := range o.Lost {
		damaged = damaged || o.Lost[i] || o.Reach[i]
	}
	ok := o.Displayed && damaged && pixel.Ready(p.Frame, p.Anchors[0], p.Anchors[1], g.Width, g.Height)
	clear(w.x)
	clear(w.s)
	if ok {
		if err = w.computer.Compute(p.Frame, p.Anchors[0], p.Anchors[1], g.Width, g.Height, w.x, w.s); err != nil {
			return
		}
		w.ready++
	}
	if p.Frame != nil {
		w.framed++
	}
	w.pictures++
	for i, c := range pixColumns {
		b := w.row[:0]
		switch c.name {
		case "decode_index":
			b = npz.Append(b, int32(p.DecodeIndex))
		case "pts":
			b = npz.Append(b, p.PTS)
		case "has_frame":
			b = npz.Append(b, p.Frame != nil)
		case "b_ok":
			b = npz.Append(b, ok)
		case "pix":
			for _, v := range w.x {
				// The values are half precision numbers already.
				b = npz.Append(b, npz.NewFloat16(v))
			}
		case "pix_scalars":
			b = npz.Append(b, w.s...)
		}
		w.row = b
		if _, err = w.streams[i].Write(b); err != nil {
			return
		}
	}
	return
}

// write writes pix.npz to out: the arrays, then meta, which holds the
// entries of base besides those of the features and the counts.
func (w *pixWriter) write(out io.Writer, base map[string]any, counts frames.Counts) (err error) {
	if w.streams == nil {
		// No picture was written: the arrays are empty, with a size of 0
		// macroblocks.
		if err = w.open(0, 0); err != nil {
			return
		}
	}
	z := npz.NewWriter(out, w.level)
	for i, c := range pixColumns {
		if err = z.AddStream(c.name, w.streams[i]); err != nil {
			return
		}
	}
	m := map[string]any{}
	maps.Copy(m, base)
	m["pix_schema"] = pixSchema
	m["pixel_schema"] = pixel.Schema
	m["feature_schema_b"] = feature.SchemaB
	m["width"] = w.width
	m["height"] = w.height
	m["channels"] = pixel.ChannelNames
	m["scalars"] = pixel.ScalarNames
	m["transformed"] = pixel.Transformed
	var names []string
	for _, c := range pixColumns {
		names = append(names, c.name)
	}
	m["columns"] = names
	m["counts"] = map[string]any{"pictures": w.pictures, "b_ok": w.ready, "with_frame": w.framed, "frames": counts}
	data, err := json.Marshal(m)
	if err != nil {
		err = errors.Join(err, errors.New("cannot encode meta"))
		return
	}
	if err = npz.AddValues(z, "meta", []int{len(data)}, data); err != nil {
		return
	}
	err = z.Close()
	return
}

// remove deletes the temporary files and stops the workers of the
// computer.
func (w *pixWriter) remove() (err error) {
	w.computer.Close()
	for _, s := range w.streams {
		if s != nil {
			err = errors.Join(err, s.Remove())
		}
	}
	return
}
