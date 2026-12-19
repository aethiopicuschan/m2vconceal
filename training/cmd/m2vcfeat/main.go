// Command m2vcfeat writes the features of the estimator (internal/feature)
// for chosen pictures of a transport stream to a .npz archive, to check that
// training/m2vconceal_train/features.py computes the same from the archive
// of m2vcdata.
//
// Usage:
//
//	m2vcfeat -i trim.ts -o features.npz (-all | -pts LIST | -index LIST)
//	         [-pid 0x111] [-values labels.npz -values-key label:8] [-tmp dir]
//
// LIST is a comma-separated list of presentation time stamps or decode
// indices (decode_index of m2vcdata), or @file for a file with one per line.
// The stream is read as m2vcdata reads it, with the same values, so the
// pictures and their features match the rows of its archive. The archive
// holds, for every chosen picture in decode order:
//
//   - x float32 [M, Channels, height, width]: the channels;
//   - s float32 [M, Scalars]: the scalars;
//   - mask bool [M, height, width]: Lost or Reach;
//   - pts int64 [M], decode_index int32 [M], coding_type uint8 [M];
//   - meta: JSON with the feature schema, the names of the channels and
//     scalars, and the chosen pictures that were not found.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

func main() {
	if err := run(os.Args[1:], os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcfeat:", err)
		os.Exit(1)
	}
}

// selection tells which pictures to write.
type selection struct {
	// all selects every picture.
	all bool
	// pts and index select pictures by presentation time stamp or decode
	// index.
	pts, index map[int64]bool
}

// selected reports whether the picture is chosen.
func (s *selection) selected(p *extract.Picture) (ok bool) {
	ok = s.all || s.pts[p.PTS] || s.index[int64(p.DecodeIndex)]
	return
}

// run parses the arguments and writes the archive.
func run(args []string, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcfeat", flag.ContinueOnError)
	flags.SetOutput(log)
	input := flags.String("i", "", "input transport stream (required)")
	output := flags.String("o", "", "output .npz archive (required)")
	pid := flags.String("pid", "", "PID of the video stream, such as 0x111 (default: the first MPEG-2 video stream)")
	all := flags.Bool("all", false, "write every picture")
	ptsList := flags.String("pts", "", "presentation time stamps of the pictures: a comma-separated list or @file")
	indexList := flags.String("index", "", "decode indices of the pictures: a comma-separated list or @file")
	valuesPath := flags.String("values", "", "archive of per-picture maps to set the values of reference pictures from, as for m2vcdata")
	valuesKey := flags.String("values-key", "", `key of the maps of -values: "label:T" for d_mean > T, or the name of a float array`)
	tmp := flags.String("tmp", "", "directory for temporary files (default: that of the output)")
	if err = flags.Parse(args); err != nil {
		return
	}
	if *input == "" || *output == "" || flags.NArg() > 0 || !*all && *ptsList == "" && *indexList == "" {
		flags.Usage()
		err = errors.New("-i, -o and one of -all, -pts and -index are required, and nothing else")
		return
	}
	sel := selection{all: *all}
	if sel.pts, err = parseList(*ptsList); err != nil {
		return
	}
	if sel.index, err = parseList(*indexList); err != nil {
		return
	}
	options := extract.Options{}
	if options.PID, err = extract.ParsePID(*pid); err != nil {
		return
	}
	if options.Values, err = extract.OpenValues(*valuesPath, *valuesKey); err != nil {
		return
	}
	if *tmp == "" {
		*tmp = filepath.Dir(*output)
	}
	in, err := os.Open(*input)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()
	d := &dumper{selection: sel, dir: *tmp}
	defer func() {
		err = errors.Join(err, d.remove())
	}()
	options.Visit = d.visit
	if err = options.PrepareValues(in); err != nil {
		return
	}
	if _, err = extract.Run(in, nil, options); err != nil {
		return
	}
	if err = d.write(*output, map[string]any{"tool": "m2vcfeat", "input": *input, "values": *valuesPath, "values_key": *valuesKey}); err != nil {
		return
	}
	fmt.Fprintf(log, "m2vcfeat: %d pictures written, %d chosen pictures not found\n", d.count, len(d.missing()))
	return
}

// parseList parses a comma-separated list of integers, or the integers of a
// file, one per line, if s is @file. It returns nil for an empty s.
func parseList(s string) (set map[int64]bool, err error) {
	if s == "" {
		return
	}
	var items []string
	if name, ok := strings.CutPrefix(s, "@"); ok {
		var f *os.File
		if f, err = os.Open(name); err != nil {
			return
		}
		defer func() {
			err = errors.Join(err, f.Close())
		}()
		scanner := bufio.NewScanner(f)
		for scanner.Scan() {
			items = append(items, scanner.Text())
		}
		if err = scanner.Err(); err != nil {
			return
		}
	} else {
		items = strings.Split(s, ",")
	}
	set = map[int64]bool{}
	for _, item := range items {
		if item = strings.TrimSpace(item); item == "" {
			continue
		}
		var v int64
		if v, err = strconv.ParseInt(item, 10, 64); err != nil {
			return
		}
		set[v] = true
	}
	return
}

// dumper computes the features of the chosen pictures and collects them.
type dumper struct {
	// selection chooses the pictures.
	selection selection
	// dir is the directory of the temporary files.
	dir string
	// x, s and mask buffer the features of a picture.
	x, s []float32
	mask []bool
	// streams hold x, s and mask of the pictures; pts, index and types the
	// other arrays.
	streams []*npz.Stream
	pts     []int64
	index   []int32
	types   []uint8
	// width and height are the size of the pictures in macroblocks.
	width, height int
	// count is the number of pictures written.
	count int
	// foundPTS and foundIndex hold the time stamps and decode indices of
	// the pictures written.
	foundPTS, foundIndex map[int64]bool
}

// visit is Options.Visit.
func (d *dumper) visit(p *extract.Picture) (err error) {
	if !d.selection.selected(p) {
		return
	}
	g, o := p.Grid, p.Output
	n := g.Width * g.Height
	if d.streams == nil {
		d.width, d.height = g.Width, g.Height
		d.x, d.s, d.mask = make([]float32, feature.Channels*n), make([]float32, feature.Scalars), make([]bool, n)
		d.foundPTS, d.foundIndex = map[int64]bool{}, map[int64]bool{}
		for _, a := range []struct {
			dtype npz.DType
			inner []int
		}{
			{npz.F4, []int{feature.Channels, g.Height, g.Width}},
			{npz.F4, []int{feature.Scalars}},
			{npz.B1, []int{g.Height, g.Width}},
		} {
			var s *npz.Stream
			if s, err = npz.NewStream(d.dir, a.dtype, a.inner, 1); err != nil {
				return
			}
			d.streams = append(d.streams, s)
		}
	}
	if err = feature.Compute(g, o, feature.Picture{CodingType: p.CodingType, Activity: p.Activity, ActivityKnown: p.ActivityKnown}, d.x, d.s); err != nil {
		return
	}
	for i := range d.mask {
		d.mask[i] = o.Lost[i] || o.Reach[i]
	}
	for i, row := range [][]byte{npz.Append(nil, d.x...), npz.Append(nil, d.s...), npz.Append(nil, d.mask...)} {
		if _, err = d.streams[i].Write(row); err != nil {
			return
		}
	}
	d.pts = append(d.pts, p.PTS)
	d.index = append(d.index, int32(p.DecodeIndex))
	d.types = append(d.types, uint8(p.CodingType))
	d.foundPTS[p.PTS], d.foundIndex[int64(p.DecodeIndex)] = true, true
	d.count++
	return
}

// missing returns the chosen time stamps and indices that were not found,
// as "pts N" and "index N".
func (d *dumper) missing() (out []string) {
	out = []string{}
	for _, s := range []struct {
		name  string
		set   map[int64]bool
		found map[int64]bool
	}{{"pts", d.selection.pts, d.foundPTS}, {"index", d.selection.index, d.foundIndex}} {
		for _, v := range slices.Sorted(maps.Keys(s.set)) {
			if !s.found[v] {
				out = append(out, fmt.Sprintf("%s %d", s.name, v))
			}
		}
	}
	return
}

// write writes the archive to a temporary file that replaces output when it
// is complete.
func (d *dumper) write(output string, meta map[string]any) (err error) {
	if d.streams == nil {
		err = errors.New("no chosen picture was found")
		return
	}
	out, err := os.CreateTemp(filepath.Dir(output), "."+filepath.Base(output)+".*.tmp")
	if err != nil {
		return
	}
	done := false
	defer func() {
		if !done {
			err = errors.Join(err, out.Close(), os.Remove(out.Name()))
		}
	}()
	z := npz.NewWriter(out, 1)
	for i, name := range []string{"x", "s", "mask"} {
		if err = z.AddStream(name, d.streams[i]); err != nil {
			return
		}
	}
	meta["feature_schema"] = feature.Schema
	meta["channels"] = feature.ChannelNames
	meta["scalars"] = feature.ScalarNames
	meta["width"], meta["height"] = d.width, d.height
	meta["missing"] = d.missing()
	data, err := json.Marshal(meta)
	if err != nil {
		return
	}
	if err = npz.AddValues(z, "pts", []int{len(d.pts)}, d.pts); err != nil {
		return
	}
	if err = npz.AddValues(z, "decode_index", []int{len(d.index)}, d.index); err != nil {
		return
	}
	if err = npz.AddValues(z, "coding_type", []int{len(d.types)}, d.types); err != nil {
		return
	}
	if err = npz.AddValues(z, "meta", []int{len(data)}, data); err != nil {
		return
	}
	if err = z.Close(); err != nil {
		return
	}
	done = true
	if err = out.Close(); err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
		return
	}
	if err = os.Chmod(out.Name(), 0o644); err == nil {
		err = os.Rename(out.Name(), output)
	}
	if err != nil {
		err = errors.Join(err, os.Remove(out.Name()))
	}
	return
}

// remove deletes the temporary files.
func (d *dumper) remove() (err error) {
	for _, s := range d.streams {
		err = errors.Join(err, s.Remove())
	}
	return
}
