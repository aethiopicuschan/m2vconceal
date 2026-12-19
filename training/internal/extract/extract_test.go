package extract_test

import (
	"bytes"
	"compress/flate"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/aethiopicuschan/tsfixer/pkg/ts"
	"github.com/aethiopicuschan/tsfixer/pkg/ts/tstest"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/state"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// The layout of the synthetic streams.
const (
	// videoPID carries the video, audioPID another stream.
	videoPID = 0x111
	audioPID = 0x112
	// period is the frame period at 29.97 frames per second.
	period = 3003
	// base is the presentation time of temporal_reference 0.
	base = 900000
)

// sequence is that of the synthetic streams: 64x48 interlaced, 4x4
// macroblocks.
var sequence = m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4}

// syntax returns the syntax of a frame picture of the synthetic streams.
func syntax(t m2vsyntax.PictureCodingType) (p m2vsyntax.Picture) {
	p = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      4,
		FCode:        [2][2]uint8{{15, 15}, {15, 15}},
	}
	switch t {
	case m2vsyntax.PictureP:
		p.FCode[0] = [2]uint8{3, 3}
	case m2vsyntax.PictureB:
		p.FCode = [2][2]uint8{{3, 3}, {3, 3}}
	}
	return
}

// picture returns a coded frame picture with slices in the given rows (all
// four if none are given): I pictures are intra coded with
// quantiser_scale_code 4; P pictures (quantiser 6) have the vector (2, 4) in
// columns 0 and 3 and skip the two between; B pictures (quantiser 8) are
// bidirectional with (1, 0) and (-1, 0) in columns 0 to 2 (two skipped) and
// backward with (0, 2) in column 3.
func picture(t m2vsyntax.PictureCodingType, tr int, rows ...int) (data []byte) {
	s := syntax(t)
	data = m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: tr, Syntax: s, TopFieldFirst: true})
	var slice []byte
	switch t {
	case m2vsyntax.PictureI:
		slice = m2vtest.Slice(s, 4, 0, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra)
	case m2vsyntax.PictureP:
		slice = m2vtest.Slice(s, 6, 0, m2vtest.Frame(m2vtest.MV(2, 4), nil), m2vtest.Skip, m2vtest.Skip, m2vtest.Frame(m2vtest.MV(2, 4), nil))
	case m2vsyntax.PictureB:
		slice = m2vtest.Slice(s, 8, 0, m2vtest.Frame(m2vtest.MV(1, 0), m2vtest.MV(-1, 0)), m2vtest.Skip, m2vtest.Skip, m2vtest.Frame(nil, m2vtest.MV(0, 2)))
	}
	if len(rows) == 0 {
		rows = []int{0, 1, 2, 3}
	}
	for _, row := range rows {
		data = append(data, m2vtest.SliceElement(row, slice)...)
	}
	return
}

// start returns the headers in front of the first picture.
func start() (data []byte) {
	data = append(m2vtest.SequenceHeader(sequence), m2vtest.GOPHeader(false, false)...)
	return
}

// unit is a PES packet of the video stream.
type unit struct {
	// pts and dts are its time stamps; -1 leaves them out.
	pts, dts int64
	// es is its payload.
	es []byte
}

// pts returns the presentation time of a temporal_reference.
func pts(tr int) (t int64) {
	t = base + int64(tr)*period
	return
}

// anchorUnit returns a PES packet of a reference picture presented at tr
// and decoded at the presentation time of the reference picture before it.
func anchorUnit(tr int, previous int, es []byte) (u unit) {
	u = unit{pts: pts(tr), dts: pts(previous), es: es}
	return
}

// bUnit returns a PES packet of a B picture.
func bUnit(tr int, es []byte) (u unit) {
	u = unit{pts: pts(tr), dts: -1, es: es}
	return
}

// timestamp converts a time stamp, -1 meaning none.
func timestamp(t int64) (v ts.Timestamp) {
	v = ts.NoTimestamp
	if t >= 0 {
		v = ts.Timestamp(t)
	}
	return
}

// transport returns a transport stream with the units on videoPID and a
// packet of audio after each, and the indices of the first packet of each
// unit.
func transport(units ...unit) (data []byte, first []int) {
	b := tstest.NewBuilder()
	b.AddProgram(ts.Program{
		Number: 1,
		PMTPID: 0x1F0,
		PCRPID: videoPID,
		Streams: []ts.Stream{
			{PID: audioPID, Type: ts.StreamTypeAACADTS},
			{PID: videoPID, Type: ts.StreamTypeMPEG2Video},
		},
	}).PSI()
	for _, u := range units {
		f, _ := b.PES(videoPID, ts.PES{
			Header:  ts.PESHeader{StreamID: 0xE0, PTS: timestamp(u.pts), DTS: timestamp(u.dts), Unbounded: true},
			Payload: u.es,
		})
		first = append(first, f)
		b.PES(audioPID, ts.PES{Header: ts.PESHeader{StreamID: 0xC0, PTS: timestamp(u.pts)}, Payload: []byte{0xFF, 0xF1, 1, 2}})
	}
	data = b.Bytes()
	return
}

// gop returns the units of I2 B0 B1 P5 B3 B4 P8 B6 B7 in decode order,
// leaving out those whose temporal_reference is in skip.
func gop(skip ...int) (units []unit) {
	units = anchors(3, skip...)
	return
}

// anchors returns the units of a group of pictures with n reference
// pictures in decode order, I2 B0 B1 P5 B3 B4 P8 B6 B7 P11 B9 B10 and so
// on, leaving out those whose temporal_reference is in skip.
func anchors(n int, skip ...int) (units []unit) {
	for i := range n {
		tr := 3*i + 2
		all := []unit{
			anchorUnit(tr, tr-3, picture(m2vsyntax.PictureP, tr)),
			bUnit(tr-2, picture(m2vsyntax.PictureB, tr-2)),
			bUnit(tr-1, picture(m2vsyntax.PictureB, tr-1)),
		}
		if i == 0 {
			all[0] = anchorUnit(tr, -1, append(start(), picture(m2vsyntax.PictureI, tr)...))
		}
		for j, u := range all {
			if !slices.Contains(skip, []int{tr, tr - 2, tr - 1}[j]) {
				units = append(units, u)
			}
		}
	}
	return
}

// result is a decoded archive.
type result struct {
	// arrays are the arrays by name.
	arrays map[string]npz.Array
	// meta is the decoded meta JSON.
	meta map[string]any
	// counts are those Run returned.
	counts extract.Counts
}

// run extracts a stream and reads the archive back.
func run(t *testing.T, data []byte, pid int) (r result, err error) {
	t.Helper()
	var out bytes.Buffer
	r.counts, err = extract.Run(bytes.NewReader(data), &out, extract.Options{PID: pid, TempDir: t.TempDir(), Level: flate.BestSpeed, Meta: map[string]any{"tool": "test"}})
	if err != nil {
		return
	}
	r.arrays, err = npz.Read(bytes.NewReader(out.Bytes()), int64(out.Len()))
	if err != nil {
		return
	}
	err = json.Unmarshal(npz.Decode[uint8](r.arrays["meta"].Data), &r.meta)
	return
}

// values returns the values of an array.
func values[T npz.Element](r result, name string) (v []T) {
	v = npz.Decode[T](r.arrays[name].Data)
	return
}

// row returns the values of an array for picture i.
func row[T npz.Element](r result, name string, i int) (v []T) {
	all := values[T](r, name)
	n := len(all) / r.arrays[name].Shape[0]
	v = all[i*n : (i+1)*n]
	return
}

// halves returns the half precision values of an array for picture i.
func halves(r result, name string, i int) (v []float32) {
	for _, h := range row[npz.Float16](r, name, i) {
		v = append(v, h.Float32())
	}
	return
}

// repeat returns n copies of v.
func repeat[T any](v T, n int) (out []T) {
	for range n {
		out = append(out, v)
	}
	return
}

func TestSchema(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	n := 9
	want := map[string]struct {
		dtype npz.DType
		shape []int
	}{
		"decode_index":   {npz.I4, []int{n}},
		"unit_index":     {npz.I4, []int{n}},
		"pts":            {npz.I8, []int{n}},
		"dts":            {npz.I8, []int{n}},
		"pts_derived":    {npz.B1, []int{n}},
		"coding_type":    {npz.U1, []int{n}},
		"tr":             {npz.I2, []int{n}},
		"displayed":      {npz.B1, []int{n}},
		"eos":            {npz.B1, []int{n}},
		"misref":         {npz.B1, []int{n, 2}},
		"distance":       {npz.I1, []int{n, 2}},
		"lost_rows":      {npz.I2, []int{n}},
		"intact_mbs":     {npz.I4, []int{n}},
		"activity":       {npz.I4, []int{n}},
		"activity_known": {npz.B1, []int{n}},
		"b3_picture":     {npz.F4, []int{n}},
		"quantiser":      {npz.U1, []int{n, 4}},
		"lost":           {npz.U1, []int{n, 4, 4}},
		"reach":          {npz.U1, []int{n, 4, 4}},
		"frac":           {npz.F2, []int{n, 4, 4}},
		"max":            {npz.F2, []int{n, 4, 4}},
		"b3":             {npz.F2, []int{n, 4, 4}},
		"intra":          {npz.U1, []int{n, 4, 4}},
		"skipped":        {npz.U1, []int{n, 4, 4}},
		"coded":          {npz.U1, []int{n, 4, 4}},
		"fwd":            {npz.U1, []int{n, 4, 4}},
		"bwd":            {npz.U1, []int{n, 4, 4}},
		"field":          {npz.U1, []int{n, 4, 4}},
		"mv":             {npz.I2, []int{n, 4, 4, 4}},
		"mvdiff":         {npz.I2, []int{n, 4, 4}},
		"bits":           {npz.I2, []int{n, 4, 4}},
		"src_motion":     {npz.F2, []int{n, 4, 4}},
		"src_intra":      {npz.U1, []int{n, 4, 4}},
		"src_lost":       {npz.U1, []int{n, 4, 4}},
		"src_damage":     {npz.F2, []int{n, 4, 4}},
		"prop_value":     {npz.F2, []int{n, 4, 4}},
		"src_unknown":    {npz.B1, []int{n}},
	}
	assert.Len(t, r.arrays, len(want)+1)
	for name, w := range want {
		a, ok := r.arrays[name]
		if assert.True(t, ok, name) {
			assert.Equal(t, w.dtype, a.DType, name)
			assert.Equal(t, w.shape, a.Shape, name)
		}
	}
	assert.Equal(t, npz.U1, r.arrays["meta"].DType)
	assert.Equal(t, "test", r.meta["tool"])
	assert.Equal(t, float64(extract.Schema), r.meta["schema"])
	assert.Equal(t, float64(videoPID), r.meta["pid"])
	assert.Equal(t, float64(4), r.meta["width"])
	assert.Equal(t, float64(4), r.meta["height"])
	assert.Equal(t, float64(64), r.meta["horizontal_size"])
	assert.Equal(t, float64(48), r.meta["vertical_size"])
	assert.Equal(t, float64(period), r.meta["frame_period"])
	counts, ok := r.meta["counts"].(map[string]any)
	if assert.True(t, ok) {
		assert.Equal(t, float64(9), counts["pictures_written"])
		assert.Equal(t, float64(9), counts["units"])
	}
	assert.Equal(t, extract.Counts{Units: 9, Pictures: 9, Written: 9, AnchorsStored: 3}, r.counts)
}

func TestCleanGOP(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	r, err := run(t, data, videoPID)
	if !assert.NoError(t, err) {
		return
	}
	trs := []int16{2, 0, 1, 5, 3, 4, 8, 6, 7}
	assert.Equal(t, []int32{0, 1, 2, 3, 4, 5, 6, 7, 8}, values[int32](r, "decode_index"))
	assert.Equal(t, []int32{0, 1, 2, 3, 4, 5, 6, 7, 8}, values[int32](r, "unit_index"))
	assert.Equal(t, trs, values[int16](r, "tr"))
	assert.Equal(t, []uint8{1, 3, 3, 2, 3, 3, 2, 3, 3}, values[uint8](r, "coding_type"))
	var wantPTS []int64
	for _, tr := range trs {
		wantPTS = append(wantPTS, pts(int(tr)))
	}
	assert.Equal(t, wantPTS, values[int64](r, "pts"))
	assert.Equal(t, []int64{pts(-1), pts(0), pts(1), pts(2), pts(3), pts(4), pts(5), pts(6), pts(7)}, values[int64](r, "dts"))
	assert.Equal(t, repeat(false, 9), values[bool](r, "pts_derived"))
	// FFmpeg drops the leading B pictures of the open GOP at the start.
	assert.Equal(t, []bool{true, false, false, true, true, true, true, true, true}, values[bool](r, "displayed"))
	assert.Equal(t, []bool{false, false, false, false, false, false, false, false, true}, values[bool](r, "eos"))
	assert.Equal(t, repeat(false, 18), values[bool](r, "misref"))
	assert.Equal(t, []int8{0, 0, 0, 0, 0, 0, 3, 0, 1, -2, 2, -1, 3, 0, 1, -2, 2, -1}, values[int8](r, "distance"))
	assert.Equal(t, repeat(int16(0), 9), values[int16](r, "lost_rows"))
	assert.Equal(t, repeat(int32(16), 9), values[int32](r, "intact_mbs"))
	assert.Equal(t, repeat(uint8(0), 9*16), values[uint8](r, "lost"))
	assert.Equal(t, repeat(uint8(0), 9*16), values[uint8](r, "reach"))
	assert.Equal(t, repeat(float32(0), 16), halves(r, "frac", 4))
	assert.Equal(t, repeat(float32(0), 9), values[float32](r, "b3_picture"))
	assert.Equal(t, []uint8{4, 4, 4, 4}, row[uint8](r, "quantiser", 0))
	assert.Equal(t, []uint8{6, 6, 6, 6}, row[uint8](r, "quantiser", 3))
	assert.Equal(t, []uint8{8, 8, 8, 8}, row[uint8](r, "quantiser", 4))

	// I picture: all intra.
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "intra", 0))
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "coded", 0))
	assert.Equal(t, repeat(int16(0), 64), row[int16](r, "mv", 0))
	assert.Equal(t, []bool{false}, row[bool](r, "activity_known", 0))

	// P picture: (2, 4) in columns 0 and 3, skipped between.
	pRow := []uint8{0, 1, 1, 0}
	pMV := []int16{2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 0, 0}
	assert.Equal(t, append(append(append(append([]uint8{}, pRow...), pRow...), pRow...), pRow...), row[uint8](r, "skipped", 3))
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "fwd", 3))
	assert.Equal(t, repeat(uint8(0), 16), row[uint8](r, "bwd", 3))
	assert.Equal(t, repeat(uint8(0), 16), row[uint8](r, "coded", 3))
	assert.Equal(t, repeat(uint8(0), 16), row[uint8](r, "field", 3))
	assert.Equal(t, pMV, row[int16](r, "mv", 3)[:16])
	bits := row[int16](r, "bits", 3)
	assert.Positive(t, bits[0])
	assert.Equal(t, int16(0), bits[1])
	assert.Equal(t, int16(0), bits[2])
	assert.Positive(t, bits[3])
	// Activity of the rows: (|2|+|4|)*16 = 96 for the vectors, 0 for the
	// skipped macroblocks.
	assert.Equal(t, []int32{48}, row[int32](r, "activity", 3))
	assert.Equal(t, []bool{true}, row[bool](r, "activity_known", 3))

	// B picture: bidirectional in columns 0 to 2, backward in 3.
	bMV := []int16{1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 0, 0, 0, 2}
	assert.Equal(t, bMV, row[int16](r, "mv", 4)[:16])
	assert.Equal(t, []uint8{1, 1, 1, 0}, row[uint8](r, "fwd", 4)[:4])
	assert.Equal(t, []uint8{1, 1, 1, 1}, row[uint8](r, "bwd", 4)[:4])
	assert.Equal(t, repeat(int16(0), 16), row[int16](r, "mvdiff", 4))

	// Concealment sources: nothing before I2, then I2 for P5, and I2 with
	// P5 for B3, counted per source. P5 moves by (2+4)/4 = 1.5 pixels in
	// columns 0 and 3.
	assert.Equal(t, []bool{true, true, true, false, false, false, false, false, false}, values[bool](r, "src_unknown"))
	assert.Equal(t, repeat(float32(1), 16), halves(r, "src_damage", 0))
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "src_intra", 3))
	assert.Equal(t, repeat(float32(0), 16), halves(r, "src_motion", 3))
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "src_intra", 4))
	assert.Equal(t, []float32{0.75, 0, 0, 0.75}, halves(r, "src_motion", 4)[:4])
	assert.Equal(t, []float32{1.5, 0, 0, 1.5}, halves(r, "src_motion", 6)[:4])
	assert.Equal(t, repeat(uint8(0), 16), row[uint8](r, "src_intra", 6))
	assert.Equal(t, repeat(float32(0), 16), halves(r, "src_damage", 4))
	assert.Equal(t, repeat(float32(0), 9*16), func() (all []float32) {
		for i := range 9 {
			all = append(all, halves(r, "prop_value", i)...)
		}
		return
	}())
}

func TestLostAnchor(t *testing.T) {
	t.Parallel()

	// P8 is lost entirely: I2 B0 B1 P5 B3 B4 [P8] B6 B7 P11 B9 B10.
	data, _ := transport(anchors(4, 8)...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, []int16{2, 0, 1, 5, 3, 4, 6, 7, 11, 9, 10}, values[int16](r, "tr"))
	assert.Equal(t, []bool{
		false, false, // I2
		false, false, // B0, not displayed
		false, false, // B1, not displayed
		false, false, // P5
		false, false, // B3
		false, false, // B4
		true, true, // B6 lies after P5, the newest reference picture
		true, true, // B7
		true, false, // P11 is decoded at 8, not at 5
		true, false, // B9: P11 was not decoded after P5
		true, false, // B10
	}, values[bool](r, "misref"))
	// A misreferenced direction reaches every predicted macroblock.
	assert.Equal(t, repeat(uint8(1), 16), row[uint8](r, "reach", 6))
	assert.Equal(t, repeat(float32(1), 16), halves(r, "frac", 6))
	assert.Equal(t, repeat(float32(64), 16), halves(r, "b3", 6))
	// Column 3 of B9 is predicted backward only, from the right reference
	// picture P11, which is damaged everywhere since it was predicted from
	// the wrong one.
	assert.Equal(t, []uint8{1, 1, 1, 1}, row[uint8](r, "reach", 9)[:4])
	assert.Equal(t, []float32{1, 1, 1, 1}, halves(r, "max", 9)[:4])
}

func TestLostRows(t *testing.T) {
	t.Parallel()

	// P5 lost its last row.
	units := gop()
	units[3].es = picture(m2vsyntax.PictureP, 5, 0, 1, 2)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, int16(1), values[int16](r, "lost_rows")[3])
	assert.Equal(t, int32(12), values[int32](r, "intact_mbs")[3])
	wantLost := append(repeat(uint8(0), 12), repeat(uint8(1), 4)...)
	assert.Equal(t, wantLost, row[uint8](r, "lost", 3))
	assert.Equal(t, wantLost, row[uint8](r, "reach", 3))
	assert.Equal(t, append(repeat(float32(0), 12), repeat(float32(1), 4)...), halves(r, "frac", 3))
	assert.Equal(t, uint8(0), row[uint8](r, "quantiser", 3)[3])
	// The score of P5 is its activity (48/16 = 3 half samples) times the
	// share of lost rows, 1/4.
	assert.Equal(t, float32(0.75), values[float32](r, "b3_picture")[3])
	assert.Equal(t, append(repeat(float32(0), 12), repeat(float32(0.75), 4)...), halves(r, "b3", 3))
	// The vertical vector of B3 to P5 is 0 except in column 3, (0, 2):
	// one line down from row 2 reaches row 3 with 1 of 16 lines.
	reach := row[uint8](r, "reach", 4)
	assert.Equal(t, []uint8{0, 0, 0, 0}, reach[:4])
	assert.Equal(t, []uint8{0, 0, 0, 1}, reach[8:12])
	assert.Equal(t, []uint8{1, 1, 1, 1}, reach[12:16])
	frac := halves(r, "frac", 4)
	assert.Equal(t, float32(1.0/16), frac[11])
	assert.Equal(t, []bool{false, false}, row[bool](r, "misref", 4))
	// The values of P5 are its reach: B3 averages 0 from I2 and 1 from
	// P5 in row 3, and takes 1 or 1/16 of it backward in column 3.
	assert.Equal(t, append(repeat(uint8(0), 12), repeat(uint8(1), 4)...), row[uint8](r, "src_lost", 4))
	value := halves(r, "prop_value", 4)
	assert.Equal(t, []float32{0, 0, 0, 1.0 / 16}, value[8:12])
	assert.Equal(t, []float32{0.5, 0.5, 0.5, 1}, value[12:16])
	// P8 moves (2, 4) half samples in column 0: 2 of 16 lines of row 2
	// come from row 3.
	assert.Equal(t, float32(0.125), halves(r, "prop_value", 6)[8])
	assert.Equal(t, append(repeat(float32(0), 12), repeat(float32(1), 4)...), halves(r, "src_damage", 6))
}

func TestBothSources(t *testing.T) {
	t.Parallel()

	// I2 B0 B1 I5 B3 B4, both I pictures without their last row: B3 and B4
	// conceal from two intra sources in rows 0 to 2 and from two lost ones
	// in row 3.
	units := gop()[:6]
	units[0].es = append(start(), picture(m2vsyntax.PictureI, 2, 0, 1, 2)...)
	units[3].es = picture(m2vsyntax.PictureI, 5, 0, 1, 2)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	want := append(repeat(uint8(2), 12), repeat(uint8(0), 4)...)
	assert.Equal(t, want, row[uint8](r, "src_intra", 4))
	assert.Equal(t, append(repeat(uint8(0), 12), repeat(uint8(2), 4)...), row[uint8](r, "src_lost", 4))
	// I5 conceals from I2 alone.
	assert.Equal(t, append(repeat(uint8(1), 12), repeat(uint8(0), 4)...), row[uint8](r, "src_intra", 3))
}

func TestSeveralPicturesInAUnit(t *testing.T) {
	t.Parallel()

	units := gop()
	// B3 and B4 come in one PES packet with the time stamp of B3.
	units[4].es = append(units[4].es, units[5].es...)
	units = append(units[:5], units[6:]...)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, []int16{2, 0, 1, 5, 3, 4, 8, 6, 7}, values[int16](r, "tr"))
	assert.Equal(t, []int32{0, 1, 2, 3, 4, 4, 5, 6, 7}, values[int32](r, "unit_index"))
	assert.Equal(t, []bool{false, false, false, false, false, true, false, false, false}, values[bool](r, "pts_derived"))
	assert.Equal(t, pts(4), values[int64](r, "pts")[5])
	assert.Equal(t, int64(-1), values[int64](r, "dts")[5])
	assert.Equal(t, 8, r.counts.Units)
}

func TestAnchorAndBInAUnit(t *testing.T) {
	t.Parallel()

	units := gop()
	// P5 and B3 come in one PES packet with the time stamps of P5: B3 is
	// presented 2 frames before P5, not 1022 frames after it.
	units[3].es = append(units[3].es, units[4].es...)
	units = append(units[:4], units[5:]...)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, []int16{2, 0, 1, 5, 3, 4, 8, 6, 7}, values[int16](r, "tr"))
	assert.Equal(t, []int32{0, 1, 2, 3, 3, 4, 5, 6, 7}, values[int32](r, "unit_index"))
	assert.Equal(t, []bool{false, false, false, false, true, false, false, false, false}, values[bool](r, "pts_derived"))
	assert.Equal(t, pts(3), values[int64](r, "pts")[4])
	assert.Equal(t, int64(-1), values[int64](r, "dts")[4])
	assert.Equal(t, []bool{false, false}, row[bool](r, "misref", 4))
	assert.Equal(t, []int8{1, -2}, row[int8](r, "distance", 4))
}

func TestDerive(t *testing.T) {
	t.Parallel()

	const modulo = int64(1) << 33
	testcases := []struct {
		name    string
		pts     int64
		trDelta int
		period  int64
		want    int64
	}{
		{name: "same picture", pts: 9000, trDelta: 0, period: 3003, want: 9000},
		{name: "later picture", pts: 9000, trDelta: 1, period: 3003, want: 12003},
		{name: "earlier picture", pts: 9000, trDelta: -2, period: 3003, want: 2994},
		{name: "temporal_reference wraps forward", pts: 9000, trDelta: 0 - 1023, period: 3003, want: 12003},
		{name: "temporal_reference wraps backward", pts: 9000, trDelta: 1022 - 0, period: 3003, want: 2994},
		{name: "largest step forward", pts: 0, trDelta: 511, period: 1, want: 511},
		{name: "largest step backward", pts: 1000, trDelta: 512, period: 1, want: 488},
		{name: "time stamp wraps forward", pts: modulo - 1000, trDelta: 1, period: 3003, want: 2003},
		{name: "time stamp wraps backward", pts: 1000, trDelta: -2, period: 3003, want: modulo - 5006},
		{name: "unknown time stamp", pts: -1, trDelta: 1, period: 3003, want: -1},
		{name: "unknown frame period", pts: 9000, trDelta: 1, period: 0, want: -1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, extract.Derive(tc.pts, tc.trDelta, tc.period))
		})
	}
}

func TestDerivedTimestampWraps(t *testing.T) {
	t.Parallel()

	units := gop()
	// B0 and B1 come in one PES packet whose time stamp is just below the
	// wrap of 33 bits; temporal_reference goes from 1023 to 0.
	b1023 := picture(m2vsyntax.PictureB, 1023)
	units[1] = unit{pts: 1<<33 - 1000, dts: -1, es: append(b1023, picture(m2vsyntax.PictureB, 0)...)}
	units = append(units[:2], units[3:]...)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, int64(period-1000), values[int64](r, "pts")[2])
	assert.True(t, values[bool](r, "pts_derived")[2])
}

func TestUndescribedPictures(t *testing.T) {
	t.Parallel()

	field := syntax(m2vsyntax.PictureB)
	field.Structure = m2vsyntax.TopField
	units := append([]unit{
		// A P picture before the first sequence header.
		anchorUnit(10, 7, picture(m2vsyntax.PictureP, 10)),
	}, gop()...)
	// A pair of B field pictures instead of B7.
	units[len(units)-1].es = append(
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 7, Syntax: field}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 7, Syntax: field})...,
	)
	data, _ := transport(units...)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, extract.Counts{Units: 10, Pictures: 11, NoSequence: 1, Unsupported: 2, Written: 8, AnchorsStored: 3}, r.counts)
	assert.Equal(t, []int32{1, 2, 3, 4, 5, 6, 7, 8}, values[int32](r, "decode_index"))
	// The picture before the sequence does not end the leading B rule.
	assert.Equal(t, []bool{true, false, false, true, true, true, true, true}, values[bool](r, "displayed"))
}

func TestSource(t *testing.T) {
	t.Parallel()

	field := syntax(m2vsyntax.PictureB)
	field.Structure = m2vsyntax.TopField
	units := append([]unit{anchorUnit(10, 7, picture(m2vsyntax.PictureP, 10))}, gop()...)
	units[len(units)-1].es = append(
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 7, Syntax: field}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 7, Syntax: field})...,
	)
	data, _ := transport(units...)
	type call struct {
		index  int
		pts    int64
		skip   bool
		anchor state.Anchor
	}
	var calls []call
	var visits []int
	counts, err := extract.Run(bytes.NewReader(data), nil, extract.Options{
		PID: -1,
		Source: func(s *extract.Source) (err error) {
			assert.NotNil(t, s.Picture)
			calls = append(calls, call{index: s.DecodeIndex, pts: s.PTS, skip: s.Skip, anchor: s.Anchor})
			return
		},
		Visit: func(p *extract.Picture) (err error) {
			visits = append(visits, p.DecodeIndex)
			return
		},
	})
	if !assert.NoError(t, err) {
		return
	}
	// The picture before the sequence header and the second field are not
	// passed; the first field is skipped as a B picture.
	want := []call{}
	for i, tr := range []int{2, 0, 1, 5, 3, 4, 8, 6} {
		want = append(want, call{index: 1 + i, pts: pts(tr)})
	}
	want = append(want, call{index: 9, pts: pts(7), skip: true, anchor: state.AnchorNo})
	assert.Equal(t, want, calls)
	assert.Equal(t, []int{1, 2, 3, 4, 5, 6, 7, 8}, visits)
	assert.Equal(t, 8, counts.Written)

	// An error ends Run, for a picture stepped with and for a skipped one.
	stop := errors.New("stop")
	for _, at := range []int{3, 9} {
		_, err = extract.Run(bytes.NewReader(data), nil, extract.Options{PID: -1, Source: func(s *extract.Source) (err error) {
			if s.DecodeIndex == at {
				err = stop
			}
			return
		}})
		assert.ErrorIs(t, err, stop)
	}
}

func TestHeaderLost(t *testing.T) {
	t.Parallel()

	data, first := transport(gop()...)
	// Invert the packet_start_code_prefix of the PES packet of B4.
	p := data[first[5]*ts.PacketSize:]
	offset := 4
	if p[3]&0x20 != 0 {
		offset += 1 + int(p[4])
	}
	data = tstest.Corrupt(data, first[5], offset, 3)
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, 1, r.counts.UnitsHeaderLost)
	assert.Equal(t, 8, r.counts.Written)
	assert.Equal(t, []int16{2, 0, 1, 5, 3, 8, 6, 7}, values[int16](r, "tr"))
}

func TestLostPackets(t *testing.T) {
	t.Parallel()

	units := gop()
	// Zero stuffing makes the PES packet of B7, the last one, span several
	// transport packets.
	units[8].es = append(slices.Clip(units[8].es), make([]byte, 600)...)
	data, first := transport(units...)
	testcases := []struct {
		name     string
		drop     int
		want     extract.Counts
		wantMeta string
	}{
		{
			// The PES packet of B4 is lost: the PES packet of B3 ends with a
			// gap, as in a stream that was not trimmed.
			name:     "video packet",
			drop:     first[5],
			want:     extract.Counts{Units: 8, UnitsWithGaps: 1, Pictures: 8, Written: 8, AnchorsStored: 3},
			wantMeta: "units_with_gaps",
		},
		{
			// The audio packet in front of the PES packet of B6 is lost.
			name:     "audio packet",
			drop:     first[6] - 1,
			want:     extract.Counts{Units: 9, UnitsWithSuspects: 1, Pictures: 9, Written: 9, AnchorsStored: 3},
			wantMeta: "units_with_suspects",
		},
		{
			// The second transport packet of B7 is lost.
			name:     "video packet of the last unit",
			drop:     first[8] + 1,
			want:     extract.Counts{Units: 9, UnitsWithGaps: 1, GapAtEnd: true, Pictures: 9, Written: 9, AnchorsStored: 3},
			wantMeta: "units_with_gaps",
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			r, err := run(t, tstest.Drop(data, tc.drop), -1)
			if !assert.NoError(t, err) {
				return
			}
			assert.Equal(t, tc.want, r.counts)
			if counts, ok := r.meta["counts"].(map[string]any); assert.True(t, ok) {
				assert.Equal(t, float64(1), counts[tc.wantMeta])
			}
		})
	}
}

func TestNoPictures(t *testing.T) {
	t.Parallel()

	data, _ := transport(unit{pts: pts(0), dts: -1, es: picture(m2vsyntax.PictureI, 0)})
	r, err := run(t, data, -1)
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, extract.Counts{Units: 1, Pictures: 1, NoSequence: 1}, r.counts)
	assert.Equal(t, []int{0}, r.arrays["pts"].Shape)
	assert.Equal(t, []int{0, 0, 0}, r.arrays["lost"].Shape)
	assert.Equal(t, []int{0, 0, 0, 4}, r.arrays["mv"].Shape)
	assert.Equal(t, []int{0, 0}, r.arrays["quantiser"].Shape)
}

func TestNoVideo(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	testcases := []struct {
		name string
		data []byte
		pid  int
	}{
		{name: "no such PID", data: data, pid: 0x200},
		{name: "empty input", data: nil, pid: -1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := run(t, tc.data, tc.pid)
			assert.ErrorIs(t, err, extract.ErrNoVideo)
		})
	}
}
