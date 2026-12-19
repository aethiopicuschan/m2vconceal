package extract_test

import (
	"bytes"
	"compress/flate"
	"errors"
	"io"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

func TestAmbiguousTimes(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name    string
		pts     []int64
		derived []bool
		want    map[int]bool
	}{
		{name: "unique", pts: []int64{1, 2, 3}, derived: []bool{false, true, false}, want: map[int]bool{}},
		{name: "two exact", pts: []int64{1, 2, 1}, derived: []bool{false, false, false}, want: map[int]bool{0: true, 2: true}},
		{name: "one exact and one derived", pts: []int64{1, 2, 1}, derived: []bool{true, false, false}, want: map[int]bool{0: true}},
		{name: "two derived", pts: []int64{1, 1}, derived: []bool{true, true}, want: map[int]bool{0: true, 1: true}},
		{name: "two exact and one derived", pts: []int64{1, 1, 1}, derived: []bool{false, true, false}, want: map[int]bool{0: true, 1: true, 2: true}},
		{name: "unknown time stamps", pts: []int64{-1, -1}, derived: []bool{false, false}, want: map[int]bool{}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, extract.AmbiguousTimes(tc.pts, tc.derived))
		})
	}
}

// resized returns a PES packet of an intra coded picture of 2 by 3
// macroblocks with a sequence header, presented at tr.
func resized(tr int, previous int) (u unit) {
	s := syntax(m2vsyntax.PictureI)
	s.MBWidth = 2
	es := append(m2vtest.SequenceHeader(m2vtest.Sequence{Width: 32, Height: 48, FrameRateCode: 4}), m2vtest.GOPHeader(true, false)...)
	es = append(es, m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: tr, Syntax: s, TopFieldFirst: true})...)
	slice := m2vtest.Slice(s, 4, 0, m2vtest.Intra, m2vtest.Intra)
	for row := range 3 {
		es = append(es, m2vtest.SliceElement(row, slice)...)
	}
	u = anchorUnit(tr, previous, es)
	return
}

func TestAmbiguous(t *testing.T) {
	t.Parallel()

	// P8 has the time stamp of P5, and B7 carries B6 as well: B6 takes the
	// time stamp of B7 and derives its own, pts(6), which B4 also has.
	units := gop()
	units[6].pts = pts(5)
	units[5].pts = pts(6)
	units[8].es = append(picture(m2vsyntax.PictureB, 7), picture(m2vsyntax.PictureB, 6)...)
	units = append(units[:7], units[8:]...)
	// Pictures with the time stamp of I2 that are not written leave I2
	// alone: one of another size, a pair of field pictures and a picture
	// before the first sequence header.
	field := syntax(m2vsyntax.PictureB)
	field.Structure = m2vsyntax.TopField
	pair := append(m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 0, Syntax: field}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 0, Syntax: field})...)
	units = append(units, resized(2, 8), bUnit(2, pair))
	units = append([]unit{anchorUnit(2, -1, picture(m2vsyntax.PictureP, 2))}, units...)
	data, _ := transport(units...)
	indices, err := extract.Ambiguous(bytes.NewReader(data), -1)
	if !assert.NoError(t, err) {
		return
	}
	// Decode order: P2 (no sequence) I2 B0 B1 P5 B3 B4(6) P8(5) B7 B6(derived
	// 6) I2' (resized) B2 B2 (fields).
	assert.Equal(t, map[int]bool{4: true, 7: true, 9: true}, indices)

	_, err = extract.Ambiguous(bytes.NewReader(data), 0x200)
	assert.ErrorIs(t, err, extract.ErrNoVideo)
	_, err = extract.Ambiguous(iotestError{}, -1)
	assert.ErrorIs(t, err, errRead)
}

// errRead is the error of iotestError.
var errRead = errors.New("read failed")

// iotestError fails to read.
type iotestError struct{}

// Read fails.
func (iotestError) Read(p []byte) (n int, err error) {
	err = errRead
	return
}

func TestAmbiguousValues(t *testing.T) {
	t.Parallel()

	// P8 has the time stamp of P5; then a picture of 2 by 3 macroblocks
	// follows. Every time stamp has labels above 8.
	units := gop()
	units[6].pts = pts(5)
	units = append(units, resized(11, 8))
	data, _ := transport(units...)
	labels := valueArchive(t, "d_mean", []int64{pts(2), pts(5), pts(11)}, [][]float32{repeat(float32(9), 16), repeat(float32(9), 16), repeat(float32(9), 16)}, true)
	v, err := load(labels, "label:8")
	if !assert.NoError(t, err) {
		return
	}
	options := extract.Options{PID: -1, TempDir: t.TempDir(), Level: flate.BestSpeed, Values: v}
	reader := bytes.NewReader(data)
	if !assert.NoError(t, options.PrepareValues(reader)) {
		return
	}
	assert.Equal(t, map[int]bool{3: true, 6: true}, options.Ambiguous)
	var out bytes.Buffer
	counts, err := extract.Run(reader, &out, options)
	if !assert.NoError(t, err) {
		return
	}
	// I2 has values; P5 and P8 have an ambiguous time stamp, and the
	// picture of another size has none.
	assert.Equal(t, 1, counts.Resized)
	assert.Equal(t, 4, counts.AnchorsStored)
	assert.Equal(t, 1, counts.AnchorsWithValues)
	assert.Equal(t, 3, counts.AnchorsWithoutValues)
	assert.Equal(t, 2, counts.AnchorsAmbiguous)

	// Without values, nothing is read.
	none := extract.Options{}
	assert.NoError(t, none.PrepareValues(failingSeeker{}))
	assert.Nil(t, none.Ambiguous)
}

func TestPrepareValuesErrors(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	testcases := []struct {
		name string
		rs   io.ReadSeeker
		pid  int
	}{
		{name: "seek", rs: failingSeeker{}, pid: -1},
		{name: "no video", rs: bytes.NewReader(data), pid: 0x200},
		{name: "seek back", rs: &onceSeeker{Reader: bytes.NewReader(data)}, pid: -1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			o := extract.Options{PID: tc.pid, Values: failingValues{}}
			assert.Error(t, o.PrepareValues(tc.rs))
		})
	}
}

// failingSeeker fails to read and seek.
type failingSeeker struct {
	iotestError
}

// Seek fails.
func (failingSeeker) Seek(offset int64, whence int) (n int64, err error) {
	err = errRead
	return
}

// onceSeeker seeks once, then fails.
type onceSeeker struct {
	*bytes.Reader
	// used reports that it moved once.
	used bool
}

// Seek seeks the first time and fails after.
func (s *onceSeeker) Seek(offset int64, whence int) (n int64, err error) {
	if s.used {
		err = errRead
		return
	}
	s.used = true
	n, err = s.Reader.Seek(offset, whence)
	return
}

func TestMBFlag(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name       string
		prediction m2vsyntax.Prediction
		want       uint8
	}{
		{name: "frame", prediction: m2vsyntax.FramePrediction},
		{name: "field", prediction: m2vsyntax.FieldPrediction, want: 1},
		{name: "dual prime", prediction: m2vsyntax.DualPrime, want: 1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, extract.MBFlag("field", &grid.MB{Forward: true, Prediction: tc.prediction}))
		})
	}
}
