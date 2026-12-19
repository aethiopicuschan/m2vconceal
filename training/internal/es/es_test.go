package es_test

import (
	"bytes"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/training/internal/es"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

func TestSplit(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name    string
		payload []byte
		want    []es.Element
	}{
		{name: "empty"},
		{name: "no start code", payload: []byte{1, 2, 3, 0, 0}},
		{
			name:    "leading bytes are dropped",
			payload: []byte{9, 9, 0, 0, 1, 0xB3, 1, 2},
			want:    []es.Element{{Code: 0xB3, Offset: 2, Data: []byte{1, 2}}},
		},
		{
			name:    "two elements with stuffing",
			payload: []byte{0, 0, 1, 0x00, 7, 0, 0, 0, 0, 1, 0x01, 8},
			want: []es.Element{
				{Code: 0x00, Offset: 0, Data: []byte{7, 0, 0}},
				{Code: 0x01, Offset: 7, Data: []byte{8}},
			},
		},
		{
			name:    "empty element",
			payload: []byte{0, 0, 1, 0xB7, 0, 0, 1, 0xB3},
			want: []es.Element{
				{Code: 0xB7, Offset: 0, Data: []byte{}},
				{Code: 0xB3, Offset: 4, Data: []byte{}},
			},
		},
		{
			name:    "prefix without value at the end",
			payload: []byte{0, 0, 1, 0xB8, 5, 0, 0, 1},
			want:    []es.Element{{Code: 0xB8, Offset: 0, Data: []byte{5}}},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, es.Split(nil, tc.payload))
		})
	}
}

func TestFramePeriod(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		code uint8
		n, d uint8
		want int64
	}{
		{name: "forbidden", code: 0, want: 0},
		{name: "23.976", code: 1, want: 3754},
		{name: "24", code: 2, want: 3750},
		{name: "25", code: 3, want: 3600},
		{name: "29.97", code: 4, want: 3003},
		{name: "30", code: 5, want: 3000},
		{name: "50", code: 6, want: 1800},
		{name: "59.94", code: 7, want: 1502},
		{name: "60", code: 8, want: 1500},
		{name: "reserved", code: 9, want: 0},
		{name: "29.97 doubled by the extension", code: 4, n: 1, want: 1502},
		{name: "30 halved by the extension", code: 5, d: 1, want: 6000},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := es.Sequence{FrameRateCode: tc.code, FrameRateExtensionN: tc.n, FrameRateExtensionD: tc.d}
			assert.Equal(t, tc.want, s.FramePeriod())
		})
	}
}

func TestMBSize(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name          string
		sequence      es.Sequence
		width, height int
	}{
		{name: "1440x1080 interlaced", sequence: es.Sequence{HorizontalSize: 1440, VerticalSize: 1080}, width: 90, height: 68},
		{name: "1920x1080 progressive", sequence: es.Sequence{HorizontalSize: 1920, VerticalSize: 1080, Progressive: true}, width: 120, height: 68},
		{name: "720x480 interlaced", sequence: es.Sequence{HorizontalSize: 720, VerticalSize: 480}, width: 45, height: 30},
		{name: "1280x720 progressive", sequence: es.Sequence{HorizontalSize: 1280, VerticalSize: 720, Progressive: true}, width: 80, height: 45},
		{name: "odd sizes interlaced", sequence: es.Sequence{HorizontalSize: 17, VerticalSize: 33}, width: 2, height: 4},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.width, tc.sequence.MBWidth())
			assert.Equal(t, tc.height, tc.sequence.MBHeight())
		})
	}
}

// sequence is the sequence of the tests: 64x48 interlaced at 29.97 frames
// per second, 4x4 macroblocks.
var sequence = m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4}

// syntax returns the syntax of a frame picture of the test sequence.
func syntax(t m2vsyntax.PictureCodingType) (p m2vsyntax.Picture) {
	p = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      4,
	}
	switch t {
	case m2vsyntax.PictureP:
		p.FCode = [2][2]uint8{{3, 3}, {15, 15}}
	case m2vsyntax.PictureB:
		p.FCode = [2][2]uint8{{3, 3}, {3, 3}}
	default:
		p.FCode = [2][2]uint8{{15, 15}, {15, 15}}
	}
	return
}

// join concatenates byte slices.
func join(parts ...[]byte) (data []byte) {
	data = bytes.Join(parts, nil)
	return
}

func TestParse(t *testing.T) {
	t.Parallel()

	i := syntax(m2vsyntax.PictureI)
	p := syntax(m2vsyntax.PictureP)
	islice := m2vtest.Slice(i, 4, 0, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra)
	pslice := m2vtest.Slice(p, 6, 0, m2vtest.Frame(m2vtest.MV(2, 4), nil), m2vtest.Skip, m2vtest.Skip, m2vtest.Frame(m2vtest.MV(2, 4), nil))
	first := join(
		m2vtest.SequenceHeader(sequence),
		m2vtest.GOPHeader(true, false),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 2, Syntax: i, TopFieldFirst: true}),
		m2vtest.SliceElement(0, islice), m2vtest.SliceElement(1, islice),
		m2vtest.SliceElement(2, islice), m2vtest.SliceElement(3, islice),
	)
	second := join(
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 5, Syntax: p}),
		m2vtest.SliceElement(0, pslice), m2vtest.SliceElement(2, pslice),
		m2vtest.Element(es.CodeSequenceEnd, nil),
	)
	var parser es.Parser
	_, ok := parser.Sequence()
	assert.False(t, ok)

	pictures := parser.Parse(first)
	if assert.Len(t, pictures, 1) {
		pic := pictures[0]
		assert.NoError(t, pic.Err)
		assert.True(t, pic.SequenceHeader)
		assert.True(t, pic.GOP)
		assert.True(t, pic.ClosedGOP)
		assert.False(t, pic.BrokenLink)
		assert.Equal(t, 2, pic.TemporalReference)
		assert.Equal(t, i, pic.Syntax)
		assert.True(t, pic.CodingExtension)
		assert.True(t, pic.TopFieldFirst)
		assert.True(t, pic.QScaleType)
		assert.True(t, pic.AlternateScan)
		assert.False(t, pic.ProgressiveFrame)
		assert.Equal(t, 4, pic.MBHeight)
		assert.Equal(t, int64(3003), pic.Sequence.FramePeriod())
		assert.Equal(t, 64, pic.Sequence.HorizontalSize)
		assert.Equal(t, 48, pic.Sequence.VerticalSize)
		assert.Equal(t, uint8(0x44), pic.Sequence.ProfileAndLevel)
		if assert.Len(t, pic.Slices, 4) {
			for row, s := range pic.Slices {
				assert.Equal(t, row, s.Row)
				assert.True(t, s.Intact)
				assert.Equal(t, islice, s.Data)
			}
		}
		g, err := grid.Build(grid.Input{Syntax: pic.Syntax, MBHeight: pic.MBHeight, Slices: pic.Slices})
		assert.NoError(t, err)
		assert.Equal(t, 16, g.Intact)
	}

	pictures = parser.Parse(second)
	if assert.Len(t, pictures, 1) {
		pic := pictures[0]
		assert.NoError(t, pic.Err)
		assert.False(t, pic.SequenceHeader)
		assert.False(t, pic.GOP)
		assert.Equal(t, 5, pic.TemporalReference)
		assert.Equal(t, p, pic.Syntax)
		assert.False(t, pic.TopFieldFirst)
		assert.Equal(t, []grid.Slice{{Row: 0, Data: pslice, Intact: true}, {Row: 2, Data: pslice, Intact: true}}, pic.Slices)
		g, err := grid.Build(grid.Input{Syntax: pic.Syntax, MBHeight: pic.MBHeight, Slices: pic.Slices})
		assert.NoError(t, err)
		assert.Equal(t, 8, g.Intact)
		assert.Equal(t, 2, g.LostRows)
		assert.Equal(t, m2vsyntax.MotionVector{X: 2, Y: 4}, g.At(3, 2).Vectors[0][m2vsyntax.Forward])
	}
	s, ok := parser.Sequence()
	assert.True(t, ok)
	assert.Equal(t, 64, s.HorizontalSize)
	assert.Equal(t, 0, parser.Stray())
	assert.Equal(t, 0, parser.Invalid())
}

func TestParseSeveralPictures(t *testing.T) {
	t.Parallel()

	b := syntax(m2vsyntax.PictureB)
	bslice := m2vtest.Slice(b, 8, 0, m2vtest.Frame(m2vtest.MV(1, 0), m2vtest.MV(-1, 0)), m2vtest.Skip, m2vtest.Skip, m2vtest.Frame(nil, m2vtest.MV(0, 2)))
	payload := join(
		m2vtest.SliceElement(0, bslice), // stray: in front of every picture
		m2vtest.SequenceHeader(sequence),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 0, Syntax: b}),
		m2vtest.SliceElement(0, bslice),
		m2vtest.Element(es.CodeUserData, []byte{1, 2, 3}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 1, Syntax: b}),
		m2vtest.SliceElement(1, bslice),
		m2vtest.GOPHeader(false, true),
		m2vtest.SliceElement(2, bslice), // stray: the GOP header ended the picture
	)
	var parser es.Parser
	pictures := parser.Parse(payload)
	if assert.Len(t, pictures, 2) {
		assert.True(t, pictures[0].SequenceHeader)
		assert.False(t, pictures[1].SequenceHeader)
		assert.Equal(t, 0, pictures[0].TemporalReference)
		assert.Equal(t, 1, pictures[1].TemporalReference)
		assert.Len(t, pictures[0].Slices, 1)
		if assert.Len(t, pictures[1].Slices, 1) {
			assert.Equal(t, 1, pictures[1].Slices[0].Row)
		}
		assert.Less(t, pictures[0].Offset, pictures[1].Offset)
	}
	assert.Equal(t, 2, parser.Stray())
}

func TestParseErrors(t *testing.T) {
	t.Parallel()

	p := syntax(m2vsyntax.PictureP)
	field := p
	field.Structure = m2vsyntax.TopField
	invalidType := p
	invalidType.CodingType = 4
	var extended m2vtest.BitWriter
	extended.Write(1, 4)    // extension_start_code_identifier
	extended.Write(0x44, 8) // profile_and_level_indication
	extended.Write(0, 1)    // progressive_sequence
	extended.Write(1, 2)    // chroma_format 4:2:0
	extended.Write(1, 2)    // horizontal_size_extension
	extended.Write(1, 2)    // vertical_size_extension
	extended.Write(0, 23)   // the rest
	header := m2vtest.SequenceHeader(m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4, MPEG1: true})
	testcases := []struct {
		name    string
		payload []byte
		want    error
		invalid int
	}{
		{
			name:    "picture before the first sequence header",
			payload: m2vtest.PictureHeader(m2vtest.Picture{Syntax: p}),
			want:    es.ErrNoSequence,
		},
		{
			name:    "truncated picture header before the first sequence header",
			payload: m2vtest.Element(es.CodePicture, []byte{1}),
			want:    es.ErrNoSequence,
		},
		{
			name:    "picture_coding_type 4 before the first sequence header",
			payload: m2vtest.PictureHeader(m2vtest.Picture{Syntax: invalidType}),
			want:    es.ErrNoSequence,
		},
		{
			name:    "truncated picture_coding_extension before the first sequence header",
			payload: join(m2vtest.PictureHeader(m2vtest.Picture{Syntax: p, NoExtension: true}), m2vtest.Element(es.CodeExtension, []byte{0x8F, 0xFF})),
			want:    es.ErrNoSequence,
		},
		{
			name:    "MPEG-1 sequence",
			payload: join(header, m2vtest.PictureHeader(m2vtest.Picture{Syntax: p})),
			want:    es.ErrUnsupported,
		},
		{
			name:    "no picture_coding_extension",
			payload: join(m2vtest.SequenceHeader(sequence), m2vtest.PictureHeader(m2vtest.Picture{Syntax: p, NoExtension: true})),
			want:    es.ErrUnsupported,
		},
		{
			name:    "field picture",
			payload: join(m2vtest.SequenceHeader(sequence), m2vtest.PictureHeader(m2vtest.Picture{Syntax: field})),
			want:    es.ErrUnsupported,
		},
		{
			name: "4:2:2",
			payload: join(
				m2vtest.SequenceHeader(m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4, ChromaFormat: m2vsyntax.Chroma422}),
				m2vtest.PictureHeader(m2vtest.Picture{Syntax: p}),
			),
			want: es.ErrUnsupported,
		},
		{
			name:    "too tall with the size extensions",
			payload: join(header, m2vtest.Element(es.CodeExtension, extended.Bytes()), m2vtest.PictureHeader(m2vtest.Picture{Syntax: p})),
			want:    es.ErrUnsupported,
		},
		{
			name:    "picture_coding_type 4",
			payload: join(m2vtest.SequenceHeader(sequence), m2vtest.PictureHeader(m2vtest.Picture{Syntax: invalidType})),
			want:    es.ErrInvalid,
		},
		{
			name:    "truncated picture header",
			payload: join(m2vtest.SequenceHeader(sequence), m2vtest.Element(es.CodePicture, []byte{1})),
			want:    es.ErrInvalid,
		},
		{
			name:    "truncated picture_coding_extension",
			payload: join(m2vtest.SequenceHeader(sequence), m2vtest.PictureHeader(m2vtest.Picture{Syntax: p, NoExtension: true}), m2vtest.Element(es.CodeExtension, []byte{0x8F, 0xFF})),
			want:    es.ErrInvalid,
		},
		{
			name:    "truncated sequence header",
			payload: join(m2vtest.Element(es.CodeSequenceHeader, []byte{4, 0, 0x30}), m2vtest.PictureHeader(m2vtest.Picture{Syntax: p})),
			want:    es.ErrNoSequence,
			invalid: 1,
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var parser es.Parser
			pictures := parser.Parse(tc.payload)
			if assert.Len(t, pictures, 1) {
				assert.ErrorIs(t, pictures[0].Err, tc.want)
			}
			assert.Equal(t, tc.invalid, parser.Invalid())
		})
	}
}

func TestSizeExtension(t *testing.T) {
	t.Parallel()

	var extended m2vtest.BitWriter
	extended.Write(1, 4)    // extension_start_code_identifier
	extended.Write(0x44, 8) // profile_and_level_indication
	extended.Write(1, 1)    // progressive_sequence
	extended.Write(1, 2)    // chroma_format 4:2:0
	extended.Write(1, 2)    // horizontal_size_extension
	extended.Write(0, 2)    // vertical_size_extension
	extended.Write(0, 12)   // bit_rate_extension
	extended.Write(1, 1)    // marker_bit
	extended.Write(0, 8)    // vbv_buffer_size_extension
	extended.Write(1, 1)    // low_delay
	extended.Write(1, 2)    // frame_rate_extension_n
	extended.Write(0, 5)    // frame_rate_extension_d
	header := m2vtest.SequenceHeader(m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4, MPEG1: true})
	var parser es.Parser
	parser.Parse(join(header, m2vtest.Element(es.CodeExtension, extended.Bytes())))
	s, ok := parser.Sequence()
	assert.True(t, ok)
	assert.True(t, s.Extension)
	assert.Equal(t, 4096+64, s.HorizontalSize)
	assert.Equal(t, 48, s.VerticalSize)
	assert.True(t, s.Progressive)
	assert.True(t, s.LowDelay)
	assert.Equal(t, m2vsyntax.Chroma420, s.ChromaFormat)
	assert.Equal(t, int64(1502), s.FramePeriod())
	assert.Equal(t, 260, s.MBWidth())
	assert.Equal(t, 3, s.MBHeight())
}
