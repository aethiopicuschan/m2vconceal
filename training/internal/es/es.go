// Package es reads the headers of an MPEG-2 video elementary stream and cuts
// it into coded pictures and their slices.
//
// It is the part of a decoder that m2vsyntax leaves out: m2vsyntax parses
// slices, given the fields of the headers in front of them, and this package
// finds those headers. A Parser keeps the state of the sequence across the
// PES payloads it is given, since a sequence_header comes only once per
// group of pictures in broadcasts.
//
// Field names follow ISO/IEC 13818-2.
package es

import (
	"bytes"
	"errors"
	"fmt"
	"math"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// The start codes of the elements of a video elementary stream: the byte
// behind the prefix 00 00 01.
const (
	// CodePicture is picture_start_code.
	CodePicture byte = 0x00
	// CodeSliceFirst and CodeSliceLast bound the slice_start_codes. The code
	// is the slice_vertical_position, the macroblock row from 1.
	CodeSliceFirst byte = 0x01
	CodeSliceLast  byte = 0xAF
	// CodeUserData is user_data_start_code.
	CodeUserData byte = 0xB2
	// CodeSequenceHeader is sequence_header_code.
	CodeSequenceHeader byte = 0xB3
	// CodeExtension is extension_start_code.
	CodeExtension byte = 0xB5
	// CodeSequenceEnd is sequence_end_code.
	CodeSequenceEnd byte = 0xB7
	// CodeGroup is group_start_code.
	CodeGroup byte = 0xB8
)

// The extension_start_code_identifier values the package reads.
const (
	// extensionSequence is that of sequence_extension.
	extensionSequence = 1
	// extensionPictureCoding is that of picture_coding_extension.
	extensionPictureCoding = 8
)

// MaxLines is the greatest vertical size the package describes. Taller
// pictures begin their slices with slice_vertical_position_extension, which
// m2vsyntax does not read.
const MaxLines = 2800

// Element is a start code with the data behind it.
type Element struct {
	// Code is the start code value, the byte behind 00 00 01.
	Code byte
	// Offset is the position of the first byte of the start code prefix in
	// the payload.
	Offset int
	// Data holds the bytes behind the start code value up to the next start
	// code prefix or the end of the payload. Zero bytes that stuff the
	// stream in front of the next start code are part of it.
	Data []byte
}

// startCode is the prefix of every start code.
var startCode = []byte{0, 0, 1}

// Split appends the elements of payload to dst and returns the result. Bytes
// in front of the first start code belong to no element and are left out,
// as is a start code prefix at the very end that has no value behind it.
func Split(dst []Element, payload []byte) (elements []Element) {
	elements = dst
	at := bytes.Index(payload, startCode)
	for at >= 0 && at+3 < len(payload) {
		next := bytes.Index(payload[at+4:], startCode)
		end := len(payload)
		if next >= 0 {
			next += at + 4
			end = next
		}
		elements = append(elements, Element{Code: payload[at+3], Offset: at, Data: payload[at+4 : end]})
		at = next
	}
	return
}

// frameRates holds frame_rate_value as a fraction, numerator and
// denominator, by frame_rate_code (table 6-4).
var frameRates = [...][2]int64{
	1: {24000, 1001}, 2: {24, 1}, 3: {25, 1}, 4: {30000, 1001},
	5: {30, 1}, 6: {50, 1}, 7: {60000, 1001}, 8: {60, 1},
}

// Sequence holds the fields of a sequence_header and its
// sequence_extension.
type Sequence struct {
	// HorizontalSize is horizontal_size: horizontal_size_value with
	// horizontal_size_extension in front of it.
	HorizontalSize int
	// VerticalSize is vertical_size: vertical_size_value with
	// vertical_size_extension in front of it.
	VerticalSize int
	// AspectRatio is aspect_ratio_information.
	AspectRatio uint8
	// FrameRateCode is frame_rate_code.
	FrameRateCode uint8
	// Extension reports that a sequence_extension followed the
	// sequence_header, as it must in an MPEG-2 stream. The fields below are
	// zero without it.
	Extension bool
	// ProfileAndLevel is profile_and_level_indication.
	ProfileAndLevel uint8
	// Progressive is progressive_sequence.
	Progressive bool
	// ChromaFormat is chroma_format.
	ChromaFormat m2vsyntax.ChromaFormat
	// LowDelay is low_delay.
	LowDelay bool
	// FrameRateExtensionN and FrameRateExtensionD are
	// frame_rate_extension_n and frame_rate_extension_d.
	FrameRateExtensionN uint8
	FrameRateExtensionD uint8
}

// FramePeriod returns the duration of a frame in 90 kHz units, rounded to
// the nearest integer (3003 for frame_rate_code 4, 29.97 frames per second),
// or 0 if frame_rate_code is forbidden or reserved.
func (s *Sequence) FramePeriod() (ticks int64) {
	if int(s.FrameRateCode) >= len(frameRates) || frameRates[s.FrameRateCode][0] == 0 {
		return
	}
	rate := frameRates[s.FrameRateCode]
	numerator := 90000 * rate[1] * (int64(s.FrameRateExtensionD) + 1)
	denominator := rate[0] * (int64(s.FrameRateExtensionN) + 1)
	ticks = int64(math.Round(float64(numerator) / float64(denominator)))
	return
}

// MBWidth returns the number of macroblocks in a row, mb_width.
func (s *Sequence) MBWidth() (n int) {
	n = (s.HorizontalSize + 15) / 16
	return
}

// MBHeight returns the number of macroblock rows of a frame picture: that
// of a progressive sequence counts 16 lines per row, that of an interlaced
// one is a multiple of 2 (6.3.3).
func (s *Sequence) MBHeight() (n int) {
	if s.Progressive {
		n = (s.VerticalSize + 15) / 16
	} else {
		n = 2 * ((s.VerticalSize + 31) / 32)
	}
	return
}

// Picture is a coded picture with its slices.
type Picture struct {
	// Offset is the position of the picture_start_code in the payload.
	Offset int
	// Err is nil if the picture can be described, and wraps ErrNoSequence,
	// ErrUnsupported or ErrInvalid otherwise. The other fields hold what
	// could be read.
	Err error
	// Sequence is the state of the sequence the picture belongs to.
	Sequence Sequence
	// SequenceHeader reports that a sequence_header precedes the picture in
	// the same payload.
	SequenceHeader bool
	// GOP reports that a group_of_pictures_header precedes the picture in
	// the same payload; ClosedGOP and BrokenLink are its closed_gop and
	// broken_link.
	GOP        bool
	ClosedGOP  bool
	BrokenLink bool
	// TemporalReference is temporal_reference.
	TemporalReference int
	// Syntax holds what the slices of the picture depend on, with
	// picture_coding_type in Syntax.CodingType.
	Syntax m2vsyntax.Picture
	// CodingExtension reports that a picture_coding_extension followed the
	// picture_header. The fields below are zero without it.
	CodingExtension bool
	// IntraDCPrecision is intra_dc_precision.
	IntraDCPrecision uint8
	// TopFieldFirst is top_field_first.
	TopFieldFirst bool
	// QScaleType is q_scale_type.
	QScaleType bool
	// AlternateScan is alternate_scan.
	AlternateScan bool
	// RepeatFirstField is repeat_first_field.
	RepeatFirstField bool
	// ProgressiveFrame is progressive_frame.
	ProgressiveFrame bool
	// MBHeight is the number of macroblock rows of the picture.
	MBHeight int
	// Slices are the slices of the picture in stream order: Row is the
	// slice_vertical_position minus 1, Data the bytes behind the
	// slice_start_code, and Intact is set for all of them.
	Slices []grid.Slice
}

// Parser cuts video elementary stream data into pictures. It keeps the
// state of the sequence from one call of Parse to the next. The zero value is
// ready to use. It is not safe for concurrent use.
type Parser struct {
	// sequence is the state of the sequence, valid if known is set.
	sequence Sequence
	known    bool
	// elements is a buffer for Split.
	elements []Element
	// stray counts the slices outside of any picture.
	stray int
	// invalid counts the headers outside of pictures that could not be
	// parsed.
	invalid int
}

// Sequence returns the state of the sequence; ok is false before the first
// sequence_header.
func (p *Parser) Sequence() (s Sequence, ok bool) {
	s, ok = p.sequence, p.known
	return
}

// Stray returns the number of slices that belonged to no picture so far:
// those in front of the first picture_start_code of a payload.
func (p *Parser) Stray() (n int) {
	n = p.stray
	return
}

// Invalid returns the number of sequence_headers, sequence_extensions and
// group_of_pictures_headers so far that could not be parsed and were
// ignored.
func (p *Parser) Invalid() (n int) {
	n = p.invalid
	return
}

// header is what precedes the next picture in a payload.
type header struct {
	// sequence reports a sequence_header.
	sequence bool
	// gop reports a group_of_pictures_header with the given flags.
	gop        bool
	closedGOP  bool
	brokenLink bool
}

// Parse cuts one payload, normally that of a PES packet, into its pictures
// and returns them in stream order. A picture ends at the next
// picture_start_code, sequence_header_code, group_start_code or
// sequence_end_code, or at the end of the payload; pictures that span
// payloads are not joined. The slices of the pictures alias payload.
func (p *Parser) Parse(payload []byte) (pictures []Picture) {
	p.elements = Split(p.elements[:0], payload)
	var pending header
	var current *Picture
	finish := func() {
		if current != nil {
			p.check(current)
			current = nil
		}
	}
	for _, e := range p.elements {
		switch {
		case e.Code == CodePicture:
			finish()
			pictures = append(pictures, p.picture(e, pending))
			current = &pictures[len(pictures)-1]
			pending = header{}
		case e.Code >= CodeSliceFirst && e.Code <= CodeSliceLast:
			if current == nil {
				p.stray++
				continue
			}
			current.Slices = append(current.Slices, grid.Slice{Row: int(e.Code) - 1, Data: e.Data, Intact: true})
		case e.Code == CodeSequenceHeader:
			finish()
			if err := p.sequenceHeader(e.Data); err != nil {
				p.invalid++
				continue
			}
			pending.sequence = true
		case e.Code == CodeGroup:
			finish()
			closed, broken, err := groupHeader(e.Data)
			if err != nil {
				p.invalid++
				continue
			}
			pending.gop, pending.closedGOP, pending.brokenLink = true, closed, broken
		case e.Code == CodeSequenceEnd:
			finish()
		case e.Code == CodeExtension:
			p.extension(e.Data, current)
		}
	}
	finish()
	return
}

// picture starts a picture with its picture_header.
func (p *Parser) picture(e Element, pending header) (pic Picture) {
	pic = Picture{
		Offset:         e.Offset,
		Sequence:       p.sequence,
		SequenceHeader: pending.sequence,
		GOP:            pending.gop,
		ClosedGOP:      pending.closedGOP,
		BrokenLink:     pending.brokenLink,
	}
	if len(e.Data) < 2 {
		pic.Err = errors.Join(ErrInvalid, errors.New("picture_header is truncated"))
		return
	}
	pic.TemporalReference = int(e.Data[0])<<2 | int(e.Data[1]>>6)
	pic.Syntax.CodingType = m2vsyntax.PictureCodingType(e.Data[1] >> 3 & 7)
	return
}

// check completes a picture with what follows from the sequence and sets
// Err. A picture in front of the first sequence_header reports ErrNoSequence
// even when its own headers are invalid: the decoder ignores it either way.
func (p *Parser) check(pic *Picture) {
	if !p.known {
		pic.Err = ErrNoSequence
		return
	}
	if pic.Err != nil {
		return
	}
	s := &pic.Sequence
	pic.Syntax.ChromaFormat = s.ChromaFormat
	pic.Syntax.MBWidth = s.MBWidth()
	pic.MBHeight = s.MBHeight()
	var detail string
	switch {
	case pic.Syntax.CodingType < m2vsyntax.PictureI || pic.Syntax.CodingType > m2vsyntax.PictureB:
		pic.Err = errors.Join(ErrInvalid, fmt.Errorf("picture_coding_type %d", pic.Syntax.CodingType))
		return
	case !s.Extension:
		detail = "the sequence has no sequence_extension"
	case !pic.CodingExtension:
		detail = "the picture has no picture_coding_extension"
	case pic.Syntax.Structure != m2vsyntax.FramePicture:
		detail = fmt.Sprintf("picture_structure %d is not a frame picture", pic.Syntax.Structure)
	case s.ChromaFormat != m2vsyntax.Chroma420:
		detail = fmt.Sprintf("chroma_format %d is not 4:2:0", s.ChromaFormat)
	case s.HorizontalSize < 1 || pic.Syntax.MBWidth > grid.MaxWidth:
		detail = fmt.Sprintf("horizontal_size %d", s.HorizontalSize)
	case s.VerticalSize < 1 || s.VerticalSize > MaxLines:
		detail = fmt.Sprintf("vertical_size %d", s.VerticalSize)
	default:
		return
	}
	pic.Err = errors.Join(ErrUnsupported, errors.New(detail))
}

// sequenceHeader reads a sequence_header (6.2.2.1). It starts a new
// sequence state that lacks the sequence_extension until one follows.
func (p *Parser) sequenceHeader(data []byte) (err error) {
	if len(data) < 8 {
		err = errors.Join(ErrInvalid, errors.New("sequence_header is truncated"))
		return
	}
	s := Sequence{
		HorizontalSize: int(data[0])<<4 | int(data[1]>>4),
		VerticalSize:   int(data[1]&0xF)<<8 | int(data[2]),
		AspectRatio:    data[3] >> 4,
		FrameRateCode:  data[3] & 0xF,
	}
	if s.HorizontalSize == 0 || s.VerticalSize == 0 {
		err = errors.Join(ErrInvalid, errors.New("sequence_header has a size of 0"))
		return
	}
	p.sequence, p.known = s, true
	return
}

// groupHeader reads closed_gop and broken_link of a group_of_pictures_header
// (6.2.2.6).
func groupHeader(data []byte) (closed bool, broken bool, err error) {
	if len(data) < 4 {
		err = errors.Join(ErrInvalid, errors.New("group_of_pictures_header is truncated"))
		return
	}
	// time_code takes 25 bits; closed_gop and broken_link follow.
	closed = data[3]&0x40 != 0
	broken = data[3]&0x20 != 0
	return
}

// extension reads a sequence_extension into the sequence state or a
// picture_coding_extension into the current picture. Other extensions are
// ignored.
func (p *Parser) extension(data []byte, current *Picture) {
	if len(data) < 1 {
		return
	}
	switch data[0] >> 4 {
	case extensionSequence:
		if !p.known {
			return
		}
		if len(data) < 6 {
			p.invalid++
			return
		}
		s := &p.sequence
		s.Extension = true
		s.ProfileAndLevel = data[0]<<4 | data[1]>>4
		s.Progressive = data[1]&0x8 != 0
		s.ChromaFormat = m2vsyntax.ChromaFormat(data[1] >> 1 & 3)
		s.HorizontalSize = s.HorizontalSize&0xFFF | (int(data[1]&1)<<1|int(data[2]>>7))<<12
		s.VerticalSize = s.VerticalSize&0xFFF | int(data[2]>>5&3)<<12
		s.LowDelay = data[5]&0x80 != 0
		s.FrameRateExtensionN = data[5] >> 5 & 3
		s.FrameRateExtensionD = data[5] & 0x1F
	case extensionPictureCoding:
		if current == nil || current.Err != nil || current.CodingExtension {
			return
		}
		if len(data) < 5 {
			current.Err = errors.Join(ErrInvalid, errors.New("picture_coding_extension is truncated"))
			return
		}
		pictureCoding(data, current)
	}
}

// pictureCoding reads a picture_coding_extension of at least 5 bytes
// (6.2.3.1).
func pictureCoding(data []byte, pic *Picture) {
	pic.CodingExtension = true
	pic.Syntax.FCode = [2][2]uint8{
		{data[0] & 0xF, data[1] >> 4},
		{data[1] & 0xF, data[2] >> 4},
	}
	pic.IntraDCPrecision = data[2] >> 2 & 3
	pic.Syntax.Structure = m2vsyntax.PictureStructure(data[2] & 3)
	flags := data[3]
	pic.TopFieldFirst = flags&0x80 != 0
	pic.Syntax.FramePredFrameDCT = flags&0x40 != 0
	pic.Syntax.ConcealmentMotionVectors = flags&0x20 != 0
	pic.QScaleType = flags&0x10 != 0
	pic.Syntax.IntraVLCFormat = flags&0x08 != 0
	pic.AlternateScan = flags&0x04 != 0
	pic.RepeatFirstField = flags&0x02 != 0
	// chroma_420_type is bit 0 of the fourth byte; progressive_frame follows.
	pic.ProgressiveFrame = data[4]&0x80 != 0
}
