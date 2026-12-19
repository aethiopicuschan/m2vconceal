// Package m2vtest writes small synthetic MPEG-2 video elementary streams for
// the tests of the training tools: sequence, group of pictures and picture
// headers with their extensions, and slices of intra macroblocks (all
// blocks a DC of size 0), skipped macroblocks and macroblocks predicted
// with frame or field vectors and no coded blocks. It follows ISO/IEC
// 13818-2 on its own; its tests check the slices against m2vsyntax.
//
// It is meant for tests only. Functions panic when they are misused.
package m2vtest

import (
	"github.com/aethiopicuschan/m2vsyntax"
)

// startCode is the prefix of every start code.
var startCode = []byte{0, 0, 1}

// Sequence describes a sequence_header with its sequence_extension.
type Sequence struct {
	// Width and Height are horizontal_size and vertical_size, below 4096.
	Width, Height int
	// FrameRateCode is frame_rate_code.
	FrameRateCode uint8
	// Progressive is progressive_sequence.
	Progressive bool
	// MPEG1 leaves out the sequence_extension.
	MPEG1 bool
	// ChromaFormat is chroma_format; 0 means 4:2:0.
	ChromaFormat m2vsyntax.ChromaFormat
}

// SequenceHeader returns a sequence_header with its start code, followed by
// a sequence_extension unless s.MPEG1 is set.
func SequenceHeader(s Sequence) (data []byte) {
	var w BitWriter
	w.Write(uint32(s.Width), 12)
	w.Write(uint32(s.Height), 12)
	w.Write(3, 4) // aspect_ratio_information 16:9
	w.Write(uint32(s.FrameRateCode), 4)
	w.Write(50000, 18) // bit_rate_value
	w.Write(1, 1)      // marker_bit
	w.Write(112, 10)   // vbv_buffer_size_value
	w.Write(0, 1)      // constrained_parameters_flag
	w.Write(0, 1)      // load_intra_quantiser_matrix
	w.Write(0, 1)      // load_non_intra_quantiser_matrix
	data = Element(0xB3, w.Bytes())
	if s.MPEG1 {
		return
	}
	chroma := s.ChromaFormat
	if chroma == 0 {
		chroma = m2vsyntax.Chroma420
	}
	w = BitWriter{}
	w.Write(1, 4)    // extension_start_code_identifier
	w.Write(0x44, 8) // profile_and_level_indication: Main profile, High level
	w.Flag(s.Progressive)
	w.Write(uint32(chroma), 2)
	w.Write(0, 2)  // horizontal_size_extension
	w.Write(0, 2)  // vertical_size_extension
	w.Write(0, 12) // bit_rate_extension
	w.Write(1, 1)  // marker_bit
	w.Write(0, 8)  // vbv_buffer_size_extension
	w.Write(0, 1)  // low_delay
	w.Write(0, 2)  // frame_rate_extension_n
	w.Write(0, 5)  // frame_rate_extension_d
	data = append(data, Element(0xB5, w.Bytes())...)
	return
}

// GOPHeader returns a group_of_pictures_header with its start code.
func GOPHeader(closed bool, broken bool) (data []byte) {
	var w BitWriter
	w.Write(0, 6)   // drop_frame_flag and time_code_hours
	w.Write(0, 6)   // time_code_minutes
	w.Write(1, 1)   // marker_bit
	w.Write(0, 6+6) // time_code_seconds and time_code_pictures
	w.Flag(closed)
	w.Flag(broken)
	data = Element(0xB8, w.Bytes())
	return
}

// Picture describes a picture_header with its picture_coding_extension.
type Picture struct {
	// TemporalReference is temporal_reference.
	TemporalReference int
	// Syntax holds picture_coding_type, f_code, picture_structure (0 means a
	// frame picture), frame_pred_frame_dct, concealment_motion_vectors and
	// intra_vlc_format.
	Syntax m2vsyntax.Picture
	// TopFieldFirst is top_field_first.
	TopFieldFirst bool
	// NoExtension leaves out the picture_coding_extension.
	NoExtension bool
}

// PictureHeader returns a picture_header with its start code, followed by a
// picture_coding_extension unless p.NoExtension is set.
func PictureHeader(p Picture) (data []byte) {
	var w BitWriter
	w.Write(uint32(p.TemporalReference), 10)
	w.Write(uint32(p.Syntax.CodingType), 3)
	w.Write(0xFFFF, 16) // vbv_delay
	if p.Syntax.CodingType == m2vsyntax.PictureP || p.Syntax.CodingType == m2vsyntax.PictureB {
		w.Write(0, 1) // full_pel_forward_vector
		w.Write(7, 3) // forward_f_code
	}
	if p.Syntax.CodingType == m2vsyntax.PictureB {
		w.Write(0, 1) // full_pel_backward_vector
		w.Write(7, 3) // backward_f_code
	}
	w.Write(0, 1) // extra_bit_picture
	data = Element(0x00, w.Bytes())
	if p.NoExtension {
		return
	}
	structure := p.Syntax.Structure
	if structure == 0 {
		structure = m2vsyntax.FramePicture
	}
	w = BitWriter{}
	w.Write(8, 4) // extension_start_code_identifier
	for s := range 2 {
		for t := range 2 {
			f := p.Syntax.FCode[s][t]
			if f == 0 {
				f = 15
			}
			w.Write(uint32(f), 4)
		}
	}
	w.Write(0, 2) // intra_dc_precision
	w.Write(uint32(structure), 2)
	w.Flag(p.TopFieldFirst)
	w.Flag(p.Syntax.FramePredFrameDCT)
	w.Flag(p.Syntax.ConcealmentMotionVectors)
	w.Write(1, 1) // q_scale_type
	w.Flag(p.Syntax.IntraVLCFormat)
	w.Write(1, 1) // alternate_scan
	w.Write(0, 1) // repeat_first_field
	w.Write(1, 1) // chroma_420_type
	w.Write(0, 1) // progressive_frame
	w.Write(0, 1) // composite_display_flag
	data = append(data, Element(0xB5, w.Bytes())...)
	return
}

// Element returns a start code with the given value followed by data.
func Element(code byte, data []byte) (element []byte) {
	element = append(append(append([]byte(nil), startCode...), code), data...)
	return
}

// SliceElement returns a slice of the macroblock row (from 0) with its start
// code.
func SliceElement(row int, data []byte) (element []byte) {
	element = Element(byte(row+1), data)
	return
}

// BitWriter appends bit fields, most significant bit first.
type BitWriter struct {
	// data holds the bits written so far, padded with zeros to a byte.
	data []byte
	// bits is the number of bits written.
	bits int
}

// Write appends the n low bits of v.
func (w *BitWriter) Write(v uint32, n int) {
	for i := n - 1; i >= 0; i-- {
		if w.bits&7 == 0 {
			w.data = append(w.data, 0)
		}
		w.data[w.bits>>3] |= byte(v>>i&1) << (7 - w.bits&7)
		w.bits++
	}
}

// Flag appends a single bit.
func (w *BitWriter) Flag(set bool) {
	v := uint32(0)
	if set {
		v = 1
	}
	w.Write(v, 1)
}

// Len returns the number of bits written.
func (w *BitWriter) Len() (n int) {
	n = w.bits
	return
}

// Bytes returns the bits written, padded with zero bits to a whole byte.
func (w *BitWriter) Bytes() (data []byte) {
	data = w.data
	return
}
