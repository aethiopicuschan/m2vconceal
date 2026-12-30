package frames

import (
	"errors"
	"fmt"
	"io"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// Options configures a Pairer. Zero fields take the defaults, which were
// measured on broadcasts with injected losses decoded by FFmpeg: with them,
// every picture whose frame the decoder output got it, except the second
// of two pictures with the same time stamp.
type Options struct {
	// Lead is the number of buffered frames presented after a picture at
	// which the Pairer takes the decoder's output to have passed the
	// picture: the picture then has no frame. The decoder outputs the
	// frames in display order, except around a lost reference picture,
	// where the frame of a picture can come out after frames presented
	// after it: mostly up to 6, rarely more than 10. Frames already handed
	// to pictures do not count, so 8 missed none in whole realisations.
	// Default 8.
	Lead int
	// Window is the time, in 90 kHz units, by which a buffered frame may be
	// presented before the picture asked for. An earlier frame is dropped,
	// since no picture that follows in decode order is presented that much
	// earlier: a B picture comes right after its backward reference
	// picture. Such frames belong to pictures that the caller does not ask
	// for, such as pictures that the decoder outputs but the tracking does
	// not take as displayed, or pictures in front of the first sequence
	// header that the extraction leaves out. Default 27000 (0.3 s, 9 frames
	// at 29.97 frames per second).
	Window int64
	// Capacity is the greatest number of frames buffered. A Pairer that
	// would need more returns an error that wraps ErrBuffer: the frames do
	// not belong to the stream, or they are far out of order. It must
	// exceed Lead, or it is raised to Lead+1. Without frames that share a
	// time stamp, a Pairer buffers at most the frames presented within
	// Window before the picture asked for (8 at 29.97 frames per second)
	// and Lead-1 frames presented after it, 15 with the defaults. Default
	// 24 (56 MB of 1440x1080 frames), which leaves room for frames with
	// the same time stamp and for higher frame rates; whole realisations
	// needed at most 11.
	Capacity int
}

// The defaults of Options.
const (
	DefaultLead     = 8
	DefaultWindow   = 27000
	DefaultCapacity = 24
)

// Counts tells what a Pairer did.
type Counts struct {
	// Read is the number of frames read, NoPTS those of them without a
	// time stamp, which are never paired.
	Read  int `json:"read"`
	NoPTS int `json:"no_pts"`
	// Paired is the number of calls of Frame that returned a frame, and
	// Missing the number that returned none.
	Paired  int `json:"paired"`
	Missing int `json:"missing"`
	// Dropped is the number of frames dropped since they were presented
	// more than Window before the picture asked for, and Left the number
	// buffered or unread when Drain was called.
	Dropped int `json:"dropped"`
	Left    int `json:"left"`
	// MaxBuffered is the greatest number of frames buffered at once.
	MaxBuffered int `json:"max_buffered"`
}

// entry is a buffered frame.
type entry struct {
	// pts is its time stamp.
	pts int64
	// frame is the frame.
	frame pixel.Frame
}

// Pairer hands the coded pictures of a stream, in decode order, the frames
// that a decoder output for them, read from a stream of frames in output
// order. It reads ahead only as far as needed and reuses the buffers of the
// frames, so that it does not allocate once Capacity frames were buffered.
// It is not safe for concurrent use.
type Pairer struct {
	// reader reads the frames.
	reader *Reader
	// options are those of NewPairer with the defaults filled in.
	options Options
	// buffer holds the frames read ahead, in the order read; free holds
	// entries to reuse.
	buffer []*entry
	free   []*entry
	// out is the entry returned by the last call of Frame, nil if none.
	out *entry
	// eof reports that the stream has ended.
	eof bool
	// counts are those of Counts.
	counts Counts
}

// NewPairer returns a Pairer that reads frames from r.
func NewPairer(r io.Reader, o Options) (p *Pairer) {
	if o.Lead <= 0 {
		o.Lead = DefaultLead
	}
	if o.Window <= 0 {
		o.Window = DefaultWindow
	}
	if o.Capacity <= 0 {
		o.Capacity = DefaultCapacity
	}
	o.Capacity = max(o.Capacity, o.Lead+1)
	p = &Pairer{reader: NewReader(r), options: o}
	return
}

// timestampModulo is the wrap-around point of a 33-bit time stamp.
const timestampModulo = int64(1) << 33

// sub returns a-b, wrapped on 33 bits into -2^32 to 2^32-1.
func sub(a int64, b int64) (d int64) {
	d = (a - b) & (timestampModulo - 1)
	if d >= timestampModulo/2 {
		d -= timestampModulo
	}
	return
}

// Frame returns the frame of the picture presented at pts (33 bits, or -1
// if unknown), or nil if it has none: if pts is -1, the stream ended
// without it, or Lead frames presented after it were read first. Frames
// with the same time stamp go to the pictures that ask for it in the order
// read. Buffered frames presented more than Window before pts are dropped.
// The frame stays valid until the next call of Frame or Drain; the caller
// copies what it keeps.
//
// It returns an error if the stream of frames is invalid, or one that wraps
// ErrBuffer if it would buffer more than Capacity frames.
func (p *Pairer) Frame(pts int64) (f *pixel.Frame, err error) {
	p.recycle()
	if pts < 0 {
		p.counts.Missing++
		return
	}
	p.prune(pts)
	for {
		if k := p.find(pts); k >= 0 {
			p.out = p.buffer[k]
			p.buffer = append(p.buffer[:k], p.buffer[k+1:]...)
			f = &p.out.frame
			p.counts.Paired++
			return
		}
		if p.eof || p.passed(pts) {
			p.counts.Missing++
			return
		}
		if len(p.buffer) >= p.options.Capacity {
			err = errors.Join(ErrBuffer, fmt.Errorf("more than %d decoded frames buffered while looking for the frame of PTS %d: the frames do not belong to the stream, or are far out of order", p.options.Capacity, pts))
			return
		}
		if err = p.read(); err != nil {
			return
		}
		p.prune(pts)
	}
}

// recycle returns the entry of the last call of Frame to the free list.
func (p *Pairer) recycle() {
	if p.out != nil {
		p.free = append(p.free, p.out)
		p.out = nil
	}
}

// prune drops the buffered frames presented more than Window before pts.
func (p *Pairer) prune(pts int64) {
	kept := p.buffer[:0]
	for _, e := range p.buffer {
		if sub(e.pts, pts) < -p.options.Window {
			p.free = append(p.free, e)
			p.counts.Dropped++
			continue
		}
		kept = append(kept, e)
	}
	clear(p.buffer[len(kept):])
	p.buffer = kept
}

// find returns the index of the first buffered frame presented at pts, or
// -1.
func (p *Pairer) find(pts int64) (k int) {
	k = -1
	for i, e := range p.buffer {
		if e.pts == pts {
			k = i
			return
		}
	}
	return
}

// passed reports that Lead buffered frames are presented after pts.
func (p *Pairer) passed(pts int64) (ok bool) {
	later := 0
	for _, e := range p.buffer {
		if sub(e.pts, pts) > 0 {
			later++
		}
	}
	ok = later >= p.options.Lead
	return
}

// read reads the next frame into the buffer, or notes the end of the
// stream. A frame without a time stamp is counted and dropped.
func (p *Pairer) read() (err error) {
	var e *entry
	if n := len(p.free); n > 0 {
		e, p.free = p.free[n-1], p.free[:n-1]
	} else {
		e = &entry{}
	}
	pts, err := p.reader.Next(&e.frame)
	if err != nil {
		p.free = append(p.free, e)
		if err == io.EOF {
			p.eof, err = true, nil
		}
		return
	}
	p.counts.Read++
	if pts < 0 {
		p.counts.NoPTS++
		p.free = append(p.free, e)
		return
	}
	e.pts = pts
	p.buffer = append(p.buffer, e)
	p.counts.MaxBuffered = max(p.counts.MaxBuffered, len(p.buffer))
	return
}

// Drain reads the rest of the stream, so that the writer of the stream is
// not left blocked, and counts the frames buffered or read as Left. It
// returns an error if the rest of the stream is invalid.
func (p *Pairer) Drain() (err error) {
	p.recycle()
	p.counts.Left += len(p.buffer)
	p.free = append(p.free, p.buffer...)
	clear(p.buffer)
	p.buffer = p.buffer[:0]
	for !p.eof {
		read := p.counts.Read
		if err = p.read(); err != nil {
			return
		}
		if p.counts.Read > read && len(p.buffer) > 0 {
			p.counts.Left++
			p.free = append(p.free, p.buffer[0])
			p.buffer = p.buffer[:0]
		}
	}
	return
}

// DefaultMinPaired is the default least fraction of the calls of
// Pairer.Frame that return a frame (Counts.Check). On broadcasts with
// injected losses decoded by FFmpeg, all but about 0.1% of them did.
const DefaultMinPaired = 0.9

// Check returns an error that wraps ErrPairing if fewer than minPaired of
// the calls of Frame returned a frame: the frames do not belong to the
// stream, their time stamps are off, or the stream of frames ended early,
// such as when its writer failed. It returns nil if Frame was never called,
// or if minPaired is not positive.
func (c Counts) Check(minPaired float64) (err error) {
	asked := c.Paired + c.Missing
	if minPaired <= 0 || asked == 0 || float64(c.Paired) >= minPaired*float64(asked) {
		return
	}
	err = errors.Join(ErrPairing, fmt.Errorf("%d of %d pictures got a frame (at least %.0f%% needed), from %d frames read: the frames do not belong to the stream, their time stamps are off, or their stream ended early", c.Paired, asked, 100*minPaired, c.Read))
	return
}

// Counts returns what the Pairer did so far.
func (p *Pairer) Counts() (c Counts) {
	c = p.counts
	return
}
