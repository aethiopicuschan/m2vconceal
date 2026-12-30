package extract

import (
	"errors"
	"io"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/training/internal/es"
	"github.com/aethiopicuschan/tsfixer/pkg/ts"
)

// pictureTime is the time stamp of a picture that Run would write.
type pictureTime struct {
	// decodeIndex is its decode_index.
	decodeIndex int
	// pts is its presentation time stamp, -1 if unknown; derived reports
	// that it was derived from temporal_reference.
	pts     int64
	derived bool
}

// Ambiguous reads the transport stream r as Run does with the PID given,
// without tracking or writing anything, and returns the decode indices of
// the pictures that Run would write and whose presentation time stamp is
// ambiguous: another written picture has the same one, and the picture is
// not the only one among them whose time stamp is not derived. This is the
// rule by which the evaluation (join_pictures of evaluate.py) leaves out
// pictures whose labels, joined by time stamp, may belong to another
// picture; Options.Ambiguous keeps their values from being looked up for the
// same reason.
func Ambiguous(r io.Reader, pid int) (indices map[int]bool, err error) {
	x := &extractor{options: Options{PID: pid}, pid: -1, scan: true}
	t := ts.NewTransformer(r, ts.Config{Select: x.selectStream})
	if _, err = io.Copy(io.Discard, t); err != nil {
		return
	}
	if err = x.err; err != nil {
		return
	}
	if x.pid < 0 {
		err = ErrNoVideo
		return
	}
	indices = ambiguous(x.times)
	return
}

// ambiguous returns the decode indices of the pictures whose time stamp is
// ambiguous, as Ambiguous tells it.
func ambiguous(times []pictureTime) (indices map[int]bool) {
	owners := map[int64][]pictureTime{}
	for _, p := range times {
		if p.pts >= 0 {
			owners[p.pts] = append(owners[p.pts], p)
		}
	}
	indices = map[int]bool{}
	for _, own := range owners {
		if len(own) < 2 {
			continue
		}
		exact := -1
		for _, p := range own {
			if !p.derived {
				if exact >= 0 {
					exact = -1
					break
				}
				exact = p.decodeIndex
			}
		}
		for _, p := range own {
			if p.decodeIndex != exact {
				indices[p.decodeIndex] = true
			}
		}
	}
	return
}

// list adds a picture to the times if Run would write it.
func (x *extractor) list(pic *es.Picture, r *record) {
	if pic.Err != nil {
		return
	}
	g, err := grid.Build(grid.Input{Syntax: pic.Syntax, MBHeight: pic.MBHeight, Slices: pic.Slices})
	if err != nil {
		return
	}
	if !x.opened {
		x.opened = true
		x.width, x.height = g.Width, g.Height
	}
	if g.Width == x.width && g.Height == x.height {
		x.times = append(x.times, pictureTime{decodeIndex: r.decodeIndex, pts: r.pts, derived: r.derived})
	}
}

// PrepareValues sets Options.Ambiguous from the stream rs if Options.Values
// or Options.Frames is set, and seeks rs back to where it was, for Run to
// read it.
func (o *Options) PrepareValues(rs io.ReadSeeker) (err error) {
	if o.Values == nil && o.Frames == nil {
		return
	}
	start, err := rs.Seek(0, io.SeekCurrent)
	if err != nil {
		return
	}
	if o.Ambiguous, err = Ambiguous(rs, o.PID); err != nil {
		err = errors.Join(err, errors.New("cannot find the ambiguous time stamps"))
		return
	}
	_, err = rs.Seek(start, io.SeekStart)
	return
}
