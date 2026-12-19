package extract

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// ErrValues reports values that cannot be used: an archive without the
// arrays asked for, arrays of the wrong type or shape, or an invalid key.
var ErrValues = errors.New("extract: invalid values")

// Values gives the values of reference pictures, which Run passes to
// state.Tracker.SetValues.
type Values interface {
	// Values writes the values of the picture presented at pts, whose size
	// is width by height macroblocks, into dst, one per macroblock, row by
	// row, and reports whether there are any.
	Values(pts int64, width int, height int, dst []float32) (ok bool, err error)
}

// labelPrefix begins a key that thresholds the label d_mean.
const labelPrefix = "label:"

// ValueFile holds per-macroblock maps of pictures by presentation time
// stamp, read from a .npz archive. It implements Values.
type ValueFile struct {
	// data holds the maps, row by row, as stored; dtype is their data
	// type, F2 or F4.
	data  []byte
	dtype npz.DType
	// width and height are the size of a map; size is its number of
	// values.
	width, height, size int
	// rows maps a presentation time stamp to its map. If one is repeated,
	// the last map wins, as when the evaluation joins labels.
	rows map[int64]int
	// label reports that a value is 1 if the stored one exceeds threshold
	// and 0 else; otherwise values are taken as they are.
	label     bool
	threshold float32
}

// LoadValues reads the maps of a .npz archive of the given size that has an
// int64 array "pts" [N] and float maps [N, height, width] by key:
//
//   - "label:T" takes the array d_mean of a labels archive and turns it into
//     1 where d_mean > T and 0 elsewhere, the label of visible damage at the
//     threshold T;
//   - any other key is the name of an array of float16 or float32 values
//     that are taken as they are, such as "visible" of predictions.
//
// Errors wrap ErrValues.
func LoadValues(r io.ReaderAt, size int64, key string) (v *ValueFile, err error) {
	v = &ValueFile{}
	name := key
	if t, ok := strings.CutPrefix(key, labelPrefix); ok {
		threshold, parseErr := strconv.ParseFloat(t, 32)
		if parseErr != nil || math.IsNaN(threshold) {
			err = errors.Join(ErrValues, fmt.Errorf("key %q has no threshold", key), parseErr)
			return
		}
		name, v.label, v.threshold = "d_mean", true, float32(threshold)
	}
	arrays, err := npz.ReadArrays(r, size, "pts", name)
	if err != nil {
		err = errors.Join(ErrValues, err)
		return
	}
	pts, maps := arrays["pts"], arrays[name]
	switch {
	case pts.DType != npz.I8 || len(pts.Shape) != 1:
		err = fmt.Errorf("pts is %s %v, not int64 [N]", pts.DType, pts.Shape)
	case maps.DType != npz.F2 && maps.DType != npz.F4:
		err = fmt.Errorf("%s is %s, not float16 or float32", name, maps.DType)
	case len(maps.Shape) != 3 || maps.Shape[0] != pts.Shape[0]:
		err = fmt.Errorf("%s has the shape %v, not [%d, height, width]", name, maps.Shape, pts.Shape[0])
	}
	if err != nil {
		err = errors.Join(ErrValues, err)
		return
	}
	v.data, v.dtype = maps.Data, maps.DType
	v.height, v.width = maps.Shape[1], maps.Shape[2]
	v.size = v.height * v.width
	v.rows = map[int64]int{}
	for i, p := range npz.Decode[int64](pts.Data) {
		v.rows[p] = i
	}
	return
}

// Values writes the map of the picture presented at pts into dst. It
// returns an error that wraps ErrValues if the maps are not width by height
// macroblocks or dst does not hold as many values, whether or not there is
// a map for pts: the maps of an archive all have one size, which must be
// that of the stream.
func (v *ValueFile) Values(pts int64, width int, height int, dst []float32) (ok bool, err error) {
	if v.width != width || v.height != height || len(dst) != v.size {
		err = errors.Join(ErrValues, fmt.Errorf("maps of %dx%d macroblocks for %dx%d (%d values)", v.width, v.height, width, height, len(dst)))
		return
	}
	row, found := v.rows[pts]
	if !found {
		return
	}
	for i := range dst {
		var value float32
		if v.dtype == npz.F2 {
			value = f16.Float16(binary.LittleEndian.Uint16(v.data[2*(row*v.size+i):])).Float32()
		} else {
			value = math.Float32frombits(binary.LittleEndian.Uint32(v.data[4*(row*v.size+i):]))
		}
		if v.label {
			value = flag(value > v.threshold)
		}
		dst[i] = value
	}
	ok = true
	return
}

// flag returns 1 if set and 0 else.
func flag(set bool) (v float32) {
	if set {
		v = 1
	}
	return
}

// OpenValues loads the values of the archive at path with the given key, as
// the flags -values and -values-key of the commands give them, or returns
// nil if both are empty.
func OpenValues(path string, key string) (v Values, err error) {
	switch {
	case path == "" && key == "":
		return
	case path == "" || key == "":
		err = errors.Join(ErrValues, errors.New("-values and -values-key go together"))
		return
	}
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, f.Close())
	}()
	info, err := f.Stat()
	if err != nil {
		return
	}
	file, err := LoadValues(f, info.Size(), key)
	if err != nil {
		err = errors.Join(err, errors.New(path))
		return
	}
	v = file
	return
}

// ParsePID parses a PID as the flag -pid of the commands gives it, such as
// 0x111; -1 (the first MPEG-2 video stream) if s is empty.
func ParsePID(s string) (pid int, err error) {
	pid = -1
	if s == "" {
		return
	}
	v, err := strconv.ParseInt(s, 0, 32)
	if err != nil || v < 0 || v > 0x1FFE {
		err = errors.Join(errors.New("invalid -pid "+s), err)
		return
	}
	pid = int(v)
	return
}
