package grid

import (
	"github.com/aethiopicuschan/m2vsyntax"
)

// FrameVectors returns the motion of a macroblock in half samples of the
// frame, forward x and y, then backward x and y (zero for an unused
// direction, an intra or a lost macroblock), and for field prediction the L1
// distance between the vectors of its two fields.
//
// A frame vector is taken as it is. A field vector (X, Yf) of the field h
// (0 top, 1 bottom) that selects the reference field FS moves the samples
// by X half samples and by 2*Yf + 2*(FS-h) half lines of the frame: Yf
// counts half lines of the field, which are whole lines of the frame, and
// the change of field parity moves the prediction by FS-h lines. The motion
// of the macroblock is the mean of its two fields, rounded towards zero;
// diff is |Xtop-Xbottom| + |Ytop-Ybottom| in the same units, the greater
// of the two directions of a bidirectional macroblock. Dual prime
// prediction is taken as a field prediction from the fields of the same
// parity with its one coded vector, as internal/state approximates it.
func FrameVectors(mb *MB) (mv [4]int16, diff int16) {
	if mb.Lost || mb.Intra {
		return
	}
	for s, used := range [2]bool{mb.Forward, mb.Backward} {
		if !used {
			continue
		}
		switch mb.Prediction {
		case m2vsyntax.FieldPrediction, m2vsyntax.DualPrime:
			var x, y [2]int
			for h := range 2 {
				v, fs := mb.Vectors[h][s], int(mb.FieldSelect[h][s])
				if mb.Prediction == m2vsyntax.DualPrime {
					v, fs = mb.Vectors[0][s], h
				}
				x[h], y[h] = int(v.X), 2*int(v.Y)+2*(fs-h)
			}
			mv[2*s], mv[2*s+1] = int16((x[0]+x[1])/2), int16((y[0]+y[1])/2)
			d := abs(x[0]-x[1]) + abs(y[0]-y[1])
			diff = max(diff, int16(min(d, 1<<15-1)))
		default:
			v := mb.Vectors[0][s]
			mv[2*s], mv[2*s+1] = v.X, v.Y
		}
	}
	return
}

// abs returns the magnitude of v.
func abs(v int) (m int) {
	m = max(v, -v)
	return
}
