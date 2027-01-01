package m2vconceal

import (
	"errors"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
)

// The errors of the package. Errors it returns wrap one of them together
// with details, using errors.Join, so that errors.Is matches them.
var (
	// ErrUnsupported reports a picture that is valid but outside the scope of
	// the package: a field picture, a chroma format other than 4:2:0, a
	// picture coding type other than I, P or B, or a size out of range
	// (more than 1024 macroblocks in a row or 175 macroblock rows).
	// Estimate leaves the Estimator unchanged; the caller passes the picture
	// to Skip instead.
	ErrUnsupported = grid.ErrUnsupported
	// ErrInvalidPicture reports a picture whose description contradicts
	// itself: a nil picture, a macroblock height below 1, a vertical size
	// that does not fit it, a temporal_reference, frame period or time stamp
	// out of range, or a slice row that no slice_start_code can code.
	// Estimate leaves the Estimator unchanged.
	ErrInvalidPicture = errors.New("m2vconceal: invalid picture")
	// ErrNoModel reports that New was given no weights of model A with
	// WithWeights and that the module embeds none. Model B is optional and
	// never causes it.
	ErrNoModel = weights.ErrNoModel
	// ErrInvalidWeights reports weights that cannot be used: a file that is
	// not a valid weights file of the format "M2VCNN" version 1 (see
	// training/README.md), a read error, weights of the other model (model
	// B given with WithWeights, or model A with WithFrameWeights), a model
	// trained for another label threshold than 8 (see Result.Visible), or a
	// model made for other features than those of the package (another
	// feature schema, or other numbers of input channels and scalars).
	ErrInvalidWeights = nn.ErrInvalidWeights
	// ErrRepair reports a call of Repaired that the Estimator cannot apply:
	// an unknown Repair, or a call that does not follow a call of Estimate,
	// EstimateFrame or EstimateIntact that made its picture a reference
	// picture, with no other call that steps the Estimator, and no other
	// call of Repaired, in between. The Estimator is unchanged.
	ErrRepair = errors.New("m2vconceal: no reference picture to repair")
	// ErrCheckpoint reports a Checkpoint that Restore cannot use: nil, or
	// saved by another Estimator. The Estimator is unchanged.
	ErrCheckpoint = errors.New("m2vconceal: unusable checkpoint")
)
