package m2vconceal

import "github.com/aethiopicuschan/m2vsyntax"

// Result is what the Estimator tells about a picture. Its maps are fresh for
// every picture and belong to the caller. For a picture without lost
// macroblocks and without macroblocks the damage reaches, they have no
// values (Map.Values is nil): every value is 0.
type Result struct {
	// Index is the position of the picture in decode order among the
	// pictures given to Estimate and Skip since New or the last Reset, from
	// 0. Calls of Estimate that return an error do not count.
	Index int
	// CodingType is picture_coding_type.
	CodingType m2vsyntax.PictureCodingType
	// TemporalReference and PTS are those of the Picture.
	TemporalReference int
	PTS               int64
	// Displayed reports that the decoder outputs a frame for the picture.
	// It does not if no macroblock of the picture is intact, or if the
	// picture is a B picture in front of which no reference picture was
	// decoded since New (the leading B pictures of an open group of
	// pictures at the start). Visible and Reach are all 0 for a picture
	// that is not displayed.
	Displayed bool
	// Visible is the estimated probability that the macroblock looks
	// visibly broken after concealment: that the mean absolute difference
	// of its luminance from the undamaged stream exceeds 8, the label
	// threshold that New requires of a model. It is 0 outside Reach.
	// Visible.Mask with Threshold gives the macroblocks the model calls
	// broken.
	Visible Map
	// Model is the model that produced Visible: ModelA for every result of
	// Estimate, and for a result of EstimateFrame for which model B cannot
	// run; ModelB otherwise. A picture without damage, for which no network
	// runs, still names the model that would have run.
	Model Model
	// Threshold is the operating point of Model on Visible, chosen in its
	// training. The models differ in it, so take it from here rather than
	// from Estimator.Threshold, which is that of model A.
	Threshold float32
	// Lost is 1 where no intact slice that parses covers the macroblock.
	Lost Map
	// Reach is 1 where the pixels of the macroblock can differ from those
	// of the undamaged stream: lost macroblocks and those predicted from an
	// area of a reference picture that the damage reaches, or from a
	// reference picture that is wrong or unknown (baseline 1).
	Reach Map
}
