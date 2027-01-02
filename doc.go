// Package m2vconceal estimates, for every macroblock of an MPEG-2 video
// picture, how visibly broken it will look once a decoder has concealed the
// transport stream losses that damaged it and the losses of the pictures it
// is predicted from.
//
// It is meant for repair tools such as tsfixer, which trim damaged slices
// from broadcast recordings and leave the concealment to the decoder (FFmpeg).
// Such a tool knows which slices it kept, but not how bad the result looks:
// a lost row in a static scene is invisible, the same row in a pan is not,
// and the damage spreads through motion compensation into every picture
// that refers to a broken one, up to the next intact I picture.
//
// The package works on the bitstream alone. It parses the intact slices of
// a picture with github.com/aethiopicuschan/m2vsyntax, tracks the damage of
// the two reference pictures a decoder holds, and follows it along the
// motion vectors of every macroblock that is predicted from them. A small
// convolutional network (model A) turns what it finds into a map of
// probabilities, one per macroblock. The network runs in pure Go.
//
// A caller that also decodes the stream can give the Estimator the decoded
// frames (EstimateFrame). A second network (model B) then also looks at the
// frame of the picture and those of its two reference pictures: the steps
// at the macroblock edges that concealment leaves, the texture, and how
// much the picture and its references differ. See "Decoded frames" below.
//
// # Usage
//
// Create an Estimator per video stream with New and give it every picture of
// the stream in decode order:
//
//	e, err := m2vconceal.New()
//	...
//	for each picture in decode order {
//		r, err := e.Estimate(&m2vconceal.Picture{...})
//		switch {
//		case err == nil:
//			broken := r.Visible.Mask(e.Threshold())
//			...
//		case errors.Is(err, m2vconceal.ErrUnsupported),
//			errors.Is(err, m2vconceal.ErrInvalidPicture):
//			e.Skip(pts, dts, anchor)
//		}
//	}
//
// Result.Visible is the estimated probability that a macroblock looks
// visibly broken: that the mean absolute luminance difference from the
// undamaged stream, after FFmpeg's concealment, exceeds 8. Result.Lost and
// Result.Reach tell which macroblocks were lost and which the damage can
// reach at all; Visible is 0 outside Reach. Pictures without damage skip the
// network, and their maps have no values (Map.Values is nil; Map.At and
// Map.Mask treat them as 0).
//
// New uses the weights embedded in the module, or those given with
// WithWeights. It returns ErrNoModel only if the module is built without the
// weights file of model A and none are given. WithParallelism runs the
// network in row bands on several goroutines.
//
// Each Result tells which model produced it (Result.Model) and the
// operating point of that model (Result.Threshold); Estimator.Threshold is
// that of model A, which produces every result of Estimate.
//
// An Estimator is not safe for concurrent use; use one per stream.
//
// # What the caller passes
//
// The caller describes each coded picture with a Picture and passes, in
// decode order, every picture that the decoder decodes:
//
//   - A picture whose headers are known and whose slices the caller can
//     list goes to Estimate. Its slices are all the slices the stream holds
//     for it, each with the caller's verdict in Slice.Intact. A macroblock
//     is lost if no intact slice that parses covers it, so slices the caller
//     cut out (as tsfixer's trim mode does) may simply be left out, and the
//     slices of a stream that was already trimmed are all intact.
//   - A picture that the caller knows to be intact (all its slices arrived,
//     none was cut out) may go to EstimateIntact instead. It gives the same
//     results, but while the damage reaches nothing (Tracking reports
//     false), it does not parse the picture, which makes a stretch of the
//     stream without losses cost next to nothing.
//   - If Estimate returns an error wrapping ErrUnsupported (a field picture,
//     4:2:2 and so on) or ErrInvalidPicture, the Estimator is unchanged, and
//     the caller passes the picture to Skip with its time stamps and an
//     Anchor from its picture_coding_type: AnchorYes for I and P, AnchorNo
//     for B. The two fields of a field picture are passed to Skip once.
//   - A picture whose picture header is there but cannot be parsed goes to
//     Skip as well, with AnchorUnknown if its picture_coding_type is not
//     known; the picture is then taken as a reference picture of unknown
//     content.
//   - A picture that never reaches the decoder is not passed at all: one in
//     front of the first sequence header, one lost entirely, or one whose
//     picture header was lost, of which a repair by trimming leaves nothing
//     to decode. The Estimator notices a lost reference picture from the
//     time stamps of the pictures that follow it (the DTS of the next
//     reference picture is not the PTS of the one before it, or a B picture
//     is presented after the newer reference picture), so give PTS and DTS
//     whenever they are known. This is also what the model was trained on.
//   - Call Reset once at a discontinuity, before the first picture after
//     it: after a splice or a jump of the time stamps, or after a part of
//     the stream whose pictures the caller does not pass because it cannot
//     assess them. Reset starts Result.Index from 0 again. A new stream
//     takes a new Estimator (New) instead: after Reset, the leading B
//     pictures of an open group of pictures are displayed, as a decoder
//     that keeps decoding displays them, while for a new Estimator they are
//     not, as at the start of a stream.
//
// Time stamps are in 90 kHz units, -1 if unknown. The PTS and DTS of a PES
// packet belong to the first picture that starts in it. A later picture of
// the same packet (when packets were merged by a lost first packet) gets -1,
// or a PTS derived from the first one by the difference of their
// temporal_reference times FramePeriod, and a DTS of -1. Picture.FramePeriod
// comes from the sequence header (3003 at 29.97 frames per second);
// Picture.MBHeight is that of a frame picture of the sequence (68 for 1080
// lines).
//
// # Use in tsfixer
//
// tsfixer assesses the video stream PES packet by PES packet, in decode
// order, and knows for each packet its pictures, their headers and their
// slices with whether each arrived intact. Those internals are not an API of
// tsfixer; the correspondence below describes what the caller takes from
// them, not names to rely on:
//
//   - Picture.Syntax: the picture_coding_type, f_code, picture_structure and
//     flags of the picture header and its picture_coding_extension, with the
//     chroma format and mb_width of the sequence, as tsfixer already
//     prepares them for m2vsyntax.
//   - Picture.MBHeight, Height and FramePeriod: from the sequence header and
//     extension in effect.
//   - Picture.TemporalReference and TopFieldFirst: from the picture header
//     and its picture_coding_extension.
//   - Picture.PTS and DTS: from the PES header for the first picture of the
//     packet, as described above for the others.
//   - Picture.Slices: every slice of the picture, with Row the
//     slice_vertical_position minus 1, Data the bytes behind the
//     slice_start_code up to the next start code, and Intact the verdict of
//     the assessment. With the trim repair, the slices it keeps are exactly
//     the intact ones.
//   - Skip: pictures of a structure or format the package does not
//     support, and pictures whose picture header cannot be parsed. Pictures
//     lost entirely, or whose picture header was lost, are not passed; the
//     time stamps of the pictures after them tell the Estimator.
//   - Reset: once, before the first picture after a run of packets the
//     assessment leaves untouched or cannot assess (whose pictures are not
//     passed), or after a splice. A new stream, such as the next file,
//     takes a new Estimator rather than Reset.
//   - EstimateIntact: the pictures of packets that arrived whole, in place
//     of Estimate. Tracking tells whether the damage of earlier pictures can
//     still reach the next one.
//   - Repaired, Save and Restore: where the caller repairs a reference
//     picture by other means than trimming (see below).
//
// Results are meaningful for streams repaired by cutting damaged slices
// (tsfixer's trim mode) and decoded by FFmpeg, whose concealment the model
// was trained on. Other decoders conceal differently.
//
// # Other repairs and looking ahead
//
// The Estimator assumes that every damaged picture was trimmed and its lost
// macroblocks concealed by the decoder. A caller that repairs a reference
// picture in another way (freezing it, or filling its lost macroblocks with
// copies) tells it with Repaired right after the picture, so that the
// pictures predicted from it are estimated as predicted from the repaired
// picture. The result of the repaired picture itself stays the estimate for
// trimming, which the model knows; the model never saw a repaired picture.
// The pictures behind it are still trimmed, and FFmpeg conceals their own
// lost macroblocks with unmoved copies of the reference pictures, or an
// unmoved average of both for a B picture, which shows moving content twice
// however well the reference pictures were repaired. A repair with moved
// copies (RepairMove) therefore changes the estimates of the macroblocks
// predicted from the repaired ones, and not those of lost macroblocks
// behind it, which stay as after trimming.
//
// A caller that decides how to repair a picture only after estimating the
// pictures behind it, as tsfixer does, saves a Checkpoint right after the
// picture, estimates the pictures behind it, and once it has decided,
// restores the checkpoint, calls Repaired and passes the pictures behind it
// again:
//
//	r, err := e.Estimate(p)          // a damaged reference picture
//	c := e.Save()
//	for _, q := range behind {       // look ahead, as if p were trimmed
//		e.Estimate(q)
//	}
//	if repair != m2vconceal.RepairTrim {
//		e.Restore(c)
//		e.Repaired(repair)
//		for _, q := range behind {   // the same pictures, the same calls
//			e.Estimate(q)
//		}
//	}
//
// Pictures that the caller replaces anyway (tsfixer replaces every picture
// behind a frozen reference picture up to the next intact I picture) need
// not be passed again for their estimates, but they are passed, in order,
// so that the Estimator follows the stream.
//
// # Limits
//
// Model A sees only the bitstream. Where FFmpeg's concealment depends on the
// pixels, it cannot tell what FFmpeg does. This matters most for an I picture
// that lost much of its area: FFmpeg conceals it from the reference picture
// before it if the intact part of the I picture looks like that picture, and
// from the pixels around the lost macroblocks otherwise, after a change of
// the scene or in strong motion, which leaves grey areas and streaks. Model
// A estimates such a picture as concealed from the reference picture, so an
// estimate of no visible damage for an I picture that lost more than half of
// its macroblocks is not reliable. On the recordings held out in training
// (with injected losses), of the I pictures that model A estimated to show
// no visibly broken macroblock, 6 of 120 that had lost more than half of
// their macroblocks were broken in more than 5 % of them, against 22 of
// 1817 that had lost at most half. The training data hold many such
// pictures; what model A lacks is the pixels. Model B, which sees the
// decoded frame, was wrong for 1 of 110 and 4 of 1419 of them.
//
// # Decoded frames (model B)
//
// EstimateFrame is Estimate with the decoded frame of the picture: the
// decoder's output for exactly that picture, 8-bit 4:2:0 with both fields
// interleaved, as FFmpeg outputs it (Frame). SkipFrame is Skip with the
// frame of a skipped picture. Model B, the network that uses the frames,
// comes from WithFrameWeights or from the weights embedded in the module;
// it is optional, and TakesFrames reports whether the Estimator has it.
//
// Pictures still go to the Estimator in decode order, but a decoder outputs
// frames in display order: an I or P picture comes out only after the next I
// or P picture is decoded, and a B picture right after it is decoded. The
// caller therefore pairs the frames with the coded pictures by their PTS and
// holds each picture back until its frame is out, or until the decoder's
// output has passed it without one: about one period of reference pictures
// (three pictures, 0.1 s at 29.97 frames per second). Around a lost
// reference picture, FFmpeg may output a frame only after frames presented
// later: mostly up to six of them, rarely more than ten, so a caller that
// waits for eight later frames, as the training tools do, misses very few. A
// picture whose frame never comes, or whose PTS is shared with another
// picture, gets f = nil. The Estimator copies the frame of every reference
// picture into buffers of its own (three frames, about 7 MB at 1440x1080)
// and never retains the caller's frames.
//
// Model B produces the result where it can: for a displayed picture whose
// frame fits its size (Frame) and whose two reference pictures in front of
// it in decode order got frames through EstimateFrame or SkipFrame. For a B
// picture these are its two references; for a P picture its reference and
// the one before; for an I picture the two previous ones. Elsewhere model A
// produces it, without an error: when f is nil or does not fit, after a
// reference picture passed to Estimate or Skip, after Reset, for a picture
// that is not displayed, and always without model B. Estimate and
// EstimateFrame can be mixed; the frames of reference pictures passed to
// Estimate are simply missing. New loads the embedded model B whenever the
// module has one, also for a caller that only uses Estimate, and the
// Estimator is recurrent (Recurrent) if model A or model B is: the
// propagated values then come from whichever model produced the result of a
// reference picture. A model that is not recurrent does not read them, so
// the results of Estimate do not depend on model B.
//
// Model B learned what FFmpeg's concealment (libavcodec's MPEG-2 decoder
// with its default error concealment, guess_mvs+deblock, on one thread)
// leaves in the frames. Frames from other decoders, or decoded with other
// options, are out of the distribution it was trained on, and its results
// on them are not meaningful; use Estimate then.
package m2vconceal
