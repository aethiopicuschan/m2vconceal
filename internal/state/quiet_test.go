package state_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// moving is a P picture of 2 by 1 macroblocks presented at frame n whose
// macroblocks move, one with a frame and one with a field vector.
func moving(n int64) (p state.Picture) {
	p = picture(m2vsyntax.PictureP, n)
	p.Grid = newGrid(2, 1, frameMB(m2vsyntax.Forward, mv(4, 2)), fieldMB(m2vsyntax.Forward, mv(-6, 0), 1, mv(2, 2), 0))
	return
}

// damaged is a P picture of 2 by 1 macroblocks presented at frame n whose
// second macroblock is lost.
func damaged(n int64) (p state.Picture) {
	p = picture(m2vsyntax.PictureP, n)
	p.Grid = newGrid(2, 1, still, lost)
	p.Score = 3
	return
}

func TestQuiet(t *testing.T) {
	t.Parallel()

	I, P, B := m2vsyntax.PictureI, m2vsyntax.PictureP, m2vsyntax.PictureB
	testcases := []struct {
		name string
		// before passes pictures to the tracker.
		before []state.Picture
		skip   bool
		p      state.Picture
		quiet  bool
	}{
		{name: "I picture at the start", p: picture(I, 0), quiet: true},
		{name: "P picture at the start", p: picture(P, 3)},
		{name: "leading B picture", p: picture(B, -1), quiet: true},
		{name: "B picture after one I picture", before: []state.Picture{picture(I, 0)}, p: picture(B, -1), quiet: true},
		{name: "P picture after an I picture", before: []state.Picture{picture(I, 0)}, p: picture(P, 3), quiet: true},
		{name: "I picture with a lost macroblock", p: func() (p state.Picture) {
			p = picture(I, 0)
			p.Grid = newGrid(2, 1, grid.MB{Intra: true}, lost)
			return
		}()},
		{name: "P picture after a damaged one", before: []state.Picture{picture(I, 0), damaged(3)}, p: picture(P, 6)},
		{name: "B picture between a clean and a damaged one", before: []state.Picture{picture(I, 0), damaged(3)}, p: picture(B, 1)},
		{name: "B picture between clean ones", before: []state.Picture{picture(I, 0), moving(3)}, p: picture(B, 1), quiet: true},
		{name: "B picture behind the newer reference picture", before: []state.Picture{picture(I, 0), moving(3)}, p: picture(B, 4)},
		{name: "P picture after a skipped one", before: []state.Picture{picture(I, 0)}, skip: true, p: picture(P, 6)},
		{name: "P picture of another size", before: []state.Picture{picture(I, 0)}, p: func() (p state.Picture) {
			p = picture(P, 3)
			p.Grid = uniform(1, 1, still)
			return
		}()},
		{name: "P picture after a lost one", before: []state.Picture{picture(I, 0), moving(3)}, p: func() (p state.Picture) {
			p = picture(P, 9)
			p.DTS = at(6)
			return
		}()},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			quick, slow := state.New(), state.New()
			for _, p := range tc.before {
				quick.Step(p)
				slow.Step(p)
			}
			if tc.skip {
				quick.Skip(-1, -1, state.AnchorYes)
				slow.Skip(-1, -1, state.AnchorYes)
			}
			assert.Equal(t, tc.quiet, quick.Quiet(tc.p))
			if g := tc.p.Grid; g.Intact == g.Width*g.Height {
				// Without lost macroblocks, the grid makes no difference.
				assert.Equal(t, tc.quiet, quick.QuietDeferred(tc.p, g.Width, g.Height))
			}
			if !tc.quiet {
				return
			}
			// What Step reports of a quiet picture is no damage at all.
			o := slow.Step(tc.p)
			assert.Equal(t, o.Displayed, quick.StepQuiet(tc.p))
			assert.Equal(t, [2]bool{}, o.Misref)
			for i := range o.Reach {
				assert.False(t, o.Lost[i])
				assert.False(t, o.Reach[i])
				assert.Zero(t, o.Frac[i])
				assert.Zero(t, o.Max[i])
				assert.Zero(t, o.Score[i])
				assert.Zero(t, o.PropValue[i])
			}
			// Both trackers are left the same: a damaged picture behind is
			// estimated the same.
			next := damaged(12)
			assert.Equal(t, slow.Step(next), quick.Step(next))
			assert.Equal(t, slow.Tracking(), quick.Tracking())
		})
	}
}

func TestClone(t *testing.T) {
	t.Parallel()

	original := state.New()
	original.Step(picture(m2vsyntax.PictureI, 0))
	require.True(t, original.SetFrame(frameOf(10)))
	original.Step(damaged(3))
	require.True(t, original.SetFrame(frameOf(20)))
	require.True(t, original.SetValues([]float32{0, 0.75}))
	c := original.Clone()

	// The clone goes on as the original does.
	b := picture(m2vsyntax.PictureB, 1)
	assert.Equal(t, original.Step(b), c.Step(b))
	a1, a2 := c.Frames()
	assert.Equal(t, []int{20, 10}, []int{sample(a1), sample(a2)})

	// Then each goes its own way, frames included.
	original.Step(picture(m2vsyntax.PictureI, 6))
	require.True(t, original.SetFrame(frameOf(30)))
	p := picture(m2vsyntax.PictureP, 6)
	p.DTS = at(3)
	o := c.Step(p)
	assert.Equal(t, []bool{false, true}, o.Reach)
	assert.Equal(t, []float32{0, 0.75}, o.PropValue)
	a1, a2 = c.Frames()
	assert.Equal(t, []int{20, 10}, []int{sample(a1), sample(a2)})
}

func TestRepair(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name   string
		repair state.Repair
		// reach and value are Reach and PropValue of the P picture behind
		// the repaired one; misref its Misref.
		reach  []bool
		value  []float32
		misref bool
		// lostP and lostB are PropValue of the lost macroblock of a P
		// picture behind the repaired one and of a B picture between it
		// and the I picture in front of it.
		lostP float32
		lostB float32
		// frame is the first sample of the frame of the repaired picture.
		frame int
	}{
		{name: "trim", repair: state.RepairTrim, reach: []bool{false, true}, value: []float32{0, 0.75}, lostP: 0.75, lostB: 0.375, frame: 20},
		{name: "copy", repair: state.RepairCopy, reach: []bool{false, true}, value: []float32{0, 0.75}, lostP: 0.75, lostB: 0.375, frame: 20},
		{name: "move", repair: state.RepairMove, reach: []bool{false, true}, value: []float32{0, 0}, lostP: 0.75, lostB: 0.375, frame: 20},
		{name: "freeze", repair: state.RepairFreeze, reach: []bool{true, true}, value: []float32{1, 1}, misref: true, frame: 10},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			tracker.Step(picture(m2vsyntax.PictureI, 0))
			require.True(t, tracker.SetFrame(frameOf(10)))
			tracker.Step(damaged(3))
			require.True(t, tracker.SetFrame(frameOf(20)))
			require.True(t, tracker.SetValues([]float32{0, 0.75}))
			require.True(t, tracker.Repair(tc.repair))
			assert.False(t, tracker.Repair(tc.repair), "twice")
			assert.False(t, tracker.SetValues([]float32{0, 0}), "values after the repair")
			saved := tracker.Clone()

			p := picture(m2vsyntax.PictureP, 6)
			p.DTS = at(3)
			o := tracker.Step(p)
			assert.Equal(t, tc.reach, o.Reach)
			assert.Equal(t, tc.value, o.PropValue)
			assert.Equal(t, [2]bool{tc.misref, false}, o.Misref)
			a1, _ := tracker.Frames()
			assert.Equal(t, tc.frame, sample(a1))

			// The concealment of lost macroblocks behind the repaired
			// picture, in a clone and in the tracker that it was cloned
			// from.
			for _, tracker := range []*state.Tracker{saved.Clone(), saved} {
				b := picture(m2vsyntax.PictureB, 1)
				b.Grid = newGrid(2, 1, stillBoth, lost)
				o = tracker.Step(b)
				assert.Equal(t, tc.lostB, o.PropValue[1], "B picture")
				p = damaged(6)
				p.DTS = at(3)
				o = tracker.Step(p)
				assert.Equal(t, tc.lostP, o.PropValue[1], "P picture")
			}
		})
	}
}

func TestRepair_MoveReused(t *testing.T) {
	t.Parallel()

	// A reference picture stored into the buffers of a moved one is not
	// moved: its lost macroblocks carry its own values on.
	tracker := state.New()
	tracker.Step(picture(m2vsyntax.PictureI, 0))
	tracker.Step(damaged(3))
	require.True(t, tracker.SetValues([]float32{0, 0.75}))
	require.True(t, tracker.Repair(state.RepairMove))
	p := damaged(6)
	p.DTS = at(3)
	tracker.Step(p)
	p = damaged(9)
	p.DTS = at(6)
	tracker.Step(p)
	require.True(t, tracker.SetValues([]float32{0, 0.5}))
	p = picture(m2vsyntax.PictureP, 12)
	p.DTS = at(9)
	o := tracker.Step(p)
	assert.Equal(t, []float32{0, 0.5}, o.PropValue)
}

func TestRepair_Refused(t *testing.T) {
	t.Parallel()

	tracker := state.New()
	assert.False(t, tracker.Repair(state.RepairFreeze), "new")
	tracker.Step(picture(m2vsyntax.PictureI, 0))
	assert.False(t, tracker.Repair(state.RepairMove+1), "unknown")
	tracker.Step(picture(m2vsyntax.PictureB, -1))
	assert.False(t, tracker.Repair(state.RepairFreeze), "B picture")
}

func TestRepair_FreezeOfUnknown(t *testing.T) {
	t.Parallel()

	// A picture that freezes an unknown one stays unknown.
	tracker := state.New()
	tracker.Step(picture(m2vsyntax.PictureI, 0))
	require.True(t, tracker.Repair(state.RepairFreeze))
	assert.True(t, tracker.Tracking())
	p := picture(m2vsyntax.PictureP, 3)
	p.DTS = at(0)
	o := tracker.Step(p)
	assert.True(t, o.SrcUnknown)
	assert.Equal(t, []bool{true, true}, o.Reach)
}

// syntaxOf returns the syntax of a frame picture of the 4:2:0 format, 2
// macroblocks wide.
func syntaxOf(t m2vsyntax.PictureCodingType) (s m2vsyntax.Picture) {
	s = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      2,
		FCode:        [2][2]uint8{{1, 1}, {1, 1}},
	}
	return
}

func TestNewDeferred(t *testing.T) {
	t.Parallel()

	data := []byte{1, 2, 3, 4}
	d := state.NewDeferred(grid.Input{Syntax: syntaxOf(m2vsyntax.PictureP), MBHeight: 1, Slices: []grid.Slice{
		{Row: 0, Data: data[:2], Intact: true},
		{Row: 0, Data: data[2:], Intact: false},
	}})
	data[0] = 9
	assert.Equal(t, []grid.Slice{{Row: 0, Data: []byte{1, 2}, Intact: true}, {Row: 0, Data: []byte{3, 4}}}, d.Input.Slices)
	// The copies do not run into each other.
	assert.Equal(t, 2, cap(d.Input.Slices[0].Data))
	var g grid.Grid
	require.NoError(t, d.Build(&g))
	assert.Zero(t, g.Intact, "slices that do not parse")
}

func TestStepDeferred(t *testing.T) {
	t.Parallel()

	// A deferred P picture whose slice does not parse after all: its
	// macroblocks count as lost where a later picture is concealed from
	// it, but the damage does not reach the pictures predicted from it.
	tracker := state.New()
	tracker.Step(picture(m2vsyntax.PictureI, 0))
	p := picture(m2vsyntax.PictureP, 3)
	require.True(t, tracker.QuietDeferred(p, 2, 1))
	d := state.NewDeferred(grid.Input{Syntax: syntaxOf(m2vsyntax.PictureP), MBHeight: 1, Slices: []grid.Slice{{Row: 0, Data: []byte{0}, Intact: true}}})
	assert.True(t, tracker.StepDeferred(p, d))
	assert.False(t, tracker.Tracking())
	b := picture(m2vsyntax.PictureB, 1)
	require.True(t, tracker.QuietDeferred(b, 2, 1))
	assert.True(t, tracker.StepDeferred(b, nil))

	next := damaged(6)
	next.DTS = at(3)
	o := tracker.Step(next)
	assert.Equal(t, []bool{false, true}, o.Reach)
	assert.Equal(t, []float32{1, 1}, o.SrcLost)
	assert.Equal(t, []float32{0, 0}, o.SrcDamage)
}

func TestStepDeferred_LeadingB(t *testing.T) {
	t.Parallel()

	tracker := state.New()
	b := picture(m2vsyntax.PictureB, -1)
	require.True(t, tracker.QuietDeferred(b, 2, 1))
	assert.False(t, tracker.StepDeferred(b, nil))
}
