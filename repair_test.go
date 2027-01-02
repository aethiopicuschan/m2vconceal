package m2vconceal_test

import (
	"strconv"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal"
)

// The pictures of the tests of repairs, 5 by 4 macroblocks: an intact I
// picture, a P picture that lost row 3, the two B pictures in front of it
// and the P picture after it, all with zero vectors.
var (
	repairI  = shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}
	repairP  = shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{3}}
	repairB1 = shot{t: m2vsyntax.PictureB, frame: 1, dts: -1}
	repairB2 = shot{t: m2vsyntax.PictureB, frame: 2, dts: -1}
	repairP6 = shot{t: m2vsyntax.PictureP, frame: 6, dts: 3}
)

// estimateAll passes the shots to Estimate and returns their results.
func estimateSmall(t *testing.T, e *m2vconceal.Estimator, shots ...shot) (results []m2vconceal.Result) {
	t.Helper()
	for i, s := range shots {
		r, err := e.Estimate(s.picture(5, 4))
		require.NoError(t, err, "picture %d", i)
		results = append(results, r)
	}
	return
}

func TestRepaired(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name   string
		repair m2vconceal.Repair
		// reach holds the rows the damage reaches in B1, B2 and P6.
		reach [3][]int
		// same reports that the results equal those without Repaired.
		same bool
		// sameRecurrent reports the same for the recurrent model.
		sameRecurrent bool
	}{
		{name: "trim", repair: m2vconceal.RepairTrim, reach: [3][]int{{3}, {3}, {3}}, same: true, sameRecurrent: true},
		{name: "copy", repair: m2vconceal.RepairCopy, reach: [3][]int{{3}, {3}, {3}}, same: true, sameRecurrent: true},
		{name: "move", repair: m2vconceal.RepairMove, reach: [3][]int{{3}, {3}, {3}}, same: true},
		{name: "freeze", repair: m2vconceal.RepairFreeze, reach: [3][]int{{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}}},
	}
	for _, tc := range testcases {
		for _, m := range []model{plain, recurrent} {
			t.Run(tc.name+"/"+strconv.Itoa(m.channels), func(t *testing.T) {
				t.Parallel()

				want := estimateSmall(t, m.estimator(), repairI, repairP, repairB1, repairB2, repairP6)
				e := m.estimator()
				got := estimateSmall(t, e, repairI, repairP)
				require.NoError(t, e.Repaired(tc.repair))
				got = append(got, estimateSmall(t, e, repairB1, repairB2, repairP6)...)
				assert.Equal(t, want[:2], got[:2], "the repaired picture itself")
				for i, r := range got[2:] {
					assert.Equal(t, rows(5, 4, tc.reach[i]...), dense(r.Reach), "reach of picture %d", i+2)
				}
				same := tc.same
				if m.channels == recurrent.channels {
					same = tc.sameRecurrent
				}
				if same {
					assert.Equal(t, want, got)
				} else {
					assert.NotEqual(t, want[2:], got[2:])
				}
			})
		}
	}
}

func TestRepaired_Move(t *testing.T) {
	t.Parallel()

	// Only the values carried on from the lost row change, so the
	// recurrent model estimates the row the damage reaches lower than
	// without the repair, where the network reads them, and the same
	// elsewhere.
	want := estimateSmall(t, recurrent.estimator(), repairI, repairP, repairP6)
	e := recurrent.estimator()
	got := estimateSmall(t, e, repairI, repairP)
	require.NoError(t, e.Repaired(m2vconceal.RepairMove))
	got = append(got, estimateSmall(t, e, repairP6)...)
	assert.Equal(t, want[2].Reach, got[2].Reach)
	assert.NotEqual(t, want[2].Visible, got[2].Visible)
}

func TestRepaired_MoveLost(t *testing.T) {
	t.Parallel()

	// The pictures behind a moved one conceal their own lost macroblocks
	// from it as after trimming, so a B and a P picture that lost rows 1
	// to 3, whose intact row 0 the damage does not reach, are estimated as
	// without the repair, and not as invisible.
	lostB := shot{t: m2vsyntax.PictureB, frame: 1, dts: -1, lost: []int{1, 2, 3}}
	lostP := shot{t: m2vsyntax.PictureP, frame: 6, dts: 3, lost: []int{1, 2, 3}}
	for _, m := range []model{plain, recurrent} {
		t.Run(strconv.Itoa(m.channels), func(t *testing.T) {
			t.Parallel()

			want := estimateSmall(t, m.estimator(), repairI, repairP, lostB, lostP)
			e := m.estimator()
			got := estimateSmall(t, e, repairI, repairP)
			require.NoError(t, e.Repaired(m2vconceal.RepairMove))
			got = append(got, estimateSmall(t, e, lostB, lostP)...)
			assert.Equal(t, want, got)
			for i, r := range want[2:] {
				assert.NotZero(t, r.Visible.At(0, 3), "visible damage of picture %d", i+2)
			}
		})
	}
}

func TestRepaired_Errors(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		// before passes the pictures in front of the call.
		before func(t *testing.T, e *m2vconceal.Estimator)
		repair m2vconceal.Repair
		ok     bool
	}{
		{name: "after a new Estimator", before: func(*testing.T, *m2vconceal.Estimator) {}, repair: m2vconceal.RepairMove},
		{name: "after an I picture", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI)
		}, repair: m2vconceal.RepairFreeze, ok: true},
		{name: "after a P picture", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP)
		}, repair: m2vconceal.RepairMove, ok: true},
		{name: "unknown repair", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP)
		}, repair: m2vconceal.RepairMove + 1},
		{name: "after a B picture", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP, repairB1)
		}, repair: m2vconceal.RepairMove},
		{name: "twice", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP)
			require.NoError(t, e.Repaired(m2vconceal.RepairMove))
		}, repair: m2vconceal.RepairMove},
		{name: "after Skip", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP)
			e.Skip(-1, -1, m2vconceal.AnchorYes)
		}, repair: m2vconceal.RepairFreeze},
		{name: "after Reset", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, repairP)
			e.Reset()
		}, repair: m2vconceal.RepairFreeze},
		{name: "after a picture that is not displayed", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI, shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{0, 1, 2, 3}})
		}, repair: m2vconceal.RepairFreeze},
		{name: "after EstimateIntact of a P picture", before: func(t *testing.T, e *m2vconceal.Estimator) {
			estimateSmall(t, e, repairI)
			_, err := e.EstimateIntact(repairP6.picture(5, 4))
			require.NoError(t, err)
		}, repair: m2vconceal.RepairCopy, ok: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e := plain.estimator()
			tc.before(t, e)
			err := e.Repaired(tc.repair)
			if tc.ok {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, m2vconceal.ErrRepair)
		})
	}
}

func TestRepair_String(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		repair m2vconceal.Repair
		want   string
	}{
		{repair: m2vconceal.RepairTrim, want: "trim"},
		{repair: m2vconceal.RepairFreeze, want: "freeze"},
		{repair: m2vconceal.RepairCopy, want: "copy"},
		{repair: m2vconceal.RepairMove, want: "move"},
		{repair: 9, want: "Repair(9)"},
	}
	for _, tc := range testcases {
		t.Run(tc.want, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, tc.repair.String())
		})
	}
}

func TestCheckpoint(t *testing.T) {
	t.Parallel()

	for _, m := range []model{plain, recurrent} {
		t.Run(strconv.Itoa(m.channels), func(t *testing.T) {
			t.Parallel()

			// A caller that looks ahead: it estimates the pictures behind
			// the damaged P picture, then decides to repair it and
			// estimates them again.
			e := m.estimator()
			estimateSmall(t, e, repairI, repairP)
			c := e.Save()
			ahead := estimateSmall(t, e, repairB1, repairB2, repairP6)
			require.NoError(t, e.Restore(c))
			again := estimateSmall(t, e, repairB1, repairB2, repairP6)
			assert.Equal(t, ahead, again, "restored without a repair")
			require.NoError(t, e.Restore(c))
			require.NoError(t, e.Repaired(m2vconceal.RepairFreeze))
			repaired := estimateSmall(t, e, repairB1, repairB2, repairP6)

			// An Estimator that was told at once gives the same.
			f := m.estimator()
			estimateSmall(t, f, repairI, repairP)
			require.NoError(t, f.Repaired(m2vconceal.RepairFreeze))
			assert.Equal(t, estimateSmall(t, f, repairB1, repairB2, repairP6), repaired)
			for i, r := range repaired {
				assert.Equal(t, 2+i, r.Index)
			}

			// The checkpoint is not changed by what follows it.
			require.NoError(t, e.Restore(c))
			assert.Equal(t, ahead, estimateSmall(t, e, repairB1, repairB2, repairP6))
		})
	}
}

func TestCheckpoint_Errors(t *testing.T) {
	t.Parallel()

	e := plain.estimator()
	other := plain.estimator().Save()
	estimateSmall(t, e, repairI, repairP)
	before := e.Save()
	testcases := []struct {
		name string
		c    *m2vconceal.Checkpoint
	}{
		{name: "nil"},
		{name: "another estimator", c: other},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			assert.ErrorIs(t, e.Restore(tc.c), m2vconceal.ErrCheckpoint)
		})
	}
	// The Estimator is unchanged: the P picture can still be repaired.
	assert.NoError(t, e.Repaired(m2vconceal.RepairMove))
	require.NoError(t, e.Restore(before))
}

func TestTracking(t *testing.T) {
	t.Parallel()

	type call struct {
		// shot is estimated unless skip or reset is set.
		shot  shot
		skip  bool
		reset bool
		// repair, if set, is applied after the shot.
		repair m2vconceal.Repair
		// tracking is the result of Tracking after the call.
		tracking bool
	}
	testcases := []struct {
		name  string
		calls []call
	}{
		{name: "intact stream", calls: []call{
			{shot: repairI},
			{shot: repairB1},
			{shot: shot{t: m2vsyntax.PictureP, frame: 3, dts: 0}},
			{shot: repairB1},
		}},
		{name: "damage until two clean reference pictures", calls: []call{
			{shot: repairI},
			{shot: repairP, tracking: true},
			{shot: repairB1, tracking: true},
			{shot: shot{t: m2vsyntax.PictureI, frame: 6, dts: 3}, tracking: true},
			{shot: shot{t: m2vsyntax.PictureB, frame: 4, dts: -1}, tracking: true},
			{shot: shot{t: m2vsyntax.PictureP, frame: 9, dts: 6}},
		}},
		{name: "damage carried on by the P picture behind", calls: []call{
			{shot: repairI},
			{shot: repairP, tracking: true},
			{shot: repairP6, tracking: true},
			{shot: shot{t: m2vsyntax.PictureP, frame: 9, dts: 6}, tracking: true},
		}},
		{name: "Skip", calls: []call{
			{shot: repairI},
			{skip: true, tracking: true},
		}},
		{name: "Reset", calls: []call{
			{shot: repairI},
			{reset: true, tracking: true},
		}},
		{name: "freeze of an intact picture", calls: []call{
			{shot: repairI},
			{shot: shot{t: m2vsyntax.PictureP, frame: 3, dts: 0}, repair: m2vconceal.RepairFreeze, tracking: true},
		}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e := plain.estimator()
			assert.True(t, e.Tracking(), "new")
			for i, c := range tc.calls {
				switch {
				case c.skip:
					e.Skip(-1, -1, m2vconceal.AnchorYes)
				case c.reset:
					e.Reset()
				default:
					estimateSmall(t, e, c.shot)
				}
				if c.repair != m2vconceal.RepairTrim {
					require.NoError(t, e.Repaired(c.repair))
				}
				assert.Equal(t, c.tracking, e.Tracking(), "call %d", i)
			}
		})
	}
}
