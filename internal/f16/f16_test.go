package f16_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
)

func TestNew(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		in   float32
		want f16.Float16
	}{
		{name: "zero", in: 0, want: 0x0000},
		{name: "negative zero", in: float32(math.Copysign(0, -1)), want: 0x8000},
		{name: "one", in: 1, want: 0x3C00},
		{name: "minus two", in: -2, want: 0xC000},
		{name: "one half", in: 0.5, want: 0x3800},
		{name: "one third", in: 1.0 / 3, want: 0x3555},
		{name: "largest", in: 65504, want: 0x7BFF},
		{name: "rounds up to infinity", in: 65520, want: 0x7C00},
		{name: "overflow", in: 1e6, want: 0x7C00},
		{name: "infinity", in: float32(math.Inf(-1)), want: 0xFC00},
		{name: "NaN", in: float32(math.NaN()), want: 0x7E00},
		{name: "tie rounds to even down", in: 1 + 1.0/2048, want: 0x3C00},
		{name: "tie rounds to even up", in: 1 + 3.0/2048, want: 0x3C02},
		{name: "above tie rounds up", in: 1 + 1.0/2048 + 1.0/65536, want: 0x3C01},
		{name: "smallest normal", in: 1.0 / 16384, want: 0x0400},
		{name: "largest subnormal", in: 1023.0 / (1 << 24), want: 0x03FF},
		{name: "subnormal rounds into normal", in: 1023.75 / (1 << 24), want: 0x0400},
		{name: "smallest subnormal", in: 1.0 / (1 << 24), want: 0x0001},
		{name: "negative subnormal", in: -3.0 / (1 << 24), want: 0x8003},
		{name: "half of smallest subnormal ties to zero", in: 0.5 / (1 << 24), want: 0x0000},
		{name: "above half of smallest subnormal", in: 0.75 / (1 << 24), want: 0x0001},
		{name: "underflow", in: 1e-10, want: 0x0000},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, f16.New(tc.in))
		})
	}
}

func TestRoundTrip(t *testing.T) {
	t.Parallel()

	for h := range 1 << 16 {
		f := f16.Float16(h)
		v := f.Float32()
		if v != v {
			assert.True(t, math.IsNaN(float64(f16.Round(v))), h)
			continue
		}
		assert.Equal(t, f, f16.New(v), h)
		assert.Equal(t, math.Float32bits(v), math.Float32bits(f16.Round(v)), h)
	}
}

func TestRound(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		in   float32
		want float32
	}{
		{name: "exact", in: 0.5, want: 0.5},
		{name: "one third", in: 1.0 / 3, want: 0.333251953125},
		{name: "motion in pixels", in: 13.37, want: 13.3671875},
		{name: "large", in: 1000.3, want: 1000.5},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, f16.Round(tc.in))
		})
	}
}
