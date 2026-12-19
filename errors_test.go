package m2vconceal_test

import (
	"errors"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

func TestErrors(t *testing.T) {
	t.Parallel()

	_, unsupported := grid.Build(grid.Input{Syntax: m2vsyntax.Picture{CodingType: m2vsyntax.PictureI, Structure: m2vsyntax.TopField}, MBHeight: 1})
	testcases := []struct {
		name        string
		err         error
		unsupported bool
		invalid     bool
	}{
		{name: "unsupported picture from grid", err: unsupported, unsupported: true},
		{name: "ErrUnsupported", err: m2vconceal.ErrUnsupported, unsupported: true},
		{name: "ErrInvalidPicture", err: m2vconceal.ErrInvalidPicture, invalid: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.unsupported, errors.Is(tc.err, m2vconceal.ErrUnsupported))
			assert.Equal(t, tc.invalid, errors.Is(tc.err, m2vconceal.ErrInvalidPicture))
		})
	}
}
