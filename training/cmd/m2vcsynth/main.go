// Command m2vcsynth writes a small synthetic transport stream with damage
// (m2vtest.Synthesize), and labels for it, for the parity test of the
// features (python -m m2vconceal_train.features parity --synthetic).
//
// Usage:
//
//	m2vcsynth -o synth.ts [-labels labels.npz] [-frames frames.bin] [-seed 1] [-gops 4] [-anchors 4] [-width 8] [-height 6]
//
// The labels archive has, like the labels of the pipeline, pts [N] and
// random d_mean maps [N, rows, width] (float16, 0 to 16) for every picture
// in the stream. -frames writes a decoded frame for every picture in
// display order, in the protocol M2VCFRM1 of training/internal/frames, as
// the input of m2vcdata -frames (m2vtest.Frames). Everything follows from
// the seed.
package main

import (
	"bytes"
	"compress/flate"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"

	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

func main() {
	if err := run(os.Args[1:], os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "m2vcsynth:", err)
		os.Exit(1)
	}
}

// run parses the arguments and writes the files.
func run(args []string, log io.Writer) (err error) {
	flags := flag.NewFlagSet("m2vcsynth", flag.ContinueOnError)
	flags.SetOutput(log)
	output := flags.String("o", "", "output transport stream (required)")
	labels := flags.String("labels", "", "output labels archive (optional)")
	framesPath := flags.String("frames", "", "output stream of decoded frames (optional)")
	var s m2vtest.Synthetic
	flags.Uint64Var(&s.Seed, "seed", 1, "seed of the random choices")
	flags.IntVar(&s.GOPs, "gops", 4, "number of groups of pictures")
	flags.IntVar(&s.Anchors, "anchors", 4, "number of I and P pictures in a group of pictures")
	flags.IntVar(&s.Width, "width", 8, "width in macroblocks, 2 to 64")
	flags.IntVar(&s.Height, "height", 6, "height in macroblocks, 1 to 64; an odd height codes one more row")
	if err = flags.Parse(args); err != nil {
		return
	}
	switch {
	case *output == "" || flags.NArg() > 0:
		flags.Usage()
		err = errors.New("-o is required, and nothing else")
	case s.GOPs < 1 || s.Anchors < 1 || s.Width < 2 || s.Width > 64 || s.Height < 1 || s.Height > 64:
		err = errors.New("-gops and -anchors must be positive, -width 2 to 64 and -height 1 to 64")
	}
	if err != nil {
		return
	}
	stream, pts := m2vtest.Synthesize(s)
	if err = os.WriteFile(*output, stream, 0o644); err != nil {
		return
	}
	if *labels != "" {
		var data []byte
		if data, err = labelArchive(s, pts); err != nil {
			return
		}
		if err = os.WriteFile(*labels, data, 0o644); err != nil {
			return
		}
	}
	if *framesPath != "" {
		if err = os.WriteFile(*framesPath, m2vtest.Frames(s, pts), 0o644); err != nil {
			return
		}
	}
	fmt.Fprintf(log, "m2vcsynth: %d pictures, %d bytes\n", len(pts), len(stream))
	return
}

// labelArchive returns the labels archive: random d_mean maps for the
// pictures presented at pts.
func labelArchive(s m2vtest.Synthetic, pts []int64) (data []byte, err error) {
	r := rand.New(rand.NewPCG(s.Seed, 0x6c616265))
	values := make([]npz.Float16, len(pts)*s.Width*s.Rows())
	for i := range values {
		values[i] = npz.NewFloat16(float32(r.Float64() * 16))
	}
	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	if err = npz.AddValues(w, "pts", []int{len(pts)}, pts); err != nil {
		return
	}
	if err = npz.AddValues(w, "d_mean", []int{len(pts), s.Rows(), s.Width}, values); err != nil {
		return
	}
	if err = w.Close(); err != nil {
		return
	}
	data = buffer.Bytes()
	return
}
