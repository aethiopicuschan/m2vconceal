package nn

// The kernels work on channel-first planes: channel c of a buffer with n
// macroblocks per plane occupies buf[c*n : c*n+n], row-major. Each kernel
// handles a range of rows or of macroblocks, so that row bands can run in
// parallel.

// relu returns max(a, 0).
func relu(a float32) (r float32) {
	if a > 0 {
		r = a
	}
	return
}

// conv1x1 computes a 1x1 convolution with ReLU for the macroblocks [j0, j1)
// of planes of n macroblocks: dst[o] = res[o] + ReLU(bias[o] + sum over i of
// wT[i*cout+o] * src[i]), where wT is the weight matrix transposed to
// [cin,cout], and res is the residual (nil for none). Blocks of four output
// channels by four macroblocks stay in registers.
func conv1x1(dst []float32, src []float32, res []float32, wT []float32, bias []float32, n int, cin int, cout int, j0 int, j1 int) {
	o := 0
	for ; o+4 <= cout; o += 4 {
		b0, b1, b2, b3 := bias[o], bias[o+1], bias[o+2], bias[o+3]
		d0, d1, d2, d3 := dst[o*n:o*n+n], dst[(o+1)*n:(o+1)*n+n], dst[(o+2)*n:(o+2)*n+n], dst[(o+3)*n:(o+3)*n+n]
		j := j0
		for ; j+4 <= j1; j += 4 {
			a00, a01, a02, a03 := b0, b0, b0, b0
			a10, a11, a12, a13 := b1, b1, b1, b1
			a20, a21, a22, a23 := b2, b2, b2, b2
			a30, a31, a32, a33 := b3, b3, b3, b3
			for i := range cin {
				s := src[i*n+j : i*n+j+4 : i*n+j+4]
				w := wT[i*cout+o : i*cout+o+4 : i*cout+o+4]
				s0, s1, s2, s3 := s[0], s[1], s[2], s[3]
				w0, w1, w2, w3 := w[0], w[1], w[2], w[3]
				a00 += w0 * s0
				a01 += w0 * s1
				a02 += w0 * s2
				a03 += w0 * s3
				a10 += w1 * s0
				a11 += w1 * s1
				a12 += w1 * s2
				a13 += w1 * s3
				a20 += w2 * s0
				a21 += w2 * s1
				a22 += w2 * s2
				a23 += w2 * s3
				a30 += w3 * s0
				a31 += w3 * s1
				a32 += w3 * s2
				a33 += w3 * s3
			}
			e0, e1, e2, e3 := d0[j:j+4:j+4], d1[j:j+4:j+4], d2[j:j+4:j+4], d3[j:j+4:j+4]
			if res == nil {
				e0[0], e0[1], e0[2], e0[3] = relu(a00), relu(a01), relu(a02), relu(a03)
				e1[0], e1[1], e1[2], e1[3] = relu(a10), relu(a11), relu(a12), relu(a13)
				e2[0], e2[1], e2[2], e2[3] = relu(a20), relu(a21), relu(a22), relu(a23)
				e3[0], e3[1], e3[2], e3[3] = relu(a30), relu(a31), relu(a32), relu(a33)
				continue
			}
			r0 := res[o*n+j : o*n+j+4 : o*n+j+4]
			r1 := res[(o+1)*n+j : (o+1)*n+j+4 : (o+1)*n+j+4]
			r2 := res[(o+2)*n+j : (o+2)*n+j+4 : (o+2)*n+j+4]
			r3 := res[(o+3)*n+j : (o+3)*n+j+4 : (o+3)*n+j+4]
			e0[0], e0[1], e0[2], e0[3] = r0[0]+relu(a00), r0[1]+relu(a01), r0[2]+relu(a02), r0[3]+relu(a03)
			e1[0], e1[1], e1[2], e1[3] = r1[0]+relu(a10), r1[1]+relu(a11), r1[2]+relu(a12), r1[3]+relu(a13)
			e2[0], e2[1], e2[2], e2[3] = r2[0]+relu(a20), r2[1]+relu(a21), r2[2]+relu(a22), r2[3]+relu(a23)
			e3[0], e3[1], e3[2], e3[3] = r3[0]+relu(a30), r3[1]+relu(a31), r3[2]+relu(a32), r3[3]+relu(a33)
		}
		for ; j < j1; j++ {
			a0, a1, a2, a3 := b0, b1, b2, b3
			for i := range cin {
				s := src[i*n+j]
				w := wT[i*cout+o : i*cout+o+4 : i*cout+o+4]
				a0 += w[0] * s
				a1 += w[1] * s
				a2 += w[2] * s
				a3 += w[3] * s
			}
			a0, a1, a2, a3 = relu(a0), relu(a1), relu(a2), relu(a3)
			if res != nil {
				a0 += res[o*n+j]
				a1 += res[(o+1)*n+j]
				a2 += res[(o+2)*n+j]
				a3 += res[(o+3)*n+j]
			}
			d0[j], d1[j], d2[j], d3[j] = a0, a1, a2, a3
		}
	}
	// The remaining output channels, one at a time with four macroblocks.
	for ; o < cout; o++ {
		b := bias[o]
		d := dst[o*n : o*n+n]
		j := j0
		for ; j+4 <= j1; j += 4 {
			a0, a1, a2, a3 := b, b, b, b
			for i := range cin {
				s := src[i*n+j : i*n+j+4 : i*n+j+4]
				w := wT[i*cout+o]
				a0 += w * s[0]
				a1 += w * s[1]
				a2 += w * s[2]
				a3 += w * s[3]
			}
			e := d[j : j+4 : j+4]
			e[0], e[1], e[2], e[3] = relu(a0), relu(a1), relu(a2), relu(a3)
			if res != nil {
				r := res[o*n+j : o*n+j+4 : o*n+j+4]
				e[0] += r[0]
				e[1] += r[1]
				e[2] += r[2]
				e[3] += r[3]
			}
		}
		for ; j < j1; j++ {
			a := b
			for i := range cin {
				a += wT[i*cout+o] * src[i*n+j]
			}
			a = relu(a)
			if res != nil {
				a += res[o*n+j]
			}
			d[j] = a
		}
	}
}

// depthwise computes a 3x3 convolution with dilation d and zero padding of
// one plane of height x width for the rows [y0, y1): dst = bias + the nine
// taps w (row-major) of src. zero is a row of at least width zeros that
// stands in for rows outside the plane.
func depthwise(dst []float32, src []float32, w []float32, bias float32, zero []float32, height int, width int, d int, y0 int, y1 int) {
	w = w[:9:9]
	w0, w1, w2, w3, w4, w5, w6, w7, w8 := w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]
	zero = zero[:width:width]
	// Columns [lo, hi) read all three columns inside the plane.
	lo, hi := min(d, width), max(width-d, min(d, width))
	for y := y0; y < y1; y++ {
		up, down := zero, zero
		if y >= d {
			up = src[(y-d)*width : (y-d)*width+width]
		}
		if y+d < height {
			down = src[(y+d)*width : (y+d)*width+width]
		}
		mid := src[y*width : y*width+width]
		out := dst[y*width : y*width+width]
		if m := hi - lo; m > 0 {
			o := out[lo:hi]
			ul, uc, ur := up[:m], up[d:d+m], up[2*d:2*d+m]
			ml, mc, mr := mid[:m], mid[d:d+m], mid[2*d:2*d+m]
			dl, dc, dr := down[:m], down[d:d+m], down[2*d:2*d+m]
			for x := range o {
				o[x] = bias + w0*ul[x] + w1*uc[x] + w2*ur[x] +
					w3*ml[x] + w4*mc[x] + w5*mr[x] +
					w6*dl[x] + w7*dc[x] + w8*dr[x]
			}
		}
		// The border columns, whose left or right taps fall outside.
		for x := range lo {
			out[x] = column(up, mid, down, w, bias, x, d)
		}
		for x := hi; x < width; x++ {
			out[x] = column(up, mid, down, w, bias, x, d)
		}
	}
}

// column returns the depthwise convolution at column x of a row with the
// rows up, mid and down (each one row of the plane, or zeros), skipping the
// taps outside the row.
func column(up []float32, mid []float32, down []float32, w []float32, bias float32, x int, d int) (a float32) {
	a = bias + w[1]*up[x] + w[4]*mid[x] + w[7]*down[x]
	if x >= d {
		a += w[0]*up[x-d] + w[3]*mid[x-d] + w[6]*down[x-d]
	}
	if x+d < len(mid) {
		a += w[2]*up[x+d] + w[5]*mid[x+d] + w[8]*down[x+d]
	}
	return
}
