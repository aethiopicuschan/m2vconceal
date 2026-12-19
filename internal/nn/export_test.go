package nn

// Logits computes the logits z of a grid into out, for tests.
func (m *Model) Logits(height int, width int, x []float32, s []float32, out []float32) (err error) {
	err = m.run(height, width, x, s, nil, out, true)
	return
}

// Bands returns the number of worker goroutines plus one, for tests.
func (m *Model) Bands() (n int) {
	n = 1
	if m.pool != nil {
		n += len(m.pool.jobs)
	}
	return
}

// Exited returns a channel that is closed once the workers of m have
// returned, at once for a Model without workers. It refers to the pool of m
// only, so that m can become unreachable.
func Exited(m *Model) (c <-chan struct{}) {
	ch := make(chan struct{})
	c = ch
	p := m.pool
	if p == nil {
		close(ch)
		return
	}
	go func() {
		p.exited.Wait()
		close(ch)
	}()
	return
}
