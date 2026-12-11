package kernel

import (
	"fmt"
	"runtime"
	"sync"
	"testing"
)

// BenchmarkDRAMRead measures this host's read bandwidth on a slice larger than the
// last-level cache, with one and with several workers.
//
// It is the denominator of the roofline in docs/performance.md: decoding a token has
// to read every weight once, so bytes/token divided by measured bandwidth is the
// floor no kernel change can go below. The sum is a probe, not a numerical result --
// eight accumulators per worker reassociate the addition freely, which is exactly
// what a real dot product must not do.
//
// Run it as
//
//	go test -run '^$' -bench '^BenchmarkDRAMRead$' -benchtime=3x -count=3 ./internal/kernel/
//
// and read the median of the three, discarding the first sample of a session. Each
// iteration reads the whole 512 MiB slice, so -benchtime=3x is three full passes;
// that is the smallest sample that is not a cache artifact.
func BenchmarkDRAMRead(b *testing.B) {
	const sizeMiB = 512
	n := sizeMiB * 1024 * 1024 / 4
	buf := make([]float32, n)
	for i := range buf {
		buf[i] = float32(i%17) * 0.5
	}
	// Touch the slice once so page faults are not part of the first timed pass.
	sink = sumProbe(buf)
	b.SetBytes(int64(n) * 4)

	for _, workers := range []int{1, 2, 4, 8, 16, 32, 64, 128} {
		if workers > runtime.GOMAXPROCS(0) {
			continue
		}
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			// The buffer is reused by every sub-benchmark now, so a collection during
			// a timed pass would be the only heap work in the measurement. Collecting
			// here keeps GC out of the timed region.
			runtime.GC()
			b.ResetTimer()
			for range b.N {
				if workers == 1 {
					sink += sumProbe(buf)
					continue
				}
				sink += sumProbeParallel(buf, workers)
			}
			b.ReportMetric(float64(n)*4*float64(b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
		})
	}
}

// sink keeps the probe's sum observable. Written only from the benchmark's own
// goroutines after they join, so no lock is needed.
var sink float32

// sumProbe sums b with eight accumulators, which is enough to hide the add's latency
// and leave the loads as the bound. The value is meaningless; see BenchmarkDRAMRead.
func sumProbe(b []float32) float32 {
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	i := 0
	for ; i+8 <= len(b); i += 8 {
		s0 += b[i]
		s1 += b[i+1]
		s2 += b[i+2]
		s3 += b[i+3]
		s4 += b[i+4]
		s5 += b[i+5]
		s6 += b[i+6]
		s7 += b[i+7]
	}
	for ; i < len(b); i++ {
		s0 += b[i]
	}
	return (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
}

// sumProbeParallel splits the same probe into contiguous chunks. No reduction order
// is promised; the result is only accumulated into sink.
func sumProbeParallel(b []float32, workers int) float32 {
	chunk := (len(b) + workers - 1) / workers
	partial := make([]float32, workers)
	var wg sync.WaitGroup
	for w := range workers {
		lo := w * chunk
		hi := min(lo+chunk, len(b))
		wg.Go(func() {
			partial[w] = sumProbe(b[lo:hi])
		})
	}
	wg.Wait()
	var s float32
	for _, p := range partial {
		s += p
	}
	return s
}
