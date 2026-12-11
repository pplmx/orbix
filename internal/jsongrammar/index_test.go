package jsongrammar

import (
	"math"
	"sync"
	"testing"
)

// This file covers the split that lets a server build a vocabulary's trie once instead of once
// per request: Index is the shared, read-only half and a Mask is the per-request half. The
// per-token semantics are already pinned by mask_test.go and the differential test against the
// old implementation; what is checked here is the property the split adds -- that one index can
// serve several masks, in parallel, without either the index or the masks leaking into each other.

// indexTestVocab starts from the byte-per-token vocabulary mask_test.go uses, so a test can move
// a mask by Accept(byte), and adds the multi-byte pieces that make a trie worth sharing: pieces
// that span a boundary, a whole literal, and an escape that cannot be repaired.
func indexTestVocab() [][]byte {
	return vocabFrom(`{"`, `":`, `,"`, "null", "true", "false", "[1,2]", "1.5e3",
		`\u`, "\"\xF5", "\"\xF7", "\"\\", "\"\xE4", `{"a":`)
}

// maskedIDs reports which ids a mask admitted for one row.
func maskedIDs(m *Mask, rowLen, remaining int) (int, []bool) {
	logits := make([]float32, rowLen)
	allowed := m.Apply(logits, remaining)
	masked := make([]bool, rowLen)
	for id := range rowLen {
		masked[id] = math.IsInf(float64(logits[id]), -1)
	}
	return allowed, masked
}

// TestIndexSharedMasksAreIndependent builds two masks from one index, moves them to different
// positions, and checks each still answers exactly as a mask that was never sharing anything.
func TestIndexSharedMasksAreIndependent(t *testing.T) {
	vocab := indexTestVocab()
	index := NewIndex(vocab)
	a := NewMaskWithIndex(index)
	b := NewMaskWithIndex(index)

	for _, setup := range []struct {
		mask *Mask
		in   string
	}{{a, `{"a":`}, {b, `[1, `}} {
		for i := range len(setup.in) {
			if !setup.mask.Accept(int32(setup.in[i])) {
				t.Fatalf("setup byte %q refused", setup.in[i])
			}
		}
	}

	for _, c := range []struct {
		name string
		got  *Mask
		in   string
	}{
		{"object value", a, `{"a":`},
		{"array element", b, `[1, `},
	} {
		t.Run(c.name, func(t *testing.T) {
			want, wantMasked := maskedIDs(mustMaskAt(t, vocab, c.in), 256, 8)
			got, gotMasked := maskedIDs(c.got, 256, 8)
			if got != want {
				t.Fatalf("Apply allowed %d ids, a mask built without sharing allowed %d", got, want)
			}
			for id := range gotMasked {
				if gotMasked[id] != wantMasked[id] {
					t.Fatalf("logit %d masked=%v, a mask built without sharing masked=%v",
						id, gotMasked[id], wantMasked[id])
				}
			}
		})
	}
}

// mustMaskAt returns a mask built without a shared index, advanced by in.
func mustMaskAt(t *testing.T, vocab [][]byte, in string) *Mask {
	t.Helper()
	m := NewMask(vocab)
	for i := range len(in) {
		if !m.Accept(int32(in[i])) {
			t.Fatalf("setup byte %q refused", in[i])
		}
	}
	return m
}

// TestIndexConcurrentMasks is the race-detector target: many masks over one index, each on its
// own goroutine, each required to answer exactly what the serial reference answered.
//
// The masks are built inside the goroutines because that is the shape the server uses -- one
// index made once, one mask per request -- and the rows are per goroutine, because Apply owns the
// logits row it rewrites.
func TestIndexConcurrentMasks(t *testing.T) {
	vocab := indexTestVocab()
	index := NewIndex(vocab)
	const prefix = `{"a": [1, 2, `
	want, wantMasked := maskedIDs(mustMaskAt(t, vocab, prefix), 256, 16)

	const goroutines = 8
	const rounds = 40
	errs := make(chan string, goroutines)
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := 0; g < goroutines; g++ {
		go func(g int) {
			defer wg.Done()
			for range rounds {
				m := NewMaskWithIndex(index)
				for i := range len(prefix) {
					if !m.Accept(int32(prefix[i])) {
						errs <- "a shared index produced a mask that refused the setup prefix"
						return
					}
				}
				got, gotMasked := maskedIDs(m, 256, 16)
				if got != want {
					errs <- "Apply over a shared index allowed a different number of ids"
					return
				}
				for id := range gotMasked {
					if gotMasked[id] != wantMasked[id] {
						errs <- "Apply over a shared index masked a different set of ids"
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
}

// maskSink keeps the benchmarked masks reachable, so the compiler cannot drop the call it is
// supposed to measure.
var maskSink *Mask

// BenchmarkNewMaskReuse measures what a request pays when the index already exists, which is the
// production path after the first request; BenchmarkNewMask in mask_bench_test.go measures the
// build it replaces.
func BenchmarkNewMaskReuse(b *testing.B) {
	index := NewIndex(benchVocab())
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		maskSink = NewMaskWithIndex(index)
	}
}
