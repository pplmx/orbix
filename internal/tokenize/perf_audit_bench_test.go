package tokenize

import (
	"os"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
)

// BenchmarkEncodeLargeInput measures prompt tokenization on inputs at and past the
// largest prompt this engine's default window can hold, using the real checkpoint's
// vocabulary rather than a small test fixture.
//
// Tokenization is a per-request cost, so the figure that matters for an end-to-end
// claim is ns per request at the window's length, not a per-byte rate on a
// benchmark-sized string. The rows are 1 KiB, 16 KiB (4096 Byte-level-BPE tokens
// at four bytes each) and 256 KiB, the last to show how the cost moves once the
// input is far beyond any window this checkpoint allows.
func BenchmarkEncodeLargeInput(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a GGUF file")
	}
	f, err := gguf.Open(path)
	if err != nil {
		b.Fatalf("Open: %v", err)
	}
	tok, err := New(f)
	if err != nil {
		b.Fatalf("New: %v", err)
	}
	// A repeated ordinary sentence: no unknown bytes, no special tokens, so the
	// timing is the tokenizer's segmentation work rather than a fallback path.
	unit := "Once upon a time there was a little girl named Lily. "
	for _, size := range []int{1 << 10, 16 << 10, 256 << 10} {
		text := strings.Repeat(unit, size/len(unit)+1)[:size]
		b.Run(sizeName(size), func(b *testing.B) {
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			b.ResetTimer()
			var ids []int32
			for range b.N {
				ids = tok.Encode(text, true)
			}
			if len(ids) == 0 {
				b.Fatal("Encode returned no tokens")
			}
		})
	}
}

func sizeName(n int) string {
	switch {
	case n >= 1<<20:
		return "size=1MiB"
	case n >= 1<<10:
		return "size=" + itoa(n>>10) + "KiB"
	default:
		return "size=" + itoa(n) + "B"
	}
}

// itoa is a small decimal formatter for the sub-benchmark names above; the
// package's tests do not otherwise import strconv.
func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}
