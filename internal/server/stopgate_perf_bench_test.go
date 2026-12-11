package server

import "testing"

// BenchmarkStopGatePush measures the streaming stop gate's bookkeeping on its own.
//
// The gate keeps every byte it has seen and rescans that prefix for every stop
// string on every push, so its cost per push grows with the text so far. The
// sizes below are boundary probes, not a claim that a reply reaches them: the
// 512-byte row is roughly a 128-token reply at four bytes per token, which is the
// shape `orbix bench --max-tokens 128` generates, and the larger rows are there to
// show the quadratic term in isolation.
//
// The stop list is a mix of one short and two longer strings so cutAtStop has to
// scan more than one needle, which is the ordinary case for a client.
func BenchmarkStopGatePush(b *testing.B) {
	stop := []string{"</s>", "\n\n", "USER:"}
	cases := []struct {
		name  string
		size  int // total bytes pushed per operation
		chunk int // bytes per push
	}{
		{"reply/512B/chunk4", 512, 4},
		{"reply/2KiB/chunk4", 2048, 4},
		{"text/8KiB/chunk64", 8 << 10, 64},
		{"text/32KiB/chunk64", 32 << 10, 64},
		{"text/128KiB/chunk64", 128 << 10, 64},
	}
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			text := make([]byte, c.size)
			for i := range text {
				// No byte sequence above can complete a stop string, so every push
				// takes the no-match path that scans the whole prefix.
				text[i] = 'a'
			}
			b.SetBytes(int64(c.size))
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				g := &stopGate{stop: stop}
				var released int
				for lo := 0; lo < len(text); lo += c.chunk {
					hi := min(lo+c.chunk, len(text))
					out, found := g.push(string(text[lo:hi]))
					if found {
						b.Fatal("stop matched text that contains no stop string")
					}
					released += len(out)
				}
				out, found := g.flush()
				released += len(out)
				if found || released != len(text) {
					// Every byte is ordinary output, so the pushes plus the flush must
					// release the whole text. A different answer means the gate's contract
					// changed and the timings below describe a different code path.
					b.Fatalf("released %d of %d bytes, found=%v", released, len(text), found)
				}
			}
		})
	}
}

// BenchmarkStopGateReply cost per streamed reply: push a 512-byte reply four bytes at
// a time and flush, which is the whole gate lifetime for one 128-token choice.
//
// It is separate from BenchmarkStopGatePush because the number a reader needs for the
// end-to-end question is ns per *request*, not ns per byte.
func BenchmarkStopGateReply(b *testing.B) {
	stop := []string{"</s>", "\n\n", "USER:"}
	text := make([]byte, 512)
	for i := range text {
		text[i] = 'a'
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		g := &stopGate{stop: stop}
		for lo := 0; lo < len(text); lo += 4 {
			g.push(string(text[lo : lo+4]))
		}
		g.flush()
	}
}

// BenchmarkStopGateReply24KiB is the same per-request cost at a text size larger
// than this checkpoint's 4096-position window can generate (4 KiB of text per 1024
// tokens is already pessimistic; 24 KiB is past the window at any token size).
func BenchmarkStopGateReply24KiB(b *testing.B) {
	stop := []string{"</s>", "\n\n", "USER:"}
	text := make([]byte, 24<<10)
	for i := range text {
		text[i] = 'a'
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		g := &stopGate{stop: stop}
		for lo := 0; lo < len(text); lo += 4 {
			g.push(string(text[lo : lo+4]))
		}
		g.flush()
	}
}

// TestStopGatePushCopiesText pins the ownership rule the benchmarks rely on: push
// must copy its input, so a caller that reuses a decode buffer cannot change what
// the gate releases later. It is not a performance claim, and it is here because a
// benchmark that called push with aliased storage would be measuring nothing real.
func TestStopGatePushCopiesText(t *testing.T) {
	// "ab" is a proper prefix of the stop string, so the gate holds it rather than
	// releasing it. The held bytes are what a later flush returns.
	g := &stopGate{stop: []string{"abc"}}
	buf := []byte("ab")
	rel, found := g.push(string(buf))
	if found || rel != "" {
		t.Fatalf("push = (%q, %v), want (\"\", false)", rel, found)
	}
	buf[0] = 'j'
	if got, _ := g.flush(); got != "ab" {
		t.Fatalf("flush = %q, want ab: push aliased the caller's buffer", got)
	}
}
