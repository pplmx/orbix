package server

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// rawBoundary maps a rendered byte offset of the concatenated raw bytes to a raw byte offset,
// stopping before a multi-byte rune whose rendering crosses the offset. It is the rule
// keptTokensInSpans documents, written out here so the fuzz oracle does not call the helper under
// test.
func rawBoundary(raw []byte, rendered int) int {
	at, seen := 0, 0
	for at < len(raw) && seen < rendered {
		r, size := utf8.DecodeRune(raw[at:])
		if r == utf8.RuneError && size == 1 {
			start := at
			for at < len(raw) {
				r2, s2 := utf8.DecodeRune(raw[at:])
				if r2 != utf8.RuneError || s2 != 1 {
					break
				}
				at++
			}
			if seen+len("\uFFFD") > rendered {
				return start
			}
			seen += len("\uFFFD")
			continue
		}
		if seen+size > rendered {
			return at
		}
		seen += size
		at += size
	}
	return at
}

// FuzzKeptTokensInSpans checks the selection rule the tool-call logprob list depends on: an entry
// is kept exactly when its raw bytes lie wholly inside the raw range one of the rendered prose
// ranges maps to, and only the entries are kept, in reply order.
//
// The ranges are built in rendered offsets and mapped to raw offsets by rawBoundary, because the
// parser reports byte offsets into the reply text while the entries are measured by their raw
// bytes: on a byte-level vocabulary one character of the reply comes from several tokens, each
// rendering as its own replacement character. Entries are built from the raw bytes of the three
// fuzz strings, each with the text its raw bytes render to on their own, the way describeTokens
// builds them.
func FuzzKeptTokensInSpans(f *testing.F) {
	f.Add("ab", "cd", "ef", 0, 2, 4)
	f.Add("", "", "", 0, 0, 0)
	f.Add("a", "bc", "def", 1, 3, 6)
	f.Add("abc", "d", "ef", 0, 4, 7)
	f.Add("\xe4", "\xb8", "\xad", 0, 1, 2)

	f.Fuzz(func(t *testing.T, a, b, c string, c1, c2, c3 int) {
		parts := []string{a, b, c}
		described := make([]logprobText, len(parts))
		var raw []byte
		for i, part := range parts {
			raw = append(raw, part...)
			described[i] = logprobText{text: strings.ToValidUTF8(part, "\uFFFD"), raw: []byte(part)}
		}
		total := len(strings.ToValidUTF8(string(raw), "\uFFFD"))

		// Three one-byte spans at the given offsets, clamped into the rendered reply and dropped
		// when the offset is outside it. They stay ordered and non-overlapping after the clamp
		// because the offsets are compared before they are used.
		cuts := []int{c1, c2, c3}
		spans := make([]proseSpan, 0, len(cuts))
		last := 0
		for _, cut := range cuts {
			start := max(0, min(cut, total))
			end := min(start+1, total)
			if start < last || start >= end {
				continue
			}
			spans = append(spans, proseSpan{start, end})
			last = end
		}

		got := keptTokensInSpans(described, spans)

		// The oracle by the definition: cumulative offsets over the entries' raw bytes, kept when
		// the whole entry sits inside one of the mapped raw ranges.
		rawSpans := make([]proseSpan, 0, len(spans))
		for _, sp := range spans {
			start := rawBoundary(raw, sp.start)
			end := rawBoundary(raw, sp.end)
			if end > start {
				rawSpans = append(rawSpans, proseSpan{start, end})
			}
		}
		var want []string
		at := 0
		for _, d := range described {
			start, end := at, at+len(d.raw)
			at = end
			// Wholly inside a range. The extra `start < sp.end` covers the entry that carries
			// no bytes: it describes nothing, and the function drops it once it sits at or past
			// a range's end rather than at its start.
			for _, sp := range rawSpans {
				if start >= sp.start && end <= sp.end && start < sp.end {
					want = append(want, d.text)
					break
				}
			}
		}
		if len(got) != len(want) {
			t.Fatalf("kept %d entries from %q, want %d (spans %v)", len(got),
				[]string{a, b, c}, len(want), spans)
		}
		for i := range got {
			if got[i].text != want[i] {
				t.Fatalf("entry %d is %q, want %q (spans %v, texts %q)", i, got[i].text, want[i],
					spans, []string{a, b, c})
			}
		}
	})
}

// FuzzHeldUpTo checks the filter used when a stop string is found only at the end of a stream: the
// descriptions released with the cut are a prefix whose bytes fit inside the released text, and the
// token straddling the cut is dropped rather than half-described.
//
// n is the released byte count, so the boundary is fuzzed directly: 0, a value inside an entry, one
// exactly at an entry's end, and one past the last entry all have to behave.
func FuzzHeldUpTo(f *testing.F) {
	f.Add("ab", "cd", "ef", 0)
	f.Add("ab", "cd", "ef", 2)
	f.Add("ab", "cd", "ef", 3)
	f.Add("ab", "cd", "ef", 6)
	f.Add("", "", "", 0)
	f.Add("x", "", "y", 1)

	f.Fuzz(func(t *testing.T, a, b, c string, n int) {
		held := []heldToken{
			{described: []logprobText{{text: a, raw: []byte(a), logprob: 1}}, offset: 0},
			{described: []logprobText{{text: b, raw: []byte(b), logprob: 2}}, offset: len(a)},
			{described: []logprobText{{text: c, raw: []byte(c), logprob: 3}}, offset: len(a) + len(b)},
		}
		got, offset := heldUpTo(held, n)

		// The oracle: include entries while their raw bytes fit, then stop at the first that does
		// not -- everything after it describes text past the cut.
		var want []string
		used := 0
		for _, e := range []struct{ text string }{{a}, {b}, {c}} {
			if used+len(e.text) > n {
				break
			}
			used += len(e.text)
			want = append(want, e.text)
		}
		if len(got) != len(want) {
			t.Fatalf("heldUpTo(%d) kept %d entries from %q, want %d", n,
				len(got), []string{a, b, c}, len(want))
		}
		for i := range got {
			if got[i].text != want[i] {
				t.Fatalf("heldUpTo(%d) entry %d is %q, want %q", n, i, got[i].text, want[i])
			}
		}
		if len(got) > 0 && offset != 0 {
			t.Fatalf("heldUpTo(%d) reports offset %d, want the first included run's 0", n, offset)
		}
	})
}
