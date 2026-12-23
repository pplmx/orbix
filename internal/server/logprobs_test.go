package server

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// TestDescribeStreamedTokenStripsTheFirstLeadingSpace pins the branch that removes a leading
// space from the token the leading-space rule applies to.
//
// The schema wants the chunk's own text, which the stream decoder produced with that rule
// already applied, but the offset is counted over the byte run -- so when the chunk's text came
// out shorter than the piece, the piece loses its space to match. Deleting the branch left the
// whole package green: every existing streaming-logprobs test goes through the fixture's
// decoder, and its first emitted token does not begin with a space.
func TestDescribeStreamedTokenStripsTheFirstLeadingSpace(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, ContextLen: 512})

	// id 3's piece is a bare space in this fixture.
	const spaceID = 3
	if raw := srv.tok.PieceBytes(spaceID); len(raw) == 0 || raw[0] != ' ' {
		t.Fatalf("token %d is not a space-led piece any more (%q); pick another id",
			spaceID, string(raw))
	}

	// First, and the shown text has no leading space: the space is removed so the offset and
	// the text agree.
	got := srv.describeStreamedToken(spaceID, "", 0, nil, true)
	if len(got[0].raw) != 0 || got[0].text != "" {
		t.Errorf("first token: raw %q text %q, want both empty after stripping the space",
			string(got[0].raw), got[0].text)
	}

	// Not first: the rule does not apply, so the space stays.
	got = srv.describeStreamedToken(spaceID, "", 0, nil, false)
	if len(got[0].raw) != 1 || got[0].raw[0] != ' ' {
		t.Errorf("non-first token: raw %q, want the space kept", string(got[0].raw))
	}

	// First, but the shown text already begins with a space: the piece keeps its own.
	got = srv.describeStreamedToken(spaceID, " x", 0, nil, true)
	if len(got[0].raw) != 1 {
		t.Errorf("shown text starts with a space: raw %q, want it kept", string(got[0].raw))
	}
}

// TestDescribeTokensTrimsLeadingSpacesWhenAPieceIsInvalidUTF8 covers the byte count describeTokens
// uses to remove the leading space the decoder trimmed.
//
// It computed that count as the sum of raw piece lengths minus len(DecodeCompletion). A piece
// that is not valid UTF-8 renders as a three-byte U+FFFD, so the content can be longer than the
// raw bytes and the difference clamped to zero even though a leading space had been removed.
// Measured on the byte-token fixture's "\xef" (ids [space, 0xef]): pieces 2, content 3 bytes,
// and the entries described " \uFFFD" against a content of "\uFFFD". The count is now taken from
// the leading spaces themselves.
func TestDescribeTokensTrimsLeadingSpacesWhenAPieceIsInvalidUTF8(t *testing.T) {
	srv, tok := newTestServerModel(t, gguftest.Model{NoEOS: true, ContextLen: 256, NoBytes: false})
	for _, reply := range []string{"\xef", " \xef", " a\xef", "  a\xef", " Hi", " a中"} {
		ids := tok.Encode(reply, false)
		samples := make([]sampledToken, len(ids))
		for i, id := range ids {
			samples[i] = sampledToken{id: id, logprob: -1}
		}
		described := srv.describeTokens(samples)
		var joined []byte
		for _, d := range described {
			joined = append(joined, d.raw...)
		}
		// The bytes render the way DecodeCompletion does: an invalid byte run becomes U+FFFD,
		// so the comparison is on the rendered text, not on the raw bytes.
		rendered := strings.ToValidUTF8(string(joined), "\uFFFD")
		if want := tok.DecodeCompletion(ids); rendered != want {
			t.Errorf("reply %q: the entries render to %q, the content is %q",
				reply, rendered, want)
		}
	}
}

// TestCompletionAlternativesKeepTheMostLikelyOfATiedText pins which of two alternatives that
// TestCompletionAlternativesKeepTheMostLikelyOfATiedText pins which of two alternatives that
// render to the same string survives into the response.
//
// The completions schema keys its alternatives by token text, so two tokens whose bytes render
// the same can only contribute one key. Which one matters: the list arrives in descending
// probability, and a JSON parser keeps the last duplicate -- so emitting both meant the value a
// client read back was the *least* likely of the clashing tokens.
//
// Measured before the fix: {"\uFFFD":-0.1,"\uFFFD":-2.5,"ok":-3} parsed to -2.5, so a request
// asking for the top candidates reported a token 2.4 nats less likely than the one it displaced.
// A byte-level vocabulary is where this happens -- Qwen3-0.6B has 1138 ids that render as a bare
// U+FFFD -- so it is reachable by any non-ASCII top-k list, not a contrived input.
//
// The assertion is on the parsed value rather than on the encoded bytes, because the bytes
// containing a duplicate key is only a problem insofar as a client loses the right number.
func TestCompletionAlternativesKeepTheMostLikelyOfATiedText(t *testing.T) {
	described := []logprobText{{
		text:    "a",
		raw:     []byte("a"),
		logprob: -0.2,
		top: []logprobText{
			{text: "\uFFFD", raw: []byte{0x80}, logprob: -0.1},
			{text: "\uFFFD", raw: []byte{0x81}, logprob: -2.5},
			{text: "ok", raw: []byte("ok"), logprob: -3.0},
		},
	}}

	out := completionLogprobs(described, 0)
	tops, ok := out["top_logprobs"].([]orderedLogprobs)
	if !ok || len(tops) != 1 {
		t.Fatalf("top_logprobs = %#v, want one position", out["top_logprobs"])
	}

	raw, err := json.Marshal(tops[0])
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var parsed map[string]float32
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("unmarshal %s: %v", raw, err)
	}
	if got := parsed["\uFFFD"]; got != -0.1 {
		t.Errorf("the clashing key reads back %v, want -0.1 -- the most likely of the two, not "+
			"the last one written (the parsed object had %d keys from 3 alternatives: %s)",
			got, len(parsed), raw)
	}
	if parsed["ok"] != -3.0 {
		t.Errorf("the alternative that does not clash reads back %v, want -3", parsed["ok"])
	}
	if len(parsed) != 2 {
		t.Errorf("parsed %d keys, want 2: the duplicate text has to cost exactly one entry",
			len(parsed))
	}

	// The encoded object must not carry a repeated key at all. Asserting only on the parsed value
	// would pass an encoder that wrote both and happened to put the likely one last, which a
	// later ordering change would silently invert.
	//
	// Counted on the literal character, not on a `\uFFFD` escape: json.Marshal writes the
	// replacement character as itself, so counting escapes finds zero and a wrong needle would
	// make this assertion vacuous.
	if n := strings.Count(string(raw), "\uFFFD"); n != 1 {
		t.Errorf("the encoded object mentions the clashing text %d times: %s", n, raw)
	}
}

// TestStopsHeldWithRejectsAReleaseThatDoesNotEndWithTheToken covers the case the streaming loop
// reaches when the gate's release stops before this token's own text: the token is still withheld,
// so its entry must wait in the held list rather than go out with the chunk.
//
// Measured before adding this: changing that branch's false to true left the whole server suite
// green, and `just coverage` put the line at 0% -- the function had no direct test, and every
// existing streaming test happens to construct the two shapes where the release does end with the
// token. The caller's comment cites this shape as reachable ("the release stopped before this
// token and the entry waits"), so the branch is real code and not a defensive arm.
func TestStopsHeldWithRejectsAReleaseThatDoesNotEndWithTheToken(t *testing.T) {
	entry := []logprobText{{text: "北", raw: []byte("北"), logprob: -0.5}}
	held := []heldToken{{described: entry, offset: 0}}

	// The release stops before the token: the token is withheld, so its entry belongs in held.
	if got := stopsHeldWith("北京", "北", entry, held); got {
		t.Error("stopsHeldWith(\"北京\", \"北\") = true; the release does not end with the " +
			"token's text, so the entry has to wait rather than be described in this chunk")
	}

	// A release that ends with the token does include it, which is the shape the streaming tests
	// already exercise -- asserted here so the two cases are read together. HasSuffix is asked of
	// the release, so the token is the suffix: "北京" ends with "京", not with "北".
	if got := stopsHeldWith("京", "北京", entry, held); !got {
		t.Error("stopsHeldWith(\"京\", \"北京\") = false; the release ends with the token's text")
	}

	// The whole-release shape is excluded from held even though the suffix matches, because the
	// same entry is already in held and describing it twice was the defect the comment names.
	if got := stopsHeldWith("京", "京", entry, held); got {
		t.Error("stopsHeldWith(\"京\", \"京\") = true with held non-empty; stopHeld already " +
			"holds this token's entry, so adding it again describes one character twice")
	}

	// No described entries means nothing to place, whatever the text says.
	if got := stopsHeldWith("北", "北京", nil, held); got {
		t.Error("stopsHeldWith with a nil described entry returned true")
	}

	// The two guard halves are separate conditions, and the case above reaches neither on its own:
	// its release does not end with the token, so HasSuffix refuses it whatever the guard does.
	// Each half needs its own shape. `text == ""` with a release that ends with it -- every string
	// ends with the empty string -- and `described == nil` with a release that does end with the
	// token. Relaxing the `||` to `&&` left the suite green on 2026-12-10: measured, both of these
	// answered true.
	if got := stopsHeldWith("", "abc", entry, held); got {
		t.Error("stopsHeldWith with an empty token text returned true; every release ends with " +
			"the empty string, so the guard is the only thing refusing this")
	}
	if got := stopsHeldWith("b", "ab", nil, held); got {
		t.Error("stopsHeldWith with a nil described entry and a matching release returned true")
	}
}

// TestAppendHeldStartsTheRunAtTheFirstHeldOffset covers the offset the combined run reports.
//
// A held run is contiguous in the reply, so the combined run starts where the *first* held piece
// started -- not where the caller's own offset points and not where a later held piece started.
// The guard is `if all == nil` inside the loop, which is true only before the first non-nil entry
// is appended. Flipped to `!=` it sets the offset on every iteration after the first, and keeps
// the caller's value when there is only one; measured 2026-12-10, two held pieces answered 9 and a
// single one answered 100 against the correct 7.
//
// Nothing tested this function directly, and the streaming tests that reach it happen to publish
// chunks whose text is read whole rather than at an offset, so a wrong number there is invisible
// in the reply's text but wrong in every text_offset a client indexes with.
func TestAppendHeldStartsTheRunAtTheFirstHeldOffset(t *testing.T) {
	a := []logprobText{{text: "a"}}
	b := []logprobText{{text: "b"}}
	released := []logprobText{{text: "c"}}

	// Two held runs: the combined run starts at the first one's offset, 7.
	all, off := appendHeld([]heldToken{{described: a, offset: 7}, {described: b, offset: 9}},
		released, 100)
	if off != 7 {
		t.Errorf("offset = %d with two held runs, want 7 (the first one's)", off)
	}
	if len(all) != 3 {
		t.Errorf("combined run has %d entries, want 3", len(all))
	}

	// One held run: still the held offset, not the caller's 100.
	if _, off := appendHeld([]heldToken{{described: a, offset: 7}}, released, 100); off != 7 {
		t.Errorf("offset = %d with one held run, want 7", off)
	}

	// A held entry with no description is skipped, and it must not claim the offset: the run
	// starts at the first entry that actually carries text.
	if _, off := appendHeld([]heldToken{{offset: 5}, {described: a, offset: 7}}, released, 100); off != 7 {
		t.Errorf("offset = %d, want 7: an empty held entry is not where the run starts", off)
	}

	// Nothing held: the released run keeps the caller's offset, which is where it starts.
	if _, off := appendHeld(nil, released, 100); off != 100 {
		t.Errorf("offset = %d with nothing held, want the caller's 100", off)
	}
}

// TestRenderedCoveringConvertsUnitsAtAnEntryBoundary covers the raw-to-rendered conversion.
//
// The two units differ exactly when the vocabulary is byte-level: an entry holding one invalid
// byte renders as a three-byte replacement character, so the entries covering the first n raw
// bytes of the content cover more than n bytes of text. The accumulator is `raw += len(d.raw)`,
// and as a subtraction it runs negative, so the stop condition never fires and the function
// answers the whole list's rendered width however small n is -- measured 2026-12-10: one entry
// of one raw byte answered 6 for n=1 against the correct 3.
//
// What goes wrong then is the caller's: keptTokens is asked for a budget of 6 instead of 3, so a
// reply cut at its first byte keeps entries describing text that is not there.
func TestRenderedCoveringConvertsUnitsAtAnEntryBoundary(t *testing.T) {
	// Three entries: 1 raw byte rendering as 3, then 3 raw bytes rendering as 3, then 2 and 2.
	described := []logprobText{
		{text: "\uFFFD", raw: []byte{0x80}},
		{text: "abc", raw: []byte("abc")},
		{text: "de", raw: []byte("de")},
	}
	cases := []struct{ raw, want int }{
		// Nothing asked for: no entry is needed.
		{0, 0},
		// One raw byte is covered by the first entry alone, whose text is three bytes.
		{1, 3},
		// Up to four raw bytes: the first two entries, six bytes of text.
		{4, 6},
		// Past the end: everything.
		{6, 8},
		{100, 8},
		// A budget that ends inside the second entry: only the first is wholly covered. Counting
		// the straddling entry would hand keptTokens its full rendered length, and the entry would
		// be reported beside a reply cut short.
		{2, 3},
		{3, 3},
	}
	for _, c := range cases {
		if got := renderedCovering(described, c.raw); got != c.want {
			t.Errorf("renderedCovering(%d raw bytes) = %d, want %d", c.raw, got, c.want)
		}
	}
}

// TestRenderedPrefixRawBytesMapsARenderedCutToARawBoundary covers the inverse conversion the
// stop-cut budget needs when the reply contains invalid bytes.
//
// strings.ToValidUTF8 collapses a run of invalid bytes into one U+FFFD (three bytes), so the
// rendered length and the raw length disagree by an amount the walk has to recover from the
// bytes themselves rather than from arithmetic. A cut ending in the middle of a rendered rune
// cannot come from a stop string (those match whole strings), but the walk still has to stop
// before the run it cannot finish.
func TestRenderedPrefixRawBytesMapsARenderedCutToARawBoundary(t *testing.T) {
	described := []logprobText{
		{text: "\uFFFD", raw: []byte{0xef}},
		{text: "ab", raw: []byte("ab")},
		{text: "\uFFFD", raw: []byte{0xe4, 0xb8}},
	}
	// Rendered: U+FFFD (3) + "ab" (2) + U+FFFD (3) = 8 bytes from 5 raw bytes.
	cases := []struct {
		text string
		want int
	}{
		{"", 0},
		{"\uFFFD", 1},
		{"\uFFFDab", 3},
		{"\uFFFDab\uFFFD", 5},
		// Two bytes short of the last replacement character: the run renders as one U+FFFD
		// only when its last byte arrives, so a cut inside it covers none of its raw bytes.
		{"\uFFFDab\uFFFD"[:7], 3},
	}
	for _, c := range cases {
		if got := renderedPrefixRawBytes(described, c.text); got != c.want {
			t.Errorf("renderedPrefixRawBytes(%q) = %d raw bytes, want %d", c.text, got, c.want)
		}
	}
}

// TestDescribeStreamedTokenHandlesATokenWithNoBytes covers the empty-piece shape.
// TestDescribeStreamedTokenHandlesATokenWithNoBytes covers the empty-piece shape.
//
// describeStreamedToken's first-token rule reads raw[0] after checking the length, and the length
// can be zero: PieceBytes answers nil for a Control token and for an id outside the vocabulary,
// and the end-of-sequence id is a Control one. A sweep left `len(raw) > 0` as `>= 0` alive, which
// indexes the empty slice and takes the response down -- reachable if a sampler ever emits a
// special token mid-reply, which nothing but the stop set prevents.
func TestDescribeStreamedTokenHandlesATokenWithNoBytes(t *testing.T) {
	srv, _ := newTestServerModel(t, gguftest.Model{NoEOS: true, ContextLen: 512})
	cfg := srv.eng.Model().Config()
	eos := int32(cfg.EOSID)
	if raw := srv.tok.PieceBytes(eos); len(raw) != 0 {
		t.Fatalf("token %d has bytes %q; this test needs an id whose piece is empty",
			eos, string(raw))
	}
	got := srv.describeStreamedToken(eos, "", 0, nil, true)
	if len(got) != 1 {
		t.Fatalf("%d entries, want 1", len(got))
	}
	if len(got[0].raw) != 0 || got[0].text != "" {
		t.Errorf("raw %q text %q, want both empty", string(got[0].raw), got[0].text)
	}
}
