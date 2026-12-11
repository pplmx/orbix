package server

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/jsongrammar"
	"github.com/pplmx/orbix/internal/tokenize"
)

// This file covers the per-server cache of the JSON constraint's vocabulary: the byte view of the
// tokenizer's vocabulary and the trie over it, built once and shared by every constrained request.
//
// The split's contract is in jsongrammar (an Index is immutable and shared, a Mask is per request)
// and its per-token semantics are covered by that package's differential test. What is checked
// here is the server's use of it: one build per Server, concurrent first requests see the same
// index, masks from it are independent, and a cached constraint answers exactly like the
// pre-cache path of building its own mask from a fresh byte view.

// newJSONCacheServer builds a server whose JSON cache has not been touched.
//
// newTestServer takes a *testing.T and starts the pump the same way; this one takes testing.TB so
// the cache benchmarks can use it, and it is otherwise the same construction -- a real fixture
// model, tokenizer and engine, because the cache's key is the tokenizer's vocabulary.
func newJSONCacheServer(tb testing.TB) *Server {
	tb.Helper()
	path := filepath.Join(tb.TempDir(), "json-cache.gguf")
	raw, err := gguftest.Default().Bytes()
	if err != nil {
		tb.Fatalf("gguftest: %v", err)
	}
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		tb.Fatalf("write fixture: %v", err)
	}
	gf, err := gguf.Open(path)
	if err != nil {
		tb.Fatalf("Open: %v", err)
	}
	tok, err := tokenize.New(gf)
	if err != nil {
		tb.Fatalf("tokenize: %v", err)
	}
	eng, err := engine.New(path, engine.Options{MaxActive: 4})
	if err != nil {
		tb.Fatalf("engine.New: %v", err)
	}
	cfg := eng.Model().Config()
	srv, err := New(eng, tok, Config{ModelName: cfg.Name, ContextLen: cfg.ContextLen})
	if err != nil {
		tb.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	tb.Cleanup(cancel)
	srv.StartPump(ctx)
	return srv
}

// tokenizerVocabulary builds the token-id → bytes view the way the server did before the cache:
// one PieceBytes call per id, per request.
func tokenizerVocabulary(tok *tokenize.Tokenizer, vocabSize int) [][]byte {
	bytes := make([][]byte, vocabSize)
	for id := range vocabSize {
		bytes[id] = tok.PieceBytes(int32(id))
	}
	return bytes
}

// uncachedJSONConstraint is the path that existed before the cache: fresh byte view, fresh mask,
// and therefore a fresh trie, per caller.
func uncachedJSONConstraint(srv *Server) *jsonConstraint {
	return &jsonConstraint{mask: jsongrammar.NewMask(tokenizerVocabulary(srv.tok, srv.eng.Model().Config().VocabSize))}
}

// byteTokenIDs maps each byte to the token id that emits it alone. The fixture vocabulary has a
// fallback piece for every byte, so a test can move a mask byte by byte without assuming the id is
// the byte's value.
func byteTokenIDs(t *testing.T, srv *Server) [256]int32 {
	t.Helper()
	var ids [256]int32
	for i := range ids {
		ids[i] = -1
	}
	for id := range srv.eng.Model().Config().VocabSize {
		bs := srv.tok.PieceBytes(int32(id))
		if len(bs) == 1 && ids[bs[0]] < 0 {
			ids[bs[0]] = int32(id)
		}
	}
	for b := range ids {
		if ids[b] < 0 {
			t.Fatalf("the vocabulary cannot spell byte %#x on its own", b)
		}
	}
	return ids
}

// advance moves a mask by feeding prefix one byte at a time.
func advance(t *testing.T, m *jsongrammar.Mask, ids [256]int32, prefix string) {
	t.Helper()
	for i := range len(prefix) {
		if !m.Accept(ids[prefix[i]]) {
			t.Fatalf("setup byte %q refused", prefix[i])
		}
	}
}

// constraintSink keeps benchmarked constraints reachable so the compiler keeps the calls.
var constraintSink *jsonConstraint

// TestJSONVocabularyCachedOnce pins the per-Server build: the second constraint is built over the
// same index, and its mask starts at the document's beginning independently of the first one.
func TestJSONVocabularyCachedOnce(t *testing.T) {
	srv := newJSONCacheServer(t)
	if srv.jsonIndex != nil {
		t.Fatalf("the JSON index was built before the first constrained request")
	}
	first := srv.newJSONConstraint()
	built := srv.jsonIndex
	if built == nil {
		t.Fatalf("the first constrained request did not build the JSON index")
	}
	second := srv.newJSONConstraint()
	if srv.jsonIndex != built {
		t.Errorf("the second constrained request rebuilt the JSON index")
	}
	if first == second {
		t.Errorf("two requests got the same constraint; each needs its own parser position")
	}
	advance(t, first.mask, byteTokenIDs(t, srv), `{"a":`)
	// The second mask has not seen those bytes: sharing the index must not share position.
	if got := second.mask.State().String(); got != "expecting a value" {
		t.Errorf("a second request's mask is at %q after the first request advanced its own", got)
	}
}

// TestJSONVocabularyCacheConcurrent is the race target: concurrent first requests all pay for one
// build, see one published index, and answer the same values as a mask built without the cache.
func TestJSONVocabularyCacheConcurrent(t *testing.T) {
	srv := newJSONCacheServer(t)
	vocabSize := srv.eng.Model().Config().VocabSize
	row := make([]float32, vocabSize)
	want := uncachedJSONConstraint(srv).Mask(row, 32)
	if want == 0 {
		t.Fatalf("the uncached constraint allowed no token at the start of a document")
	}

	const goroutines = 8
	var wg sync.WaitGroup
	gets := make([]*jsongrammar.Index, goroutines)
	counts := make([]int, goroutines)
	wg.Add(goroutines)
	for g := range goroutines {
		go func(g int) {
			defer wg.Done()
			c := srv.newJSONConstraint()
			gets[g] = srv.jsonIndex
			local := make([]float32, vocabSize)
			counts[g] = c.Mask(local, 32)
		}(g)
	}
	wg.Wait()
	for g := range goroutines {
		if gets[g] != gets[0] {
			t.Fatalf("goroutine %d saw a different JSON index than goroutine 0", g)
		}
		if counts[g] != want {
			t.Fatalf("goroutine %d allowed %d tokens, the uncached path allowed %d",
				g, counts[g], want)
		}
	}
	if srv.jsonIndex == nil {
		t.Fatalf("the concurrent requests never built the JSON index")
	}
}

// TestCachedJSONConstraintMatchesUncached drives the cached constraint and the pre-cache path
// through the same positions and budgets and requires the same masked ids, which is what "the
// cache changes no behaviour" means at this layer.
func TestCachedJSONConstraintMatchesUncached(t *testing.T) {
	srv := newJSONCacheServer(t)
	vocabSize := srv.eng.Model().Config().VocabSize
	for _, c := range []struct {
		prefix  string
		after   int
		comment string
	}{
		{"", 32, "the start of a document"},
		{`{"a":`, 4, "a member value one comma from the end"},
		{`{"a": [1, 2, `, 8, "inside two open containers"},
		{`"\u00`, 3, "inside a \\u escape that still owes digits"},
		{`"ab`, 1, "inside a string with one token left"},
	} {
		cached := srv.newJSONConstraint()
		uncached := uncachedJSONConstraint(srv)
		ids := byteTokenIDs(t, srv)
		advance(t, cached.mask, ids, c.prefix)
		advance(t, uncached.mask, ids, c.prefix)
		gotRow := make([]float32, vocabSize)
		wantRow := make([]float32, vocabSize)
		got := cached.Mask(gotRow, c.after)
		want := uncached.Mask(wantRow, c.after)
		if got != want {
			t.Fatalf("%s: the cached constraint allowed %d tokens, the uncached path %d",
				c.comment, got, want)
		}
		for id := range vocabSize {
			gotMasked := math.IsInf(float64(gotRow[id]), -1)
			wantMasked := math.IsInf(float64(wantRow[id]), -1)
			if gotMasked != wantMasked {
				t.Fatalf("%s: token %d masked=%v with the cache, %v without",
					c.comment, id, gotMasked, wantMasked)
			}
		}
	}
}

// BenchmarkNewJSONConstraintCached measures the steady-state per-request cost: a mask over the
// shared index, with no vocabulary pass and no trie build.
func BenchmarkNewJSONConstraintCached(b *testing.B) {
	srv := newJSONCacheServer(b)
	srv.jsonVocabulary() // first request builds; the benchmark measures every later one
	b.Logf("fixture vocabulary: %d tokens", srv.eng.Model().Config().VocabSize)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		constraintSink = srv.newJSONConstraint()
	}
}

// BenchmarkNewJSONConstraintUncached measures the pre-cache cost: one byte view and one trie per
// request.
func BenchmarkNewJSONConstraintUncached(b *testing.B) {
	srv := newJSONCacheServer(b)
	b.Logf("fixture vocabulary: %d tokens", srv.eng.Model().Config().VocabSize)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		constraintSink = uncachedJSONConstraint(srv)
	}
}

// vocabularySink keeps benchmarked vocabularies reachable so the compiler keeps the calls.
var vocabularySink [][]byte

// BenchmarkJSONVocabularyView measures only the per-request byte-view pass, the half of the old
// cost that is not the trie: a server with a 152k vocabulary pays this per token as well, so it
// is reported separately from jsongrammar's build benchmarks.
func BenchmarkJSONVocabularyView(b *testing.B) {
	srv := newJSONCacheServer(b)
	vocabSize := srv.eng.Model().Config().VocabSize
	b.Logf("fixture vocabulary: %d tokens", vocabSize)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		vocabularySink = tokenizerVocabulary(srv.tok, vocabSize)
	}
}

// BenchmarkJSONConstraintMask measures one constrained decoding step: the wrapper's work plus
// Apply. Its point is the comparison with the jsongrammar Apply benchmarks -- the cache moved the
// vocabulary out of the request, not the per-step cost.
func BenchmarkJSONConstraintMask(b *testing.B) {
	srv := newJSONCacheServer(b)
	c := srv.newJSONConstraint()
	row := make([]float32, srv.eng.Model().Config().VocabSize)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if n := c.Mask(row, 64); n == 0 {
			b.Fatal("the constraint allowed no token at the start of a document")
		}
	}
}
