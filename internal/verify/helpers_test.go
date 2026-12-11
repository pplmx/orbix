package verify

import (
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
	"github.com/pplmx/orbix/internal/tokenize"
)

// writeModel writes a fixture model and returns its path.
func writeModel(t *testing.T, m gguftest.Model) string {
	t.Helper()
	return m.Write(t, t.TempDir())
}

// loadTokenizer opens path and builds the tokenizer a request would use.
func loadTokenizer(t *testing.T, path string) (*tokenize.Tokenizer, *gguf.File) {
	t.Helper()
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("gguf.Open(%s): %v", path, err)
	}
	tok, err := tokenize.New(f)
	if err != nil {
		t.Fatalf("tokenize.New: %v", err)
	}
	return tok, f
}
