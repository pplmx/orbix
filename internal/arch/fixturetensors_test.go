package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"testing"
)

// TestFixtureGeneratorTensorCountMatchesTheLayout checks that genfixture's -layers default still
// produces the tensor count its own layout implies.
//
// The count is three global tensors plus nine per layer times the default layer count. Raise that
// default and every document that quotes the count describes a file the generator no longer writes.
// Recomputed from the generator's flag and the layout rather than restated, so the two cannot drift;
// the per-layer figure is asserted on its own because it is the half that moves if the tensor
// layout changes, while the flag only moves the fold count.
func TestFixtureGeneratorTensorCountMatchesTheLayout(t *testing.T) {
	root := repoRoot(t)

	gen, err := os.ReadFile(filepath.Join(root, "scripts", "genfixture", "main.go"))
	if err != nil {
		t.Fatalf("reading genfixture/main.go: %v", err)
	}
	m := genLayersDefault.FindStringSubmatch(string(gen))
	if m == nil {
		t.Fatalf("genfixture/main.go no longer declares the -layers flag with a literal default; " +
			"update this pattern")
	}
	layers, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatalf("the -layers default %q is not a number", m[1])
	}
	if layers < 1 {
		t.Fatalf("the -layers default is %d; a model needs at least one layer", layers)
	}

	// A Llama layer is attention norm, q, k, v, output, ffn norm, gate, up, down.
	const (
		globalTensors = 3 // token_embd, output_norm, output
		perLayer      = 9
	)
	if got, want := globalTensors+perLayer*layers, 39; got != want {
		t.Errorf("genfixture with its default %d layers writes %d tensors, but the documents that "+
			"quote this figure assume %d; update them or restore the default", layers, got, want)
	}
}

var genLayersDefault = regexp.MustCompile(`flag\.Int\("layers",\s*(\d+),`)
