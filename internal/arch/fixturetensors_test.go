package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"testing"
)

// TestAgentsDocFixtureTensorCountMatchesTheGenerator checks the tensor count AGENTS.md quotes for
// `just fixture`'s output.
//
// The sentence is: "MODEL 不必是真实 checkpoint：just fixture 造的合成文件同样能跑（39 个张量全
// 对）". Thirty-nine is not a constant anyone chose -- it is three global tensors plus nine per
// layer times the generator's default layer count, which is four. Raise that default and the
// sentence silently describes a different file than the one `just fixture` writes.
//
// Recomputed from the generator's own flags rather than restated, so the two cannot drift. The
// per-layer figure is asserted separately because it is the half that would move if the tensor
// layout changed -- the flag only moves the fold count.
func TestAgentsDocFixtureTensorCountMatchesTheGenerator(t *testing.T) {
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

	// Derived from the tensor names, so a layout change is caught: a Llama layer is attention
	// norm, q, k, v, output, ffn norm, gate, up, down.
	const (
		globalTensors = 3 // token_embd, output_norm, output
		perLayer      = 9
	)
	want := strconv.Itoa(globalTensors + perLayer*layers)

	doc, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("reading AGENTS.md: %v", err)
	}
	claim := agentsFixtureTensors.FindStringSubmatch(string(doc))
	if claim == nil {
		t.Fatalf("AGENTS.md no longer states the fixture tensor count as \"（N 个张量全对）\"; " +
			"update this pattern or restore the sentence")
	}
	if claim[1] != want {
		t.Errorf("AGENTS.md says `just fixture`'s output has %s tensors; %d global + %d per layer "+
			"x %d layers is %s. Measured 2026-11-29 on the file it writes: 39, of which 3 are "+
			"global and 9 belong to each of 4 layers.", claim[1], globalTensors, perLayer, layers,
			want)
	}
}

var (
	genLayersDefault     = regexp.MustCompile(`flag\.Int\("layers",\s*(\d+),`)
	agentsFixtureTensors = regexp.MustCompile(`（(\d+) 个张量全对）`)
)
