package arch

import (
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"testing"
)

// TestArchitectureReviewObservationsMatchTheTable checks the three numbered observations that
// follow the size table.
//
// Those three paragraphs repeat figures the table above them already states -- tokenize plus chat
// against kernel, the three highest and two lowest test/code ratios, the top-level function count
// in cmd/orbix -- and none of them was guarded. Measured 2026-11-29, every one had drifted:
//
//	observation 1   "合计 8170 行，是 kernel（705 行）的 11.6 倍"   actual 8603, 718, 12.0
//	observation 2   quant 4.14, engine 2.93, kernel 2.86          actual 4.48, 3.09, 2.96
//	                tokenize 1.46, chat 1.60, gguftest 0.46        actual 1.49, 1.58, 0.54
//	observation 3   "100 个顶层函数"                              actual 84
//
// The third is the one worth noticing: it was wrong by 16, which is not a rounding drift but a
// number that was never recomputed. A reader sizing the CLI from that sentence would conclude the
// command layer is a fifth larger than it is.
//
// This is the same figure the size table states, so the guard reads the table's own source --
// `go run ./scripts/count.go` -- rather than restating the numbers. The two are then one
// computation applied twice, which is what keeps a rewrite of either side from agreeing with
// itself.
//
// Only what the tool reports is compared. The prose around the figures -- why tokenize and chat
// are the low ratios, what the CLI's other functions do -- is a judgement and stays unguarded.
func TestArchitectureReviewObservationsMatchTheTable(t *testing.T) {
	root := filepath.Clean(filepath.Join("..", ".."))
	doc, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	counts := countGoOutput(t, root)
	for _, pkg := range []string{"tokenize", "chat", "kernel", "quant", "engine", "gguftest", "orbix"} {
		if _, ok := counts[pkg]; !ok {
			t.Fatalf("count.go reports nothing for %q; the guard would compare against a zero", pkg)
		}
	}

	t.Run("observation 1: the token and prompt weight", func(t *testing.T) {
		m := observationOne.FindStringSubmatch(string(doc))
		if m == nil {
			t.Fatalf("the first observation no longer states the tokenize+chat total, the kernel " +
				"line count and the ratio in the form this test reads; restore that shape or " +
				"update the pattern")
		}
		total := counts["tokenize"].lines + counts["chat"].lines
		kernel := counts["kernel"].lines
		if got := archAtoi(t, m[1]); got != total {
			t.Errorf("the observation says tokenize+chat is %d lines; count.go gives %d", got, total)
		}
		if got := archAtoi(t, m[2]); got != kernel {
			t.Errorf("the observation says kernel is %d lines; count.go gives %d", got, kernel)
		}
		// One decimal place, compared as the printed string would read.
		if got, want := m[3], strconv.FormatFloat(float64(total)/float64(kernel), 'f', 1, 64); got != want {
			t.Errorf("the observation says the ratio is %sx; %d/%d is %s", got, total, kernel, want)
		}
	})

	t.Run("observation 2: the test/code ratios", func(t *testing.T) {
		m := observationTwo.FindStringSubmatch(string(doc))
		if m == nil {
			t.Fatalf("the second observation no longer names three high and three low ratios in " +
				"the form this test reads; restore that shape or update the pattern")
		}
		// Each pair is a package name and the ratio the sentence prints for it.
		// The pattern captures a name and a number alternately, so the ratio for the package
		// named in group i is group i+1. Group 0 is the whole match.
		pairs := []struct{ pkg, printed string }{
			{"quant", m[2]}, {"kernel", m[4]}, {"engine", m[6]},
			{"tokenize", m[8]}, {"chat", m[10]}, {"gguftest", m[12]},
		}
		for _, p := range pairs {
			// The ratios this sentence quotes are test lines over code lines, which is the
			// table's own last column; count.go does not print it, so it is computed from the
			// two counts count.go does give and the test line count measured here.
			testLines := packageTestLines(t, filepath.Join(root, "internal", p.pkg))
			// cmd/orbix is not under internal/, which is why it is not one of these six.
			if p.pkg == "orbix" {
				testLines = packageTestLines(t, filepath.Join(root, "cmd", "orbix"))
			}
			want := math.Round(float64(testLines)/float64(counts[p.pkg].lines)*100) / 100
			if got, err := strconv.ParseFloat(p.printed, 64); err != nil || math.Abs(got-want) > 0.006 {
				t.Errorf("%s's ratio in the observation is %q; %d test lines over %d code lines is "+
					"%.2f", p.pkg, p.printed, testLines, counts[p.pkg].lines, want)
			}
		}

		// The same sentence explains tokenize's low ratio by calling pre.go "34 个预分词族的表
		// 驱动实现". That figure is a code fact and was unguarded -- `just check-guard` turned it
		// to 35 and this test stayed green. The review's own audit section records it as
		// "measured: 34 cases, correct", which is a one-time reading, not a guard.
		families := countPreFamilies(t, root)
		if m := preFamilyCount.FindStringSubmatch(string(doc)); m == nil {
			t.Errorf("the second observation no longer states pre.go's family count; update this " +
				"pattern or restore the sentence")
		} else if got := archAtoi(t, m[1]); got != families {
			t.Errorf("the observation says pre.go implements %d pre-tokenizer families; the "+
				"preType constants declare %d", got, families)
		}
	})

	t.Run("observation 3: the CLI's top-level functions", func(t *testing.T) {
		m := observationThree.FindStringSubmatch(string(doc))
		if m == nil {
			t.Fatalf("the third observation no longer states the CLI's top-level function count " +
				"in the form this test reads; restore that shape or update the pattern")
		}
		if got, want := archAtoi(t, m[1]), counts["orbix"].top; got != want {
			t.Errorf("the observation says cmd/orbix has %d top-level functions; count.go gives %d",
				got, want)
		}
		if got, want := archAtoi(t, m[2]), 8; got != want {
			t.Errorf("the observation says %d commands are entry points; the dispatch has %d",
				got, want)
		}
	})
}

// countPreFamilies counts the pre-tokenizer families the package declares.
//
// From the preType constant block rather than from preFamilyOf's cases: preNone is not a family
// and has no case, so counting cases and counting families happen to agree today but measure
// different things. The constants are what the package says it knows; TestKnownPreNamesAllReachAFamily
// in internal/tokenize is what keeps the switch in step with the names files actually use.
func countPreFamilies(t *testing.T, root string) int {
	t.Helper()
	src, err := os.ReadFile(filepath.Join(root, "internal", "tokenize", "tokenize.go"))
	if err != nil {
		t.Fatalf("reading tokenize.go: %v", err)
	}
	block := preTypeBlock.FindStringSubmatch(string(src))
	if block == nil {
		t.Fatal("could not find the preType constant block in tokenize.go; its shape changed")
	}
	n := len(preTypeConstant.FindAllString(block[1], -1))
	if n < 10 {
		t.Fatalf("counted %d preType constants, too few to be the family list", n)
	}
	return n
}

// preTypeBlock captures the constant block that starts at preNone, and preTypeConstant one entry
// in it. preNone itself is the iota seed rather than a family name, so it is not matched.
var (
	preTypeBlock    = regexp.MustCompile(`(?s)const \(\s*\n\tpreNone preType = iota(.*?)\n\)`)
	preTypeConstant = regexp.MustCompile(`(?m)^\t(pre[A-Z][A-Za-z0-9]*)$`)
)

// observationOne captures tokenize+chat's total, kernel's line count and their ratio.
var observationOne = regexp.MustCompile(
	`\x60tokenize\x60 \+ \x60chat\x60 合计 (\d+) 行，是 \x60kernel\x60（(\d+) 行）的 ([\d.]+) 倍`)

// observationTwo captures the three high and three low ratios, with the package names.
var observationTwo = regexp.MustCompile(
	`\x60(quant)\x60（([\d.]+)）、\x60(kernel)\x60（([\d.]+)）、\x60(engine)\x60（([\d.]+)）最高` +
		`[\s\S]*?\x60(tokenize)\x60（([\d.]+)）与 \x60(chat)\x60（([\d.]+)）最低` +
		`[\s\S]*?\x60(gguftest)\x60（([\d.]+)）`)

// observationThree captures the top-level function count and the command count.
var observationThree = regexp.MustCompile(
	`\x60cmd/orbix\x60 的 (\d+) 个顶层函数里只有 (\d+) 个是命令入口`)

// preFamilyCount captures the family count the second observation states for pre.go.
var preFamilyCount = regexp.MustCompile(`\x60pre\.go\x60 是 (\d+) 个预分词族`)
