package arch

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// TestSizeTableCoversEveryPackage is the other direction of the size guard.
//
// TestArchitectureReviewSizeTableMatchesTheCode walks the table's rows and checks each against
// count.go, so a row can never be wrong -- but a package with no row is invisible to it, and the
// table's own claim is that it accounts for the whole engine ("合计 13 行"). Adding internal/foo
// and forgetting the row would leave the guard green while the total quietly excluded it.
//
// This reads the packages count.go found and requires a row for each. scripts/ is exempt: it is
// developer tooling (count.go, genfixture.go and the Python cross-checks), not a layer of the
// engine, and the column headers say the table measures the engine.
func TestSizeTableCoversEveryPackage(t *testing.T) {
	root := "../.."
	doc, err := os.ReadFile(filepath.Join(root, "docs", "architecture-review.md"))
	if err != nil {
		t.Fatalf("read architecture-review.md: %v", err)
	}
	rows := sizeTableRows(t, string(doc))
	// The last path element is the name count.go reports for a package.
	covered := map[string]bool{}
	for _, r := range rows {
		name := r.pkg
		if i := strings.LastIndex(name, "/"); i >= 0 {
			name = name[i+1:]
		}
		covered[name] = true
	}

	counts := countGoOutput(t, root)
	if len(counts) < 10 {
		t.Fatalf("count.go reported %d packages, too few; the counter's output changed", len(counts))
	}

	var missing []string
	for pkg := range counts {
		if pkg == "scripts" || covered[pkg] {
			continue
		}
		missing = append(missing, pkg)
	}
	sort.Strings(missing)
	for _, pkg := range missing {
		t.Errorf("count.go measures %q but the size table has no row for it; add one, or the "+
			"table's total is not the whole engine", pkg)
	}
}
