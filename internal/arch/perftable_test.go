package arch

import (
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestPerformanceWorkerTableIsArithmeticallyConsistent recomputes the speed-up column in
// docs/performance.md.
//
// That document is explicit that its figures are indicative snapshots rather than a benchmark --
// they came from a shared machine, two runs of the same checkpoint disagreed on the shape of this
// very curve, and the section says so. So no test here compares the ms/token column against a
// measurement: that would redden on any host that is not this one, and a guard that reddens for
// reasons unrelated to the change under review gets skipped out of habit.
//
// What is guardable without a measurement is the arithmetic inside the table. The speed-up column
// is the first row's ms/token divided by each row's, and nothing checked it: the same document
// carries a paragraph explaining why 32 workers measured slower than 16, so a reader is invited to
// trust the two columns against each other. The size table in docs/architecture-review.md has the
// same check for the same reason, and it caught its own column drifting twice.
//
// The tolerance is the printed precision: three significant figures in the slowest row means the
// ratio can legitimately print 0.005 either way.
func TestPerformanceWorkerTableIsArithmeticallyConsistent(t *testing.T) {
	root := filepath.Join("..", "..")
	raw, err := os.ReadFile(filepath.Join(root, "docs", "performance.md"))
	if err != nil {
		t.Fatalf("reading performance.md: %v", err)
	}

	rows := workerTableRows(t, string(raw))
	if len(rows) < 5 {
		t.Fatalf("read %d rows from the worker table, too few to be the curve the document "+
			"describes", len(rows))
	}
	base := rows[0].msPerToken
	if base <= 0 {
		t.Fatalf("the first row's ms/token is %.2f; a base of zero makes every ratio infinite",
			base)
	}
	if rows[0].workers != 1 {
		t.Errorf("the table's baseline row is %d workers; the speed-up column is read against 1",
			rows[0].workers)
	}

	for _, r := range rows {
		want := base / r.msPerToken
		if math.Abs(want-r.speedup) > 0.02 {
			t.Errorf("%d workers: the table says %.2fx, %.2f/%.2f is %.2fx -- the speed-up "+
				"column is recomputed from the two figures beside it", r.workers, r.speedup,
				base, r.msPerToken, want)
		}
	}
}

// workerRow is one line of the worker table.
type workerRow struct {
	workers    int
	msPerToken float64
	speedup    float64
}

// workerTableRows parses the `--workers` table in docs/performance.md.
//
// Anchored on the header line rather than on position: the document has other tables with numeric
// cells, and the survey tables above use a different column count.
func workerTableRows(t *testing.T, doc string) []workerRow {
	t.Helper()
	var out []workerRow
	inTable := false
	for raw := range strings.SplitSeq(doc, "\n") {
		// The table is written inside a list item, so each row is indented by two spaces.
		line := strings.TrimLeft(raw, " ")
		if !strings.HasPrefix(line, "|") {
			if inTable {
				break
			}
			continue
		}
		if strings.Contains(line, "`--workers`") {
			inTable = true
			continue
		}
		if !inTable || strings.Contains(line, "---") {
			continue
		}
		m := workerRowPattern.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		out = append(out, workerRow{
			workers:    workerAtoi(t, m[1]),
			msPerToken: workerAtof(t, m[2]),
			speedup:    workerAtof(t, m[3]),
		})
	}
	return out
}

// workerRowPattern captures the three cells of one row: workers, ms/token, speed-up.
var workerRowPattern = regexp.MustCompile(
	`^\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)x\s*\|`)

func workerAtoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		t.Fatalf("%q is not an integer: %v", s, err)
	}
	return n
}

func workerAtof(t *testing.T, s string) float64 {
	t.Helper()
	f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		t.Fatalf("%q is not a number: %v", s, err)
	}
	return f
}
