package arch

import (
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestConfigurationMemoryTableIsArithmeticallyConsistent reads the peak-RSS table in
// docs/configuration.md and checks it against itself.
//
// The table's numbers are snapshots -- resident memory moves with the allocator, the host and the
// request -- so there is deliberately no guard fixing them to a measurement. What is not a
// snapshot is the arithmetic between the columns: File x is peak divided by file size, and four
// bytes times Parameters is the weights figure the surrounding prose argues from. A row whose
// parameter count was edited without the other cells moves neither number alone, which is how the
// Qwen row carried 630 M against a prose paragraph that says 494 M -- the prose was right, the
// table was not, and nothing read either.
func TestConfigurationMemoryTableIsArithmeticallyConsistent(t *testing.T) {
	body, err := os.ReadFile("../../docs/configuration.md")
	if err != nil {
		t.Fatalf("read docs/configuration.md: %v", err)
	}
	rows := memoryTableRows(string(body))
	// Four rows measured; a rewrite that drops or renames the table should fail here rather than
	// silently compare nothing.
	if len(rows) < 4 {
		t.Fatalf("parsed %d rows from the peak-RSS table, want at least 4; the table was "+
			"rewritten and this check no longer reads it", len(rows))
	}
	for _, r := range rows {
		peakMiB := gibToMiB(t, r.peak, r.name)
		want := peakMiB / r.fileMiB
		if diff := want - r.fileX; diff > 0.15 || diff < -0.15 {
			t.Errorf("%s: File x is %.1f but peak/file is %.0f/%.0f = %.2f",
				r.name, r.fileX, peakMiB, r.fileMiB, want)
		}
		// The columns only have to agree with each other, which does not catch a wrong parameter
		// count that brought its neighbours with it -- restoring "630 M / 3.0 GiB / 4.8" passes
		// every check above, because that row was internally consistent too. What catches it is
		// the one place the engine printed the count: docs/models.md records
		// "params 494032768" from the same checkpoint family, and the table row has to match it.
		if strings.HasPrefix(r.name, "Qwen2.5-0.5B") {
			// measuredQwenParams used to signal "could not read it" with a bool the caller
			// silently skipped on, so a rename in models.md would have turned this half of the
			// guard off while it stayed green -- the failure mode AGENTS.md records six times.
			// It fails now.
			m := measuredQwenParams(t)
			if diff := r.params - m; diff > m*0.02 || diff < -m*0.02 {
				t.Errorf("%s: the table says %g parameters but docs/models.md records %d from "+
					"`orbix run --stats`; the table is the copy that moved", r.name, r.params, int64(m))
			}
		}
		// 32 bits per weight widens to 32 bits; a file cannot carry more than that, and Q8_0 at
		// 10.9 already needs a tenth of its parameters to be F32. Anything above 32 means the
		// parameter count is too small for the file.
		bpw := r.fileMiB * 8 * (1 << 20) / r.params
		if bpw > 32 {
			t.Errorf("%s: %.1f bits per weight over the whole file, which is more than the 32 "+
				"an F32 tensor costs; the parameter count %g is too small for a %v file",
				r.name, bpw, r.params, r.fileMiB)
		}
	}
}

type memoryRow struct {
	name    string
	fileMiB float64
	params  float64
	peak    string
	fileX   float64
}

var memoryTableRow = regexp.MustCompile(
	`^\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*MiB\s*\|\s*([0-9.]+)\s*([MB])\s*\|\s*([0-9.]+)\s*(MiB|GiB)\s*\|\s*([0-9.]+)\s*\|`)

// memoryTableRows parses the peak-RSS table, which is the only table whose columns are
// file size, parameter count, peak and a ratio in that order.
func memoryTableRows(doc string) []memoryRow {
	var out []memoryRow
	for _, line := range strings.Split(doc, "\n") {
		m := memoryTableRow.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		params, err := strconv.ParseFloat(m[3], 64)
		if err != nil {
			continue
		}
		switch m[4] {
		case "B":
			params *= 1e9
		case "M":
			params *= 1e6
		}
		fileX, err := strconv.ParseFloat(m[7], 64)
		if err != nil {
			continue
		}
		fileMiB, _ := strconv.ParseFloat(m[2], 64)
		out = append(out, memoryRow{
			name:    strings.TrimSpace(m[1]),
			fileMiB: fileMiB,
			params:  params,
			peak:    m[5] + " " + m[6],
			fileX:   fileX,
		})
	}
	return out
}

func gibToMiB(t *testing.T, peak, name string) float64 {
	t.Helper()
	parts := strings.Fields(peak)
	v, err := strconv.ParseFloat(parts[0], 64)
	if err != nil {
		t.Fatalf("%s: parse peak %q: %v", name, peak, err)
	}
	if parts[1] == "GiB" {
		v *= 1024
	}
	return v
}

// measuredQwenParams reads the parameter count docs/models.md records from an orbix run, which is
// the only figure in either document that a tool produced rather than a person typing.
func measuredQwenParams(t *testing.T) float64 {
	t.Helper()
	body, err := os.ReadFile("../../docs/models.md")
	if err != nil {
		t.Fatalf("reading docs/models.md: %v", err)
	}
	// Every occurrence has to agree. models.md states the figure twice -- once in the quoted
	// `orbix run --stats` line and once in the sentence that reconciles it against the
	// safetensors header -- and taking only the first match let the second drift unwatched.
	// Measured: changing the sentence's copy to 494032769 left this test green.
	all := measuredParams.FindAllSubmatch(body, -1)
	if len(all) < 2 {
		t.Fatalf("docs/models.md records a `params <n>` figure %d time(s); this test expects it "+
			"both in the quoted run line and in the sentence that reconciles it, so one of the "+
			"two was renamed", len(all))
	}
	v, err := strconv.ParseFloat(string(all[0][1]), 64)
	if err != nil {
		t.Fatalf("parsing the parameter count %q from docs/models.md: %v", all[0][1], err)
	}
	for _, m := range all[1:] {
		other, err := strconv.ParseFloat(string(m[1]), 64)
		if err != nil {
			t.Fatalf("parsing the parameter count %q from docs/models.md: %v", m[1], err)
		}
		if other != v {
			t.Errorf("docs/models.md states the parameter count twice and the copies disagree: "+
				"%g and %g", v, other)
		}
	}
	return v
}

var measuredParams = regexp.MustCompile(`params (\d{6,})`)
