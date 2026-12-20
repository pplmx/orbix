package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

// Record is one completed experiment run. Records are immutable: a run writes one JSON file and
// logs beside it, and nothing edits them afterwards, so a later compare always sees the evidence
// the run produced.
type Record struct {
	ID          string      `json:"id"`
	CreatedAt   string      `json:"created_at"`
	Kind        string      `json:"kind"`
	Label       string      `json:"label"`
	Hypothesis  string      `json:"hypothesis,omitempty"`
	Notes       string      `json:"notes,omitempty"`
	Tags        []string    `json:"tags,omitempty"`
	Command     []string    `json:"command"`
	Cwd         string      `json:"cwd"`
	DurationMs  int64       `json:"duration_ms"`
	ExitCode    int         `json:"exit_code"`
	TimedOut    bool        `json:"timed_out,omitempty"`
	Environment Environment `json:"environment"`
	Tests       TestStats   `json:"tests"`
	Metrics     []Metric    `json:"metrics,omitempty"`
	StdoutLog   string      `json:"stdout_log"`
	StderrLog   string      `json:"stderr_log"`
	OutputTail  string      `json:"output_tail,omitempty"`
}

// Ledger is a directory of record files plus their logs:
//
//	<ledger>/records/<id>.json
//	<ledger>/records/<id>.stdout.log
//	<ledger>/records/<id>.stderr.log
type Ledger struct {
	Dir string
}

func openLedger(dir string) (*Ledger, error) {
	abs, err := AbsLedger(dir)
	if err != nil {
		return nil, err
	}
	return &Ledger{Dir: abs}, nil
}

func (l *Ledger) recordsDir() string {
	return filepath.Join(l.Dir, "records")
}

func (l *Ledger) recordPath(id string) string {
	return filepath.Join(l.recordsDir(), id+".json")
}

var idUnsafe = regexp.MustCompile(`[^a-z0-9]+`)

// NewRecordID builds a sortable, filesystem-safe id from the UTC time and the label. A suffix is
// added when a run in the same second already exists so two experiments never overwrite one
// another.
func (l *Ledger) NewRecordID(label string, now time.Time) string {
	slug := strings.Trim(idUnsafe.ReplaceAllString(strings.ToLower(label), "-"), "-")
	if slug == "" {
		slug = "run"
	}
	if len(slug) > 48 {
		slug = slug[:48]
	}
	base := now.UTC().Format("20060102-150405") + "-" + slug
	id := base
	for i := 2; ; i++ {
		if _, err := os.Stat(l.recordPath(id)); errors.Is(err, os.ErrNotExist) {
			return id
		}
		id = fmt.Sprintf("%s-%d", base, i)
	}
}

// validRecordID reports whether id is a plain file name inside the records directory. Path
// separators and dot segments are rejected so a caller cannot read or write outside the ledger.
func validRecordID(id string) bool {
	return id != "" && !strings.ContainsAny(id, `/\`) && id != "." && id != ".."
}

// Save writes the record JSON atomically via a temp file in the same directory. An existing
// record is never overwritten: records are the ledger's immutable evidence, so a duplicate id is
// an error rather than a silent replacement.
func (l *Ledger) Save(rec Record) error {
	if !validRecordID(rec.ID) {
		return fmt.Errorf("rsi: invalid record id %q", rec.ID)
	}
	if err := ensureDir(l.recordsDir()); err != nil {
		return err
	}
	if _, err := os.Stat(l.recordPath(rec.ID)); err == nil {
		return fmt.Errorf("rsi: record %s already exists", rec.ID)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("rsi: check record %s: %w", rec.ID, err)
	}
	data, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return fmt.Errorf("rsi: marshal record %s: %w", rec.ID, err)
	}
	data = append(data, '\n')
	tmp, err := os.CreateTemp(l.recordsDir(), ".record-*.tmp")
	if err != nil {
		return fmt.Errorf("rsi: write record %s: %w", rec.ID, err)
	}
	tmpName := tmp.Name()
	defer func() { _ = os.Remove(tmpName) }()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("rsi: write record %s: %w", rec.ID, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("rsi: close record %s: %w", rec.ID, err)
	}
	if err := os.Rename(tmpName, l.recordPath(rec.ID)); err != nil {
		return fmt.Errorf("rsi: save record %s: %w", rec.ID, err)
	}
	return nil
}

// Load reads one record by id. The id must be a file name in the records directory; path
// separators are rejected so a caller cannot read outside the ledger.
func (l *Ledger) Load(id string) (Record, error) {
	if !validRecordID(id) {
		return Record{}, fmt.Errorf("rsi: invalid record id %q", id)
	}
	data, err := os.ReadFile(l.recordPath(id))
	if err != nil {
		return Record{}, fmt.Errorf("rsi: load record %s: %w", id, err)
	}
	var rec Record
	if err := json.Unmarshal(data, &rec); err != nil {
		return Record{}, fmt.Errorf("rsi: parse record %s: %w", id, err)
	}
	return rec, nil
}

// List returns every record sorted by creation time, newest last. A malformed record is reported
// with its file name instead of silently disappearing from the list.
func (l *Ledger) List() ([]Record, error) {
	entries, err := os.ReadDir(l.recordsDir())
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("rsi: list ledger %s: %w", l.Dir, err)
	}
	var out []Record
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		id := strings.TrimSuffix(e.Name(), ".json")
		rec, err := l.Load(id)
		if err != nil {
			return nil, err
		}
		out = append(out, rec)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].CreatedAt != out[j].CreatedAt {
			return out[i].CreatedAt < out[j].CreatedAt
		}
		return out[i].ID < out[j].ID
	})
	return out, nil
}

// Find returns records whose searchable text contains every term of the query (case-insensitive).
// Terms are ANDed: "tp8 nccl" narrows to runs that mention both, which is what a reader looking
// for a prior experiment usually wants.
func (l *Ledger) Find(query string) ([]Record, error) {
	all, err := l.List()
	if err != nil {
		return nil, err
	}
	terms := strings.Fields(strings.ToLower(query))
	if len(terms) == 0 {
		return all, nil
	}
	var hits []Record
	for _, rec := range all {
		hay := searchableText(rec)
		ok := true
		for _, t := range terms {
			if !strings.Contains(hay, t) {
				ok = false
				break
			}
		}
		if ok {
			hits = append(hits, rec)
		}
	}
	return hits, nil
}

func searchableText(rec Record) string {
	var b strings.Builder
	b.WriteString(rec.ID)
	b.WriteByte('\n')
	b.WriteString(rec.Label)
	b.WriteByte('\n')
	b.WriteString(rec.Kind)
	b.WriteByte('\n')
	b.WriteString(rec.Hypothesis)
	b.WriteByte('\n')
	b.WriteString(rec.Notes)
	b.WriteByte('\n')
	b.WriteString(strings.Join(rec.Tags, " "))
	b.WriteByte('\n')
	b.WriteString(strings.Join(rec.Command, " "))
	b.WriteByte('\n')
	for _, m := range rec.Metrics {
		b.WriteString(m.Key)
		b.WriteByte('\n')
	}
	for _, name := range rec.Tests.PassedNames {
		b.WriteString(name)
		b.WriteByte('\n')
	}
	for _, name := range rec.Tests.FailedNames {
		b.WriteString(name)
		b.WriteByte('\n')
	}
	for _, name := range rec.Tests.SkippedNames {
		b.WriteString(name)
		b.WriteByte('\n')
	}
	return strings.ToLower(b.String())
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
