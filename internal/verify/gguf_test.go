package verify

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/gguftest"
)

// TestGGUFEveryTruncationIsAnErrorOrARecoverableOpen is invariant G1.
//
// Domain: every prefix length of one valid fixture file, from zero bytes to the whole
// file. For each prefix, Open must return either an error or a *File whose every
// advertised tensor either reads exactly the advertised byte count or reports an error
// before the caller reads. "Panics" and "returns a short tensor as success" are the two
// failures the untrusted-input boundary exists to prevent; the check is complete for
// this file, not for arbitrary GGUF bytes.
func TestGGUFEveryTruncationIsAnErrorOrARecoverableOpen(t *testing.T) {
	data, err := gguftest.Model{
		Layers: 1, Hidden: 4, Heads: 1, KVHeads: 1, FFN: 4, ContextLen: 8,
		Vocab:   []string{"<unk>", "<s>", "</s>", "a", "b", "c"},
		NoBytes: true,
	}.Bytes()
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	t.Logf("fixture is %d bytes", len(data))

	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")

	// The whole file must read every tensor exactly once and at the advertised length.
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write full fixture: %v", err)
	}
	full, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("Open(full): %v", err)
	}
	if len(full.TensorInfos) == 0 {
		t.Fatal("fixture advertises no tensors; the read check would pass without checking anything")
	}
	for _, ti := range full.TensorInfos {
		want, ok := ti.Bytes()
		if !ok {
			t.Fatalf("tensor %q: Bytes() rejected a type this build wrote", ti.Name)
		}
		got := readTensor(t, path, full, ti.Name)
		if int64(len(got)) != want {
			t.Fatalf("tensor %q: read %d bytes, advertised %d", ti.Name, len(got), want)
		}
	}

	opened := 0
	for cut := 0; cut <= len(data); cut++ {
		if err := os.WriteFile(path, data[:cut], 0o644); err != nil {
			t.Fatalf("cut %d: write: %v", cut, err)
		}
		f, err := gguf.Open(path)
		if err != nil {
			continue
		}
		opened++
		for _, ti := range f.TensorInfos {
			want, ok := ti.Bytes()
			if !ok {
				continue
			}
			rc, err := f.TensorData(path, ti.Name)
			if err != nil {
				// Refusing up front is the contract: no reader is handed a range
				// that does not fit the file.
				continue
			}
			b, rerr := io.ReadAll(rc)
			cerr := rc.Close()
			if rerr != nil || cerr != nil {
				continue
			}
			if int64(len(b)) != want {
				t.Fatalf("cut %d: tensor %q read %d bytes with no error, advertised %d",
					cut, ti.Name, len(b), want)
			}
		}
	}
	t.Logf("%d of %d truncations parsed as complete directories", opened, len(data)+1)
}

func readTensor(t *testing.T, path string, f *gguf.File, name string) []byte {
	t.Helper()
	rc, err := f.TensorData(path, name)
	if err != nil {
		t.Fatalf("TensorData(%q): %v", name, err)
	}
	defer rc.Close()
	b, err := io.ReadAll(rc)
	if err != nil {
		t.Fatalf("ReadAll(%q): %v", name, err)
	}
	return b
}

// TestGGUFMetadataClaimsAreBounded is the budget half of G1.
//
// Domain: the length claims in the table. A claim at or under the 64 MiB string limit
// reaches the file and fails with the missing bytes it actually has; a claim over the
// limit is refused before allocating, and the error names the claim and the limit. The
// last case is the decoded-size budget, which a 700000-element uint8 array exceeds even
// though its file is under a megabyte.
func TestGGUFMetadataClaimsAreBounded(t *testing.T) {
	const limit = 64 << 20
	claims := []struct {
		name    string
		claim   uint64
		refused bool
	}{
		{"one", 1, false},
		{"at-limit", limit, false},
		{"over-limit", limit + 1, true},
		{"far-over", 1 << 40, true},
		{"huge", 1 << 63, true},
	}
	for _, tc := range claims {
		t.Run(tc.name, func(t *testing.T) {
			path := writeSynthetic(t, stringMetadataClaim(tc.claim))
			_, err := gguf.Open(path)
			if err == nil {
				t.Fatalf("a claim of %d bytes with no payload was accepted", tc.claim)
			}
			msg := err.Error()
			if tc.refused {
				if !strings.Contains(msg, "refusing to allocate") {
					t.Fatalf("error %q is not the allocation refusal", msg)
				}
				if !strings.Contains(msg, "67108864") || !strings.Contains(msg, strconv.FormatUint(tc.claim, 10)) {
					t.Fatalf("error %q does not name the claim and the limit", msg)
				}
				return
			}
			if strings.Contains(msg, "refusing to allocate") {
				t.Fatalf("a claim within the limit was refused before reading: %v", err)
			}
		})
	}

	t.Run("empty", func(t *testing.T) {
		path := writeSynthetic(t, stringMetadataClaim(0))
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatalf("an empty string claim was refused: %v", err)
		}
		v, ok := f.Lookup("k")
		if !ok || v.Str != "" {
			t.Fatalf("Lookup(k) = %+v, %v; want the empty string", v, ok)
		}
	})

	t.Run("array-count", func(t *testing.T) {
		path := writeSynthetic(t, arrayHeader(uint32(gguf.TypeUint8), 1<<40))
		if _, err := gguf.Open(path); err == nil || !strings.Contains(err.Error(), "too large") {
			t.Fatalf("array claim: err = %v, want the element-count refusal", err)
		}
	})

	t.Run("decoded-budget", func(t *testing.T) {
		const count = 700_000 // 700000 * sizeof(Value) > 64 MiB
		path := writeSynthetic(t, uint8Array(count))
		_, err := gguf.Open(path)
		if err == nil {
			t.Fatal("a 700000-element uint8 array was accepted")
		}
		msg := err.Error()
		for _, want := range []string{"700000", "67108864", "at element"} {
			if !strings.Contains(msg, want) {
				t.Fatalf("error %q does not contain %q", msg, want)
			}
		}
	})
}

// writeSynthetic prepends gguf.Magic and one metadata entry whose value bytes are body.
func writeSynthetic(t *testing.T, body []byte) string {
	t.Helper()
	var b bytes.Buffer
	b.WriteString(gguf.Magic)
	writeU32(&b, gguf.Version)
	writeU64(&b, 0) // tensor count
	writeU64(&b, 1) // metadata count
	writeU64(&b, 1) // key length
	b.WriteByte('k')
	b.Write(body)
	path := filepath.Join(t.TempDir(), "synthetic.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	return path
}

// stringMetadataClaim is a metadata value of type string with the given byte-length claim
// and no bytes after it.
func stringMetadataClaim(n uint64) []byte {
	var b bytes.Buffer
	writeU32(&b, uint32(gguf.TypeString))
	writeU64(&b, n)
	return b.Bytes()
}

func arrayHeader(elem uint32, count uint64) []byte {
	var b bytes.Buffer
	writeU32(&b, uint32(gguf.TypeArray))
	writeU32(&b, elem)
	writeU64(&b, count)
	return b.Bytes()
}

func uint8Array(count uint64) []byte {
	b := bytes.NewBuffer(arrayHeader(uint32(gguf.TypeUint8), count))
	b.Write(make([]byte, int(count)))
	return b.Bytes()
}

func writeU32(b *bytes.Buffer, v uint32) {
	_ = binary.Write(b, binary.LittleEndian, v)
}

func writeU64(b *bytes.Buffer, v uint64) {
	_ = binary.Write(b, binary.LittleEndian, v)
}
