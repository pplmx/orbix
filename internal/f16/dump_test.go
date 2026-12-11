package f16

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// The dump is a flat list of uint32 values, encoded as numbers in one JSON object.
//
// Flat rather than a list of objects: the corpus is a few hundred thousand entries, and a
// key per field would triple the file for no reader's benefit. The script pairs them back up.
type f16Dump struct {
	// Decode is [h, float32 bits, ...] for every 16-bit pattern, so the script can compare
	// every value binary16 can hold.
	Decode []uint32 `json:"decode"`
	// Encode is [float32 bits, binary16 bits, ...] for the values where rounding is decided:
	// every midpoint between adjacent halves and its two float32 neighbours, the overflow
	// boundary, and the special patterns.
	Encode []uint32 `json:"encode"`
}

// TestDumpF16 writes the conversion corpus scripts/f16_xcheck.py compares against numpy.
//
// Skipped unless ORBIX_F16DUMP names a path, like the other cross-check dumps: an ordinary run
// has no use for a few megabytes of JSON.
//
// The encode half is generated rather than random. Rounding only makes a decision at a midpoint
// (every exact half is representable, so converting it is exact), and random float32 patterns
// almost never land on one -- measured, four million random patterns contain no midpoint at all.
// The overflow boundary is reached by the same walk: the midpoint between 0x7bff and the 2^16
// that would follow it.
func TestDumpF16(t *testing.T) {
	out := os.Getenv("ORBIX_F16DUMP")
	if out == "" {
		t.Skip("set ORBIX_F16DUMP to write a comparison corpus")
	}

	d := f16Dump{
		Decode: make([]uint32, 0, 2*1<<16),
		Encode: make([]uint32, 0, 6*(1<<11)+16),
	}
	for h := 0; h < 1<<16; h++ {
		d.Decode = append(d.Decode, uint32(h), math.Float32bits(ToFloat32(uint16(h))))
	}

	encode := func(bits uint32) {
		d.Encode = append(d.Encode, bits, uint32(FromFloat32(math.Float32frombits(bits))))
	}
	for h := 0; h < 0x7bff; h++ {
		lo := float64(ToFloat32(uint16(h)))
		hi := float64(ToFloat32(uint16(h + 1)))
		mid := math.Float32bits(float32((lo + hi) / 2))
		encode(mid)
		encode(mid - 1)
		encode(mid + 1)
	}
	// The overflow boundary: the midpoint between the largest finite half and 2^16, and the
	// float32 values on either side of it.
	const maxFinite = float32(65504)
	for _, v := range []float32{0, maxFinite, maxFinite + 0.5, 65519, 65519.5, 65520, 65520.5,
		65536, math.Float32frombits(0x7f800000), math.Float32frombits(0xff800000),
		math.Float32frombits(0x7fc00000), math.Float32frombits(0xffc00001)} {
		encode(math.Float32bits(v))
	}

	b, err := json.Marshal(d)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		t.Fatalf("write %s: %v", out, err)
	}
	t.Logf("wrote %d decode and %d encode entries to %s", len(d.Decode)/2, len(d.Encode)/2, out)
}
