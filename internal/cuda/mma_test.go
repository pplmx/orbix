package cuda_test

import (
	_ "embed"
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

//go:embed kernels/mma.ptx
var int4MMAPTX []byte

// TestInt4MMATile checks the single-tile int4 tensor-core kernel against a CPU int32 reference.
// The kernel packs each lane's fragments from the PTX ISA row/column formulas; this test pins the
// two assumptions the ISA page leaves implicit: the nibble order inside a b32 and the element
// mapping under row.col.
func TestInt4MMATile(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(int4MMAPTX)
	if err != nil {
		t.Fatalf("LoadPTX(mma.ptx): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("orbix_int4_mma_tile")
	if err != nil {
		t.Fatalf("Kernel(orbix_int4_mma_tile): %v", err)
	}

	const rows, cols, n = 64, 128, 8
	a := make([]int8, rows*cols)
	for i := range a {
		a[i] = int8((i*37)%16 - 8)
	}
	aPacked := make([]byte, rows*(cols/2))
	for r := range rows {
		for c := range cols {
			nib := byte(a[r*cols+c]) & 0x0f
			room := r*(cols/2) + c/2
			if c&1 == 0 {
				aPacked[room] |= nib
			} else {
				aPacked[room] |= nib << 4
			}
		}
	}
	b := make([]int8, cols*n)
	for i := range b {
		b[i] = int8((i*53)%16 - 8)
	}
	want := make([]int32, rows*n)
	for r := range rows {
		for c := range n {
			var sum int32
			for k := range cols {
				sum += int32(a[r*cols+k]) * int32(b[k*n+c])
			}
			want[r*n+c] = sum
		}
	}

	aBuf, err := ctx.Upload(aPacked)
	if err != nil {
		t.Fatalf("upload A: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, aBuf) })
	bBuf, err := ctx.Upload(signedBytes(b))
	if err != nil {
		t.Fatalf("upload B: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, bBuf) })
	dBuf, err := ctx.Alloc(rows * n * 4)
	if err != nil {
		t.Fatalf("alloc D: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, dBuf) })

	aPtr, bPtr, dPtr := aBuf.Ptr(), bBuf.Ptr(), dBuf.Ptr()
	kcols := int32(cols)
	nrows := int32(rows)
	if err := kernel.Launch(cuda.Dim3{X: uint32(rows / 16), Y: 1, Z: 1}, cuda.Dim3{X: 32, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&aPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&dPtr),
			unsafe.Pointer(&kcols), unsafe.Pointer(&nrows)}); err != nil {
		t.Fatalf("launch: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, rows*n*4)
	if err := ctx.CopyFrom(dBuf, raw); err != nil {
		t.Fatalf("copy D: %v", err)
	}
	for i, w := range want {
		got := int32(binary.LittleEndian.Uint32(raw[i*4:]))
		if got != w {
			row, col := i/n, i%n
			t.Fatalf("D[%d,%d] = %d, want %d (max |D| %d)", row, col, got, w, maxAbs32(want))
		}
	}
}

func signedBytes(v []int8) []byte {
	out := make([]byte, len(v))
	for i, x := range v {
		out[i] = byte(x)
	}
	return out
}

func maxAbs32(v []int32) int32 {
	var m int32
	for _, x := range v {
		m = max(m, int32(math.Abs(float64(x))))
	}
	return m
}
