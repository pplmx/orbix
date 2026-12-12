package cuda_test

import (
	"encoding/binary"
	"os"
	"strconv"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/f16"
	"github.com/pplmx/orbix/internal/gguf"
)

// openTestContext skips when there is no driver or device, and otherwise opens the device named
// by ORBIX_CUDA_DEVICE (default 0). The variable exists because an interactive host usually has
// one card busy with training or another agent; the dedicated CI host uses the default.
//
// The context's Close runs as a cleanup, and cleanups are LIFO, so a module registered after
// this one is unloaded before the context is destroyed.
func openTestContext(tb testing.TB) *cuda.Context {
	tb.Helper()
	if !cuda.Available() {
		tb.Skip("no CUDA driver or device available")
	}
	index := testDeviceIndex(tb)
	ctx, err := cuda.Open(index)
	if err != nil {
		tb.Fatalf("cuda.Open(%d): %v", index, err)
	}
	tb.Cleanup(func() {
		if err := ctx.Close(); err != nil {
			tb.Errorf("ctx.Close: %v", err)
		}
	})
	if got := ctx.DeviceIndex(); got != index {
		tb.Fatalf("DeviceIndex() = %d, want %d", got, index)
	}
	return ctx
}

func testDeviceIndex(tb testing.TB) int {
	tb.Helper()
	raw := os.Getenv("ORBIX_CUDA_DEVICE")
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		tb.Fatalf("ORBIX_CUDA_DEVICE=%q: want a non-negative integer", raw)
	}
	return n
}

// rowDotKernels loads the embedded PTX once and looks up both kernels.
func rowDotKernels(tb testing.TB, ctx *cuda.Context) map[gguf.QuantType]*cuda.Kernel {
	tb.Helper()
	module, err := ctx.LoadPTX(cuda.RowDotPTX())
	if err != nil {
		tb.Fatalf("LoadPTX(RowDotPTX()): %v", err)
	}
	tb.Cleanup(func() {
		if err := module.Close(); err != nil {
			tb.Errorf("module.Close: %v", err)
		}
	})
	kernels := make(map[gguf.QuantType]*cuda.Kernel, 2)
	for typ, name := range map[gguf.QuantType]string{
		gguf.Q4_0: cuda.Q4_0RowDotKernel,
		gguf.Q8_0: cuda.Q8_0RowDotKernel,
	} {
		kernel, err := module.Kernel(name)
		if err != nil {
			tb.Fatalf("module.Kernel(%q): %v", name, err)
		}
		kernels[typ] = kernel
	}
	return kernels
}

// encodeRows builds a deterministic synthetic matrix in typ's block layout. Every block gets a
// different finite binary16 scale, including one subnormal, because the two halves of the
// conversion have separate code paths in both implementations. The weight bytes are patterned
// so that a swapped nibble half, an off-by-one block stride or a signed/unsigned mix moves the
// result; a matrix of equal blocks would pass all three.
func encodeRows(typ gguf.QuantType, rows, cols int) []byte {
	const blockWeights = 32
	var blockBytes int
	switch typ {
	case gguf.Q4_0:
		blockBytes = 18
	case gguf.Q8_0:
		blockBytes = 34
	default:
		panic("encodeRows: unsupported type " + typ.String())
	}
	blocksPerRow := cols / blockWeights
	raw := make([]byte, rows*blocksPerRow*blockBytes)
	scales := []uint16{
		f16.FromFloat32(0.0078125), // 2^-7
		f16.FromFloat32(0.01),
		f16.FromFloat32(-0.0625), // a negative scale is legal and changes every sign
		f16.FromFloat32(0.5),
		f16.FromFloat32(1),
		f16.FromFloat32(0.0001),
		0x0003, // subnormal: 3 * 2^-24
		f16.FromFloat32(0.333),
	}
	for b := range rows * blocksPerRow {
		off := b * blockBytes
		binary.LittleEndian.PutUint16(raw[off:], scales[b%len(scales)])
		switch typ {
		case gguf.Q4_0:
			for j := range 16 {
				raw[off+2+j] = byte((b*37 + j*11 + 5) % 256)
			}
		case gguf.Q8_0:
			for j := range 32 {
				raw[off+2+j] = byte(int8((b*31+j*7)%127 - 63))
			}
		}
	}
	return raw
}

// testVector is the float32 vector both sides multiply by. It is deliberately not all
// positive and not dyadic, so a misread scale or a missing sign shows up.
func testVector(cols int) []float32 {
	v := make([]float32, cols)
	for i := range v {
		v[i] = float32(i%13-6) * 0.1
	}
	return v
}

// rowBytesFor is the encoded stride of one row.
func rowBytesFor(typ gguf.QuantType, cols int) int {
	switch typ {
	case gguf.Q4_0:
		return cols / 32 * 18
	case gguf.Q8_0:
		return cols / 32 * 34
	default:
		panic("rowBytesFor: unsupported type " + typ.String())
	}
}
