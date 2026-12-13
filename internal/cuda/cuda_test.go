package cuda_test

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
)

// TestDevicesAndDriverVersion checks the metadata gpu-info prints. It asserts the shape of the
// report rather than a product name: this must pass on any CUDA host, and the CI machine's card
// is not a property of the binding.
func TestDevicesAndDriverVersion(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	version, err := cuda.DriverVersion()
	if err != nil {
		t.Fatalf("DriverVersion: %v", err)
	}
	if version <= 0 {
		t.Fatalf("DriverVersion = %d, want a positive encoded version (13020 means 13.2)", version)
	}
	devices, err := cuda.Devices()
	if err != nil {
		t.Fatalf("Devices: %v", err)
	}
	if len(devices) == 0 {
		t.Fatal("Devices returned no devices, but Available reported one")
	}
	for i, d := range devices {
		if d.Index() != i {
			t.Errorf("device %d: Index() = %d", i, d.Index())
		}
		if d.Name() == "" {
			t.Errorf("device %d: empty name", i)
		}
		if d.TotalMem() == 0 {
			t.Errorf("device %d: TotalMem = 0", i)
		}
		major, minor := d.ComputeCapability()
		if major <= 0 {
			t.Errorf("device %d: compute capability %d.%d", i, major, minor)
		}
	}
	// Enumerating twice must describe the same devices: a second pass that reuses a static
	// buffer would show the last name for every card.
	again, err := cuda.Devices()
	if err != nil {
		t.Fatalf("Devices (second call): %v", err)
	}
	for i := range devices {
		if devices[i].Name() != again[i].Name() || devices[i].TotalMem() != again[i].TotalMem() {
			t.Errorf("device %d differs between enumerations: %+v vs %+v", i, devices[i], again[i])
		}
	}
}

func TestOpenRejectsInvalidDevice(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device available")
	}
	devices, err := cuda.Devices()
	if err != nil {
		t.Fatalf("Devices: %v", err)
	}
	index := len(devices) + 6
	ctx, err := cuda.Open(index)
	if ctx != nil {
		_ = ctx.Close()
		t.Fatal("Open accepted a device index past the enumeration")
	}
	if err == nil {
		t.Fatal("Open invalid device returned nil error")
	}
	var driverErr *cuda.DriverError
	if !errors.As(err, &driverErr) {
		t.Fatalf("Open invalid device error = %v, want a *cuda.DriverError", err)
	}
	if driverErr.Code != cuda.ResultInvalidDevice {
		t.Errorf("driver code = %v, want %v: %v", driverErr.Code, cuda.ResultInvalidDevice, err)
	}
	// The message has to name the device: "invalid device" without the ordinal sends a reader
	// to the wrong one on a host with eight.
	if !strings.Contains(err.Error(), fmt.Sprintf("%d", index)) {
		t.Errorf("error does not name device %d: %v", index, err)
	}
	if !strings.Contains(err.Error(), "CUDA_ERROR_INVALID_DEVICE") {
		t.Errorf("error does not carry the CUresult name: %v", err)
	}
}

func TestContextCloseIsIdempotentAndDropsTheContext(t *testing.T) {
	ctx := openTestContext(t)
	if err := ctx.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := ctx.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	// The driver has no current context now, so a call that needs one must report that rather
	// than panic or silently succeed.
	if err := ctx.Sync(); err == nil {
		t.Fatal("Sync after Close succeeded, want a driver error")
	}
	module, err := ctx.LoadPTX(cuda.RowDotPTX())
	if err == nil {
		_ = module.Close()
		t.Fatal("LoadPTX after Close succeeded, want a driver error")
	}
}

// TestContextRejectsAnotherGoroutine covers the ownership rule the package documents. Without
// the thread check the call would reach the driver on a thread with no current context, and the
// caller would get an INVALID_CONTEXT that says nothing about goroutines.
func TestContextRejectsAnotherGoroutine(t *testing.T) {
	ctx := openTestContext(t)
	done := make(chan error, 1)
	go func() {
		done <- ctx.Sync()
	}()
	err := <-done
	if err == nil {
		t.Fatal("Sync from another goroutine succeeded")
	}
	if !strings.Contains(err.Error(), "goroutine") || !strings.Contains(err.Error(), "OS thread") {
		t.Errorf("cross-goroutine error = %v, want it to name the thread ownership rule", err)
	}
}

// TestOpenRejectsSecondContext pins one context per goroutine. cuCtxCreate would push a
// second context and make it current, so a caller that then used the first Context would read
// and write the second one's memory -- a wrong answer instead of an error.
func TestOpenRejectsSecondContext(t *testing.T) {
	ctx := openTestContext(t)
	second, err := cuda.Open(ctx.DeviceIndex())
	if second != nil {
		_ = second.Close()
		t.Fatal("Open succeeded while another context was current")
	}
	if err == nil || !strings.Contains(err.Error(), "already current") {
		t.Fatalf("second Open = %v, want an already-current error", err)
	}
}

func TestAllocZeroAndOutOfMemory(t *testing.T) {
	ctx := openTestContext(t)
	if _, err := ctx.Alloc(0); err == nil || !strings.Contains(err.Error(), "size must be positive") {
		t.Fatalf("Alloc(0) = %v, want a size error", err)
	}
	// One pebibyte is more than any device has; the driver decides whether that is "out of
	// memory" or "invalid value", and both are honest answers this binding has to pass on
	// with the CUresult name rather than conflate into a sentence.
	buf, err := ctx.Alloc(1 << 50)
	if err == nil {
		_ = ctx.Free(buf)
		t.Fatal("Alloc(1 PiB) succeeded")
	}
	var driverErr *cuda.DriverError
	if !errors.As(err, &driverErr) {
		t.Fatalf("Alloc(1 PiB) error = %v, want a *cuda.DriverError", err)
	}
	switch driverErr.Code {
	case cuda.ResultOutOfMemory, cuda.ResultInvalidValue:
	default:
		t.Errorf("Alloc(1 PiB) driver code = %v, want out-of-memory or invalid-value", driverErr.Code)
	}
	if !strings.Contains(err.Error(), driverErr.Code.String()) {
		t.Errorf("error does not include %v: %v", driverErr.Code, err)
	}
}

// TestCopyAndFree checks the host/device round trip and the two length checks that sit in front
// of the driver. The assertions quote the whole sentence rather than one number: the buffer is 8
// bytes and the oversized copy is 9, and a check that printed the buffer size twice would still
// contain a 9 somewhere.
func TestCopyAndFree(t *testing.T) {
	ctx := openTestContext(t)
	src := []byte{0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff, 0x42, 0x99}
	buf, err := ctx.Upload(src)
	if err != nil {
		t.Fatalf("Upload: %v", err)
	}
	t.Cleanup(func() { freeBuffer(t, ctx, buf) })
	if got := buf.Size(); got != len(src) {
		t.Fatalf("buffer size = %d, want %d", got, len(src))
	}
	back := make([]byte, len(src))
	if err := ctx.CopyFrom(buf, back); err != nil {
		t.Fatalf("CopyFrom: %v", err)
	}
	if !bytes.Equal(back, src) {
		t.Fatalf("round trip = %x, want %x", back, src)
	}
	// A partial read is the contract; the driver copies the requested prefix.
	prefix := make([]byte, 3)
	if err := ctx.CopyFrom(buf, prefix); err != nil {
		t.Fatalf("CopyFrom prefix: %v", err)
	}
	if !bytes.Equal(prefix, src[:3]) {
		t.Fatalf("prefix = %x, want %x", prefix, src[:3])
	}
	// Zero bytes is a no-op at both ends, not a driver call with a nil pointer.
	if err := ctx.CopyTo(buf, nil); err != nil {
		t.Fatalf("CopyTo(nil): %v", err)
	}
	if err := ctx.CopyFrom(buf, nil); err != nil {
		t.Fatalf("CopyFrom(nil): %v", err)
	}
	// One byte over the allocation is refused before the driver can see it.
	if err := ctx.CopyTo(buf, make([]byte, len(src)+1)); err == nil ||
		!strings.Contains(err.Error(), "copy 9 host bytes into a 8-byte buffer") {
		t.Fatalf("CopyTo oversize = %v, want the two lengths in their own slots", err)
	}
	if err := ctx.CopyFrom(buf, make([]byte, len(src)+1)); err == nil ||
		!strings.Contains(err.Error(), "copy 9 bytes from a 8-byte buffer") {
		t.Fatalf("CopyFrom oversize = %v, want the two lengths in their own slots", err)
	}
	// The zero Buffer is the "nothing to free" case, so a caller does not have to track whether
	// an error path allocated.
	if err := ctx.Free(cuda.Buffer{}); err != nil {
		t.Fatalf("Free(zero Buffer) = %v, want nil", err)
	}
}

func TestLoadPTXRejectsBadImage(t *testing.T) {
	ctx := openTestContext(t)
	if _, err := ctx.LoadPTX(nil); err == nil || !strings.Contains(err.Error(), "empty image") {
		t.Fatalf("LoadPTX(nil) = %v, want an empty-image error", err)
	}
	_, err := ctx.LoadPTX([]byte("this is not PTX"))
	if err == nil {
		t.Fatal("LoadPTX accepted a non-PTX image")
	}
	var driverErr *cuda.DriverError
	if !errors.As(err, &driverErr) {
		t.Fatalf("LoadPTX bad image error = %v, want a *cuda.DriverError", err)
	}
	// INVALID_IMAGE is what the CUDA 13 driver returns for unparseable bytes; INVALID_PTX is
	// the sibling code for PTX that parses but does not compile. Both are legitimate across
	// driver versions, and the binding's job is to report which one happened.
	switch driverErr.Code {
	case cuda.ResultInvalidImage, cuda.ResultInvalidPTX:
	default:
		t.Errorf("LoadPTX bad image driver code = %v, want invalid-image or invalid-PTX", driverErr.Code)
	}
	if !strings.Contains(err.Error(), driverErr.Code.String()) {
		t.Errorf("error does not include %v: %v", driverErr.Code, err)
	}
}

func TestModuleKernelLookupFailure(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.RowDotPTX())
	if err != nil {
		t.Fatalf("LoadPTX: %v", err)
	}
	t.Cleanup(func() {
		if err := module.Close(); err != nil {
			t.Errorf("module.Close: %v", err)
		}
	})
	if _, err := module.Kernel("orbix_no_such_kernel"); err == nil {
		t.Fatal("Kernel accepted a name the module does not export")
	} else {
		var driverErr *cuda.DriverError
		if !errors.As(err, &driverErr) {
			t.Fatalf("Kernel missing error = %v, want a *cuda.DriverError", err)
		}
		if driverErr.Code != cuda.ResultNotFound {
			t.Errorf("driver code = %v, want %v", driverErr.Code, cuda.ResultNotFound)
		}
		if !strings.Contains(err.Error(), "orbix_no_such_kernel") {
			t.Errorf("error does not name the kernel: %v", err)
		}
	}
	if _, err := module.Kernel(""); err == nil || !strings.Contains(err.Error(), "empty name") {
		t.Fatalf("Kernel(\"\") = %v, want an empty-name error", err)
	}
}

func TestLaunchRejectsZeroDimension(t *testing.T) {
	ctx := openTestContext(t)
	kernels := rowDotKernels(t, ctx)
	kernel := kernels[gguf.Q4_0]
	valid := cuda.Dim3{X: 1, Y: 1, Z: 1}
	for _, tc := range []struct {
		name        string
		grid, block cuda.Dim3
	}{
		{"zero grid", cuda.Dim3{X: 0, Y: 1, Z: 1}, valid},
		{"zero block", valid, cuda.Dim3{X: 1, Y: 0, Z: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := kernel.Launch(tc.grid, tc.block, nil)
			if err == nil {
				t.Fatal("Launch accepted a zero dimension")
			}
			if !strings.Contains(err.Error(), "non-zero dimensions") {
				t.Errorf("Launch error = %v, want the zero-dimension reason", err)
			}
		})
	}
}

// TestRowDotPTXEmbedded checks the committed PTX, not the GPU: the entry points the Go side
// looks up by name must exist, and the arithmetic instructions must be the rounding ones. This
// is the one row-dot check that runs on a machine with no driver, so a stale .ptx (a source
// edit without `just cuda-ptx`) fails here instead of only on the GPU host.
func TestRowDotPTXEmbedded(t *testing.T) {
	ptx := cuda.RowDotPTX()
	if len(ptx) == 0 {
		t.Fatal("RowDotPTX is empty")
	}
	for _, want := range []string{
		".entry orbix_q4_0_dot_rows",
		".entry orbix_q8_0_dot_rows",
		"cvt.f32.f16",
		"mul.rn.f32",
		"add.rn.f32",
	} {
		if !bytes.Contains(ptx, []byte(want)) {
			t.Errorf("embedded PTX does not contain %q; run `just cuda-ptx` if rowdot.cu changed", want)
		}
	}
	// -fmad=false and the intrinsics both exist to prevent this; a contracted multiply-add
	// would round once instead of twice and the last bits would move.
	if bytes.Contains(ptx, []byte("fma.rn.f32")) {
		t.Error("embedded PTX contains fma.rn.f32, so it was compiled without -fmad=false")
	}
	// The PTX target must match what the source was compiled for: compute_80 is the
	// architecture the A100 fleet runs, and a `-arch=native` regeneration on another host
	// would quietly narrow the supported devices.
	if !bytes.Contains(ptx, []byte(".target sm_80")) {
		t.Error("embedded PTX is not targeted at sm_80")
	}
}

// TestCUresultString pins the translation from a driver code to the name cuda.h gives it,
// including the numeric fallback for a code newer than the table.
func TestCUresultString(t *testing.T) {
	for _, tc := range []struct {
		code cuda.CUresult
		want string
	}{
		{cuda.ResultSuccess, "CUDA_SUCCESS"},
		{cuda.ResultOutOfMemory, "CUDA_ERROR_OUT_OF_MEMORY"},
		{cuda.ResultInvalidDevice, "CUDA_ERROR_INVALID_DEVICE"},
		{cuda.ResultInvalidImage, "CUDA_ERROR_INVALID_IMAGE"},
		{cuda.ResultNotFound, "CUDA_ERROR_NOT_FOUND"},
		{cuda.CUresult(123456), "CUDA_ERROR_123456"},
	} {
		if got := tc.code.String(); got != tc.want {
			t.Errorf("CUresult(%d).String() = %q, want %q", int32(tc.code), got, tc.want)
		}
	}
	message := (&cuda.DriverError{Op: "cuFrobnicate", Code: cuda.ResultInvalidValue}).Error()
	if !strings.Contains(message, "cuFrobnicate") || !strings.Contains(message, "CUDA_ERROR_INVALID_VALUE") {
		t.Errorf("DriverError.Error() = %q, want the operation and the CUresult name", message)
	}
}

// TestContextMemInfo checks the driver's free/total snapshot on a real context. The exact
// numbers belong to the machine; the invariants are what the load-time preflight relies on.
func TestContextMemInfo(t *testing.T) {
	if !cuda.Available() {
		t.Skip("no CUDA driver or device")
	}
	ctx, err := cuda.Open(0)
	if err != nil {
		t.Skipf("device 0 unavailable: %v", err)
	}
	defer func() { _ = ctx.Close() }()
	free, total, err := ctx.MemInfo()
	if err != nil {
		t.Fatalf("MemInfo: %v", err)
	}
	if total == 0 || free > total {
		t.Fatalf("free=%d total=%d, want 0 < free <= total", free, total)
	}
}
