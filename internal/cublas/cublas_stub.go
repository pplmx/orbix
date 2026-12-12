//go:build !linux || !amd64

package cublas

import "fmt"

// Status is a cublasStatus_t, absent on this platform.
type Status int32

const (
	StatusSuccess         Status = 0
	StatusNotInitialized  Status = 1
	StatusAllocFailed     Status = 3
	StatusInvalidValue    Status = 7
	StatusArchMismatch    Status = 8
	StatusMappingError    Status = 11
	StatusExecutionFailed Status = 13
	StatusInternalError   Status = 14
	StatusNotSupported    Status = 15
	StatusLicenseError    Status = 16
)

func (s Status) String() string { return fmt.Sprintf("CUBLAS_STATUS_%d", int32(s)) }

// Error is a cuBLAS error, absent on this platform.
type Error struct {
	Op   string
	Code Status
}

func (e *Error) Error() string { return fmt.Sprintf("cublas: %s: %s", e.Op, e.Code) }

const (
	OpN int32 = 0
	OpT int32 = 1

	DataF32 int32 = 0
	DataF16 int32 = 2

	ComputeF32  int32 = 68
	GemmDefault int32 = -1
)

// Available reports false: cuBLAS bindings are not compiled for this platform.
func Available() bool { return false }

// Handle has no driver representation on this platform.
type Handle struct{}

// Open reports the platform is unsupported.
func Open() (*Handle, error) { return nil, fmt.Errorf("cublas: bindings are linux/amd64 only") }

// Close reports the platform is unsupported.
func (h *Handle) Close() error { return fmt.Errorf("cublas: bindings are linux/amd64 only") }

// SetStream reports the platform is unsupported.
func (h *Handle) SetStream(uintptr) error { return fmt.Errorf("cublas: bindings are linux/amd64 only") }

// GemmEx reports the platform is unsupported.
func (h *Handle) GemmEx(int32, int32, int, int, int, float32, uintptr, int32, int, uintptr, int32, int, float32, uintptr, int32, int, int32) error {
	return fmt.Errorf("cublas: bindings are linux/amd64 only")
}

// GemvRowMajor reports the platform is unsupported.
func (h *Handle) GemvRowMajor(uintptr, uintptr, uintptr, int, int, int32) error {
	return fmt.Errorf("cublas: bindings are linux/amd64 only")
}

// SgemvRowMajor reports the platform is unsupported.
func (h *Handle) SgemvRowMajor(uintptr, uintptr, uintptr, int, int) error {
	return fmt.Errorf("cublas: bindings are linux/amd64 only")
}
