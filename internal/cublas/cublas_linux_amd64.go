//go:build linux && amd64

package cublas

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// cublasStatus_t values from cublas_api.h.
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

var statusNames = map[Status]string{
	StatusSuccess:         "CUBLAS_STATUS_SUCCESS",
	StatusNotInitialized:  "CUBLAS_STATUS_NOT_INITIALIZED",
	StatusAllocFailed:     "CUBLAS_STATUS_ALLOC_FAILED",
	StatusInvalidValue:    "CUBLAS_STATUS_INVALID_VALUE",
	StatusArchMismatch:    "CUBLAS_STATUS_ARCH_MISMATCH",
	StatusMappingError:    "CUBLAS_STATUS_MAPPING_ERROR",
	StatusExecutionFailed: "CUBLAS_STATUS_EXECUTION_FAILED",
	StatusInternalError:   "CUBLAS_STATUS_INTERNAL_ERROR",
	StatusNotSupported:    "CUBLAS_STATUS_NOT_SUPPORTED",
	StatusLicenseError:    "CUBLAS_STATUS_LICENSE_ERROR",
}

func (s Status) String() string {
	if name, ok := statusNames[s]; ok {
		return name
	}
	return fmt.Sprintf("CUBLAS_STATUS_%d", int32(s))
}

// Error is a cuBLAS call that returned a non-success status.
type Error struct {
	Op   string
	Code Status
}

func (e *Error) Error() string {
	return fmt.Sprintf("cublas: %s: %s", e.Op, e.Code)
}

// cublasOperation_t and cudaDataType values from the CUDA headers.
const (
	OpN int32 = 0
	OpT int32 = 1

	DataF32 int32 = 0
	DataF16 int32 = 2

	ComputeF32 int32 = 68
	// GemmDefault is CUBLAS_GEMM_DEFAULT.
	GemmDefault int32 = -1
)

var (
	loadOnce sync.Once
	loadErr  error

	cuBLASCreate    func(*uintptr) Status
	cuBLASDestroy   func(uintptr) Status
	cuBLASSetStream func(uintptr, uintptr) Status
	cuBLASGemmEx    func(uintptr, int32, int32, int32, int32, int32, unsafe.Pointer,
		uintptr, int32, int32, uintptr, int32, int32, unsafe.Pointer,
		uintptr, int32, int32, int32, int32) Status
	cuBLASSgemv func(uintptr, int32, int32, int32, unsafe.Pointer, uintptr, int32,
		uintptr, int32, unsafe.Pointer, uintptr, int32) Status
)

func load() error {
	loadOnce.Do(func() {
		name := libraryPath()
		handle, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			loadErr = fmt.Errorf("cublas: dlopen %s: %w", name, err)
			return
		}
		symbols := []struct {
			name string
			fn   any
		}{
			{"cublasCreate_v2", &cuBLASCreate},
			{"cublasDestroy_v2", &cuBLASDestroy},
			{"cublasSetStream_v2", &cuBLASSetStream},
			{"cublasGemmEx", &cuBLASGemmEx},
			{"cublasSgemv_v2", &cuBLASSgemv},
		}
		for _, sym := range symbols {
			addr, err := purego.Dlsym(handle, sym.name)
			if err != nil {
				loadErr = fmt.Errorf("cublas: resolve %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
	})
	return loadErr
}

// libraryPath resolves the cuBLAS image at run time. ORBIX_CUBLAS_LIB names an exact file;
// ORBIX_CUDA_LIB_DIR is the directory form, matching yzma's YZMA_LIB convention for a
// non-system toolkit install. The bare soname remains the default so the container image and a
// normal toolkit installation need no configuration.
func libraryPath() string {
	if p := os.Getenv("ORBIX_CUBLAS_LIB"); p != "" {
		return p
	}
	if dir := os.Getenv("ORBIX_CUDA_LIB_DIR"); dir != "" {
		return filepath.Join(dir, "libcublas.so.12")
	}
	return "libcublas.so.12"
}

// Available reports whether libcublas.so.12 could be loaded and its symbols resolved. It does
// not create a handle, so it is safe on a thread with no current CUDA context.
func Available() bool { return load() == nil }

// Handle is one cuBLAS handle bound to the current CUDA context.
type Handle struct {
	h uintptr
}

// Open loads libcublas and creates a handle on the current CUDA context.
//
// The caller must be on the goroutine that made the context current, and must call Close from
// the same goroutine before the context is destroyed.
func Open() (*Handle, error) {
	if err := load(); err != nil {
		return nil, err
	}
	var h uintptr
	if st := cuBLASCreate(&h); st != StatusSuccess {
		return nil, &Error{Op: "cublasCreate_v2", Code: st}
	}
	return &Handle{h: h}, nil
}

// Close destroys the handle. It is idempotent.
func (h *Handle) Close() error {
	if h.h == 0 {
		return nil
	}
	handle := h.h
	h.h = 0
	if st := cuBLASDestroy(handle); st != StatusSuccess {
		return &Error{Op: "cublasDestroy_v2", Code: st}
	}
	return nil
}

// SetStream binds the handle to a CUDA stream. Stream 0 is the legacy default stream, which is
// what this package's callers use unless they pass one explicitly.
func (h *Handle) SetStream(stream uintptr) error {
	if h.h == 0 {
		return fmt.Errorf("cublas: set stream: handle is closed")
	}
	if st := cuBLASSetStream(h.h, stream); st != StatusSuccess {
		return &Error{Op: "cublasSetStream_v2", Code: st}
	}
	return nil
}

// GemmEx computes C = alpha * op(A) * op(B) + beta * C in cuBLAS's column-major layout.
//
// A, B and C are device addresses; alpha and beta are host float32 values and are passed as
// pointers internally. aType, bType, cType are cudaDataType values (DataF16 or DataF32), and
// computeType is a cublasComputeType_t (ComputeF32). The caller sizes lda, ldb and ldc; for a
// column-major matrix with r rows and c columns, lda is r.
func (h *Handle) GemmEx(opA, opB int32, m, n, k int, alpha float32,
	a uintptr, aType int32, lda int,
	b uintptr, bType int32, ldb int,
	beta float32,
	c uintptr, cType int32, ldc int,
	computeType int32) error {
	if h.h == 0 {
		return fmt.Errorf("cublas: gemm: handle is closed")
	}
	if m < 0 || n < 0 || k < 0 || lda < 1 || ldb < 1 || ldc < 1 {
		return fmt.Errorf("cublas: gemm: invalid shape m=%d n=%d k=%d lda=%d ldb=%d ldc=%d",
			m, n, k, lda, ldb, ldc)
	}
	st := cuBLASGemmEx(h.h, opA, opB,
		int32(m), int32(n), int32(k),
		unsafe.Pointer(&alpha),
		a, aType, int32(lda),
		b, bType, int32(ldb),
		unsafe.Pointer(&beta),
		c, cType, int32(ldc),
		computeType, GemmDefault)
	if st != StatusSuccess {
		return &Error{Op: "cublasGemmEx", Code: st}
	}
	return nil
}

// SgemvRowMajor computes y = W x for a row-major r x c FP32 matrix W with cuBLAS's dedicated
// SGEMMV kernel.
//
// It is the FP32 alternative to GemmEx with n=1 and is used by the fast path when the per-call
// measurement favors it. A is the column-major view of W (c x r), so op(A) = T and the dimensions
// passed to cuBLAS are m = c, n = r.
func (h *Handle) SgemvRowMajor(w, x, y uintptr, rows, cols int) error {
	if h.h == 0 {
		return fmt.Errorf("cublas: sgemv: handle is closed")
	}
	if rows < 1 || cols < 1 {
		return fmt.Errorf("cublas: sgemv: invalid shape %dx%d", rows, cols)
	}
	alpha, beta := float32(1), float32(0)
	if st := cuBLASSgemv(h.h, OpT, int32(cols), int32(rows),
		unsafe.Pointer(&alpha), w, int32(cols),
		x, 1, unsafe.Pointer(&beta), y, 1); st != StatusSuccess {
		return &Error{Op: "cublasSgemv_v2", Code: st}
	}
	return nil
}

// GemvRowMajor computes y = W x for a row-major r x c matrix W.
//
// W is stored row-major, so it is the column-major transpose of the matrix cuBLAS multiplies;
// the operation is therefore op(A) = T with A = W (c x r column-major, lda = c). x holds c
// values of type xType, y receives r float32 values, and the accumulation is ComputeF32.
func (h *Handle) GemvRowMajor(w, x, y uintptr, rows, cols int, dataType int32) error {
	return h.GemmEx(OpT, OpN, rows, 1, cols,
		1, w, dataType, cols,
		x, dataType, cols,
		0, y, DataF32, rows,
		ComputeF32)
}
