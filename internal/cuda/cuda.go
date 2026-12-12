package cuda

import (
	"errors"
	"fmt"
	"strconv"
	"unsafe"
)

// ErrUnavailable reports that libcuda could not be loaded or initialized, or that the driver
// sees no devices. It is wrapped with the underlying reason, so errors.Is still matches.
var ErrUnavailable = errors.New("cuda: CUDA driver unavailable")

// ErrUnsupported is returned by the stub that non-linux/amd64 targets compile. It is a
// distinct sentinel from ErrUnavailable because the two mean different things to an operator:
// a binary built for the wrong platform will never find a driver, while an unavailable one may
// find it after a fix.
var ErrUnsupported = errors.New("cuda: driver API is implemented for linux/amd64 only")

// CUresult is a CUDA driver API return code: the CUresult enum from cuda.h.
type CUresult int32

// Result codes this package names for callers; String recognizes every code cuda.h defines.
const (
	ResultSuccess        CUresult = 0
	ResultInvalidValue   CUresult = 1
	ResultOutOfMemory    CUresult = 2
	ResultNoDevice       CUresult = 100
	ResultInvalidDevice  CUresult = 101
	ResultInvalidImage   CUresult = 200
	ResultInvalidContext CUresult = 201
	ResultInvalidPTX     CUresult = 218
	ResultNotFound       CUresult = 500
	ResultNotSupported   CUresult = 801
)

// String returns the enum name cuda.h uses, or CUDA_ERROR_<n> for a code not in this table.
//
// The names come from the CUresult enum in cuda.h (CUDA 12.9), which is append-only; a driver
// newer than this table therefore renders an unknown code numerically instead of misnaming it.
func (r CUresult) String() string {
	if name, ok := resultNames[r]; ok {
		return name
	}
	return "CUDA_ERROR_" + strconv.FormatInt(int64(r), 10)
}

// DriverError is a driver call that returned a non-success CUresult. Op names the cu*
// function, so a report says which call failed as well as why.
type DriverError struct {
	Op   string
	Code CUresult
}

func (e *DriverError) Error() string {
	return fmt.Sprintf("cuda: %s: %s", e.Op, e.Code)
}

// Device is one CUDA device the driver enumerated. The zero value is not a device: Devices
// is the only constructor.
type Device struct {
	index    int
	name     string
	totalMem uint64
	major    int
	minor    int
}

// Index is the ordinal used to open the device.
func (d Device) Index() int { return d.index }

// Name is the driver-reported product name, for example "NVIDIA A100-SXM4-80GB".
func (d Device) Name() string { return d.name }

// TotalMem is the device's total memory in bytes. It is the size of the device, not what is
// free: the driver reports free memory only through a current context.
func (d Device) TotalMem() uint64 { return d.totalMem }

// ComputeCapability returns the major and minor version, for example 8 and 0 for sm_80.
func (d Device) ComputeCapability() (major, minor int) { return d.major, d.minor }

// DevicePtr is a virtual address in device memory, as returned by an allocation. It is not a
// host pointer and must not be dereferenced by Go code; it is passed to a kernel by taking the
// address of a variable holding it (see Kernel.Launch).
type DevicePtr uint64

// Buffer is an allocation in a Context's device memory. The zero value is invalid.
type Buffer struct {
	ptr  DevicePtr
	size int
}

// Ptr is the device address to pass to a kernel.
func (b Buffer) Ptr() DevicePtr { return b.ptr }

// Size is the allocation's length in bytes.
func (b Buffer) Size() int { return b.size }

// HostBuffer is page-locked host memory owned by a Context. Asynchronous copies require the
// host side to be pinned; a Go slice can be moved by the runtime and the driver would have to
// stage an unpinned copy. The zero value is empty and safe to Free.
type HostBuffer struct {
	ptr  unsafe.Pointer
	size int
}

// Ptr is the host address of the pinned allocation.
func (h HostBuffer) Ptr() unsafe.Pointer { return h.ptr }

// Size is the allocation's length in bytes.
func (h HostBuffer) Size() int { return h.size }

// Bytes views the pinned allocation as a byte slice. The slice aliases host memory and is only
// valid until FreeHost; callers must not retain it past that point.
func (h HostBuffer) Bytes() []byte {
	if h.ptr == nil || h.size == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(h.ptr), h.size)
}

// Float32s views the pinned allocation as float32 values. The length is Size()/4.
func (h HostBuffer) Float32s() []float32 {
	if h.ptr == nil || h.size < 4 {
		return nil
	}
	return unsafe.Slice((*float32)(h.ptr), h.size/4)
}

// Dim3 is a kernel grid or block size. A zero component is rejected by Launch, so callers
// building one dimension of blocks write Dim3{X: n, Y: 1, Z: 1}.
type Dim3 struct {
	X, Y, Z uint32
}

// Kernel names in the embedded PTX image (kernels/rowdot.cu).
const (
	// Q4_0RowDotKernel computes one row's dot product per thread from encoded Q4_0 rows.
	Q4_0RowDotKernel = "orbix_q4_0_dot_rows"
	// Q8_0RowDotKernel computes one row's dot product per thread from encoded Q8_0 rows.
	Q8_0RowDotKernel = "orbix_q8_0_dot_rows"
)

// resultNames maps every CUresult the CUDA 12.9 headers define to its name. Generated from
// the enum rather than written by hand, because a mistyped name in an error report sends a
// reader to the wrong entry of the driver's documentation.
var resultNames = map[CUresult]string{
	0:   "CUDA_SUCCESS",
	1:   "CUDA_ERROR_INVALID_VALUE",
	2:   "CUDA_ERROR_OUT_OF_MEMORY",
	3:   "CUDA_ERROR_NOT_INITIALIZED",
	4:   "CUDA_ERROR_DEINITIALIZED",
	5:   "CUDA_ERROR_PROFILER_DISABLED",
	6:   "CUDA_ERROR_PROFILER_NOT_INITIALIZED",
	7:   "CUDA_ERROR_PROFILER_ALREADY_STARTED",
	8:   "CUDA_ERROR_PROFILER_ALREADY_STOPPED",
	34:  "CUDA_ERROR_STUB_LIBRARY",
	46:  "CUDA_ERROR_DEVICE_UNAVAILABLE",
	100: "CUDA_ERROR_NO_DEVICE",
	101: "CUDA_ERROR_INVALID_DEVICE",
	102: "CUDA_ERROR_DEVICE_NOT_LICENSED",
	200: "CUDA_ERROR_INVALID_IMAGE",
	201: "CUDA_ERROR_INVALID_CONTEXT",
	202: "CUDA_ERROR_CONTEXT_ALREADY_CURRENT",
	205: "CUDA_ERROR_MAP_FAILED",
	206: "CUDA_ERROR_UNMAP_FAILED",
	207: "CUDA_ERROR_ARRAY_IS_MAPPED",
	208: "CUDA_ERROR_ALREADY_MAPPED",
	209: "CUDA_ERROR_NO_BINARY_FOR_GPU",
	210: "CUDA_ERROR_ALREADY_ACQUIRED",
	211: "CUDA_ERROR_NOT_MAPPED",
	212: "CUDA_ERROR_NOT_MAPPED_AS_ARRAY",
	213: "CUDA_ERROR_NOT_MAPPED_AS_POINTER",
	214: "CUDA_ERROR_ECC_UNCORRECTABLE",
	215: "CUDA_ERROR_UNSUPPORTED_LIMIT",
	216: "CUDA_ERROR_CONTEXT_ALREADY_IN_USE",
	217: "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED",
	218: "CUDA_ERROR_INVALID_PTX",
	219: "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT",
	220: "CUDA_ERROR_NVLINK_UNCORRECTABLE",
	221: "CUDA_ERROR_JIT_COMPILER_NOT_FOUND",
	222: "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
	223: "CUDA_ERROR_JIT_COMPILATION_DISABLED",
	224: "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY",
	225: "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC",
	226: "CUDA_ERROR_CONTAINED",
	300: "CUDA_ERROR_INVALID_SOURCE",
	301: "CUDA_ERROR_FILE_NOT_FOUND",
	302: "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND",
	303: "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED",
	304: "CUDA_ERROR_OPERATING_SYSTEM",
	400: "CUDA_ERROR_INVALID_HANDLE",
	401: "CUDA_ERROR_ILLEGAL_STATE",
	402: "CUDA_ERROR_LOSSY_QUERY",
	500: "CUDA_ERROR_NOT_FOUND",
	600: "CUDA_ERROR_NOT_READY",
	700: "CUDA_ERROR_ILLEGAL_ADDRESS",
	701: "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
	702: "CUDA_ERROR_LAUNCH_TIMEOUT",
	703: "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING",
	704: "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED",
	705: "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED",
	708: "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE",
	709: "CUDA_ERROR_CONTEXT_IS_DESTROYED",
	710: "CUDA_ERROR_ASSERT",
	711: "CUDA_ERROR_TOO_MANY_PEERS",
	712: "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED",
	713: "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED",
	714: "CUDA_ERROR_HARDWARE_STACK_ERROR",
	715: "CUDA_ERROR_ILLEGAL_INSTRUCTION",
	716: "CUDA_ERROR_MISALIGNED_ADDRESS",
	717: "CUDA_ERROR_INVALID_ADDRESS_SPACE",
	718: "CUDA_ERROR_INVALID_PC",
	719: "CUDA_ERROR_LAUNCH_FAILED",
	720: "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE",
	721: "CUDA_ERROR_TENSOR_MEMORY_LEAK",
	800: "CUDA_ERROR_NOT_PERMITTED",
	801: "CUDA_ERROR_NOT_SUPPORTED",
	802: "CUDA_ERROR_SYSTEM_NOT_READY",
	803: "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
	804: "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE",
	805: "CUDA_ERROR_MPS_CONNECTION_FAILED",
	806: "CUDA_ERROR_MPS_RPC_FAILURE",
	807: "CUDA_ERROR_MPS_SERVER_NOT_READY",
	808: "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED",
	809: "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED",
	810: "CUDA_ERROR_MPS_CLIENT_TERMINATED",
	811: "CUDA_ERROR_CDP_NOT_SUPPORTED",
	812: "CUDA_ERROR_CDP_VERSION_MISMATCH",
	900: "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
	901: "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
	902: "CUDA_ERROR_STREAM_CAPTURE_MERGE",
	903: "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
	904: "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
	905: "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
	906: "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
	907: "CUDA_ERROR_CAPTURED_EVENT",
	908: "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD",
	909: "CUDA_ERROR_TIMEOUT",
	910: "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE",
	911: "CUDA_ERROR_EXTERNAL_DEVICE",
	912: "CUDA_ERROR_INVALID_CLUSTER_SIZE",
	913: "CUDA_ERROR_FUNCTION_NOT_LOADED",
	914: "CUDA_ERROR_INVALID_RESOURCE_TYPE",
	915: "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
	916: "CUDA_ERROR_KEY_ROTATION",
	999: "CUDA_ERROR_UNKNOWN",
}

// Slice returns a view of the buffer starting at offset with size bytes. The view aliases the
// same allocation; callers must keep the original Buffer alive and check the bounds they need.
func (b Buffer) Slice(offset, size int) Buffer {
	if offset < 0 || size < 0 || offset+size > b.size {
		return Buffer{}
	}
	return Buffer{ptr: DevicePtr(uint64(b.ptr) + uint64(offset)), size: size}
}

// Slice returns a view of the pinned allocation starting at offset. The view aliases the same
// memory and is only valid until FreeHost.
func (h HostBuffer) Slice(offset int) HostBuffer {
	if offset < 0 || offset > h.size {
		return HostBuffer{}
	}
	return HostBuffer{ptr: unsafe.Add(h.ptr, offset), size: h.size - offset}
}
