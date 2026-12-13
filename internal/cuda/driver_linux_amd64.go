//go:build linux && amd64

package cuda

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"github.com/ebitengine/purego"
)

// The driver is bound once per process. Every symbol is resolved with Dlsym and registered
// rather than through RegisterLibFunc, which panics on a missing symbol: an old driver that
// lacks cuModuleUnload, or a stub libcuda on a machine with no GPU, should report an error a
// caller can print, not crash the process during the first call.
var (
	loadOnce sync.Once
	loadErr  error

	cuInit                    func(uint32) CUresult
	cuDriverGetVersion        func(*int32) CUresult
	cuDeviceGetCount          func(*int32) CUresult
	cuDeviceGet               func(*int32, int32) CUresult
	cuDeviceGetName           func(*byte, int32, int32) CUresult
	cuDeviceTotalMem          func(*uint64, int32) CUresult
	cuDeviceGetAttribute      func(*int32, int32, int32) CUresult
	cuCtxCreate               func(*uintptr, uint32, int32) CUresult
	cuDevicePrimaryCtxRetain  func(*uintptr, int32) CUresult
	cuDevicePrimaryCtxRelease func(int32) CUresult
	cuCtxGetCurrent           func(*uintptr) CUresult
	cuCtxSetCurrent           func(uintptr) CUresult
	cuCtxDestroy              func(uintptr) CUresult
	cuCtxSynchronize          func() CUresult
	cuMemAlloc                func(*uint64, uint64) CUresult
	cuMemFree                 func(uint64) CUresult
	cuMemGetInfo              func(*uint64, *uint64) CUresult
	cuMemcpyHtoD              func(uint64, unsafe.Pointer, uint64) CUresult
	cuMemcpyDtoH              func(unsafe.Pointer, uint64, uint64) CUresult
	cuMemHostAlloc            func(*unsafe.Pointer, uintptr, uint32) CUresult
	cuMemFreeHost             func(unsafe.Pointer) CUresult
	cuMemcpyHtoDAsync         func(uint64, unsafe.Pointer, uint64, uintptr) CUresult
	cuMemcpyDtoHAsync         func(unsafe.Pointer, uint64, uint64, uintptr) CUresult
	cuModuleLoadData          func(*uintptr, unsafe.Pointer) CUresult
	cuModuleUnload            func(uintptr) CUresult
	cuModuleGetFunction       func(*uintptr, uintptr, *byte) CUresult
	cuLaunchKernel            func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, unsafe.Pointer, unsafe.Pointer) CUresult
	cuStreamCreate            func(*uintptr, uint32) CUresult
	cuStreamDestroy           func(uintptr) CUresult
	cuStreamSynchronize       func(uintptr) CUresult
	cuEventCreate             func(*uintptr, uint32) CUresult
	cuEventRecord             func(uintptr, uintptr) CUresult
	cuEventSynchronize        func(uintptr) CUresult
	cuEventElapsedTime        func(*float32, uintptr, uintptr) CUresult
	cuEventDestroy            func(uintptr) CUresult
	cuStreamBeginCapture      func(uintptr, int32) CUresult
	cuStreamEndCapture        func(uintptr, *uintptr) CUresult
	cuGraphInstantiate        func(*uintptr, uintptr, uint64) CUresult
	cuGraphLaunch             func(uintptr, uintptr) CUresult
	cuGraphExecDestroy        func(uintptr) CUresult
	cuGraphDestroy            func(uintptr) CUresult
)

// CU_DEVICE_ATTRIBUTE values from cuda.h.
const (
	attrComputeCapabilityMajor = 75
	attrComputeCapabilityMinor = 76
)

func load() error {
	loadOnce.Do(func() {
		handle, err := purego.Dlopen("libcuda.so.1", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			loadErr = fmt.Errorf("%w: dlopen libcuda.so.1: %v", ErrUnavailable, err)
			return
		}
		symbols := []struct {
			name string
			fn   any
		}{
			{"cuInit", &cuInit},
			{"cuDriverGetVersion", &cuDriverGetVersion},
			{"cuDeviceGetCount", &cuDeviceGetCount},
			{"cuDeviceGet", &cuDeviceGet},
			{"cuDeviceGetName", &cuDeviceGetName},
			{"cuDeviceTotalMem_v2", &cuDeviceTotalMem},
			{"cuDeviceGetAttribute", &cuDeviceGetAttribute},
			{"cuCtxCreate_v2", &cuCtxCreate},
			{"cuCtxGetCurrent", &cuCtxGetCurrent},
			{"cuCtxSetCurrent", &cuCtxSetCurrent},
			{"cuCtxDestroy_v2", &cuCtxDestroy},
			{"cuDevicePrimaryCtxRetain", &cuDevicePrimaryCtxRetain},
			{"cuDevicePrimaryCtxRelease_v2", &cuDevicePrimaryCtxRelease},
			{"cuCtxSynchronize", &cuCtxSynchronize},
			{"cuMemAlloc_v2", &cuMemAlloc},
			{"cuMemFree_v2", &cuMemFree},
			{"cuMemGetInfo_v2", &cuMemGetInfo},
			{"cuMemcpyHtoD_v2", &cuMemcpyHtoD},
			{"cuMemcpyDtoH_v2", &cuMemcpyDtoH},
			{"cuMemHostAlloc", &cuMemHostAlloc},
			{"cuMemFreeHost", &cuMemFreeHost},
			{"cuMemcpyHtoDAsync_v2", &cuMemcpyHtoDAsync},
			{"cuMemcpyDtoHAsync_v2", &cuMemcpyDtoHAsync},
			{"cuModuleLoadData", &cuModuleLoadData},
			{"cuModuleUnload", &cuModuleUnload},
			{"cuModuleGetFunction", &cuModuleGetFunction},
			{"cuLaunchKernel", &cuLaunchKernel},
			{"cuStreamCreate", &cuStreamCreate},
			{"cuStreamDestroy_v2", &cuStreamDestroy},
			{"cuStreamSynchronize", &cuStreamSynchronize},
			{"cuEventCreate", &cuEventCreate},
			{"cuEventRecord", &cuEventRecord},
			{"cuEventSynchronize", &cuEventSynchronize},
			{"cuEventElapsedTime", &cuEventElapsedTime},
			{"cuEventDestroy_v2", &cuEventDestroy},
			{"cuStreamBeginCapture", &cuStreamBeginCapture},
			{"cuStreamEndCapture", &cuStreamEndCapture},
			{"cuGraphInstantiateWithFlags", &cuGraphInstantiate},
			{"cuGraphLaunch", &cuGraphLaunch},
			{"cuGraphExecDestroy", &cuGraphExecDestroy},
			{"cuGraphDestroy", &cuGraphDestroy},
		}
		for _, sym := range symbols {
			addr, err := purego.Dlsym(handle, sym.name)
			if err != nil {
				loadErr = fmt.Errorf("%w: resolve %s: %v", ErrUnavailable, sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
		if r := cuInit(0); r != 0 {
			loadErr = fmt.Errorf("%w: cuInit: %s", ErrUnavailable, r)
		}
	})
	return loadErr
}

// Available reports whether libcuda loaded and initialized, and whether the driver reports at
// least one device. It never panics; a test or a benchmark uses it to decide whether to skip.
func Available() bool {
	if load() != nil {
		return false
	}
	var count int32
	return cuDeviceGetCount(&count) == 0 && count > 0
}

// DriverVersion returns the driver's CUDA version, encoded as CUDA does: 13020 is 13.2.
func DriverVersion() (int, error) {
	if err := load(); err != nil {
		return 0, err
	}
	var v int32
	if r := cuDriverGetVersion(&v); r != 0 {
		return 0, fmt.Errorf("cuda: cuDriverGetVersion: %s", r)
	}
	return int(v), nil
}

// Devices enumerates the devices the driver reports. A host with libcuda but no device is
// reported as ErrUnavailable rather than an empty list, because every caller of this function
// wants to know whether it can run anything.
func Devices() ([]Device, error) {
	if err := load(); err != nil {
		return nil, err
	}
	var count int32
	if r := cuDeviceGetCount(&count); r != 0 {
		return nil, &DriverError{Op: "cuDeviceGetCount", Code: r}
	}
	if count <= 0 {
		return nil, fmt.Errorf("%w: the driver reported %d devices", ErrUnavailable, count)
	}
	devices := make([]Device, 0, count)
	for i := range int(count) {
		d, err := device(int32(i))
		if err != nil {
			return nil, err
		}
		devices = append(devices, d)
	}
	return devices, nil
}

// device queries one device's name, memory and compute capability.
func device(index int32) (Device, error) {
	var dev int32
	if r := cuDeviceGet(&dev, index); r != 0 {
		return Device{}, fmt.Errorf("cuda: device %d: %w", index, &DriverError{Op: "cuDeviceGet", Code: r})
	}
	var name [256]byte
	if r := cuDeviceGetName(&name[0], int32(len(name)), dev); r != 0 {
		return Device{}, fmt.Errorf("cuda: device %d name: %w", index, &DriverError{Op: "cuDeviceGetName", Code: r})
	}
	var total uint64
	if r := cuDeviceTotalMem(&total, dev); r != 0 {
		return Device{}, fmt.Errorf("cuda: device %d memory: %w", index, &DriverError{Op: "cuDeviceTotalMem", Code: r})
	}
	var major, minor int32
	if r := cuDeviceGetAttribute(&major, attrComputeCapabilityMajor, dev); r != 0 {
		return Device{}, fmt.Errorf("cuda: device %d compute capability: %w", index, &DriverError{Op: "cuDeviceGetAttribute", Code: r})
	}
	if r := cuDeviceGetAttribute(&minor, attrComputeCapabilityMinor, dev); r != 0 {
		return Device{}, fmt.Errorf("cuda: device %d compute capability: %w", index, &DriverError{Op: "cuDeviceGetAttribute", Code: r})
	}
	short := name[:]
	if i := bytes.IndexByte(short, 0); i >= 0 {
		short = short[:i]
	}
	return Device{
		index:    int(index),
		name:     string(short),
		totalMem: total,
		major:    int(major),
		minor:    int(minor),
	}, nil
}

// Context is a CUDA context on one device. It owns the modules and buffers created through
// it.
//
// A Context is bound to the goroutine that opened it: Open locks that goroutine to its OS
// thread because the driver's current context is thread-local, and Close releases the lock.
// Call every method from that goroutine, one call at a time, and close the context's modules
// and buffers before the context itself. Calls from another goroutine are refused by comparing
// the caller's OS thread with the one Open recorded, because the driver would otherwise act on
// whatever context that other thread happens to have current.
type Context struct {
	handle  uintptr
	device  int
	thread  int
	primary bool
}

// DeviceIndex is the ordinal the context was opened on.
func (c *Context) DeviceIndex() int { return c.device }

// check reports whether op may run now. A Context belongs to the goroutine that opened it, and
// Linux identifies that goroutine's OS thread by its tid; the two failure modes are distinct
// sentences because a closed context and a call from another goroutine need different fixes.
func (c *Context) check(op string) error {
	if c.handle == 0 {
		return fmt.Errorf("cuda: %s: context is closed", op)
	}
	if tid := syscall.Gettid(); tid != c.thread {
		return fmt.Errorf("cuda: %s: context belongs to OS thread %d but ran on %d; call it from the goroutine that opened it",
			op, c.thread, tid)
	}
	return nil
}

// Open creates a context on device index.
//
// The caller must call Close from the same goroutine, and must not use the context after
// Close. Open refuses when another context is already current on the calling goroutine, since
// a second context would silently take over every later call on the first. On failure the
// goroutine is not left locked.
func Open(index int) (*Context, error) { return open(index, false) }

// OpenPrimary retains the device's primary context. NCCL creates and uses the primary context;
// a tensor-parallel GPU worker must therefore share it, while the single-device path keeps its
// explicit context.
func OpenPrimary(index int) (*Context, error) { return open(index, true) }

func open(index int, primary bool) (*Context, error) {
	if err := load(); err != nil {
		return nil, err
	}
	if index < 0 || index > math.MaxInt32 {
		return nil, fmt.Errorf("cuda: open device %d: device index out of range", index)
	}
	var dev int32
	if r := cuDeviceGet(&dev, int32(index)); r != 0 {
		return nil, fmt.Errorf("cuda: open device %d: %w", index, &DriverError{Op: "cuDeviceGet", Code: r})
	}
	runtime.LockOSThread()
	// One context per goroutine. A second create would silently make itself current, and every
	// later call on the first Context would then operate on the second one's state -- a wrong
	// answer rather than an error. Refusing here turns that into a sentence at the point of
	// the mistake.
	var current uintptr
	if r := cuCtxGetCurrent(&current); r != 0 {
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("cuda: open device %d: %w", index, &DriverError{Op: "cuCtxGetCurrent", Code: r})
	}
	if current != 0 {
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("cuda: open device %d: a CUDA context is already current on this goroutine; close it first", index)
	}
	var handle uintptr
	if primary {
		if r := cuDevicePrimaryCtxRetain(&handle, dev); r != 0 {
			runtime.UnlockOSThread()
			return nil, fmt.Errorf("cuda: open device %d primary: %w", index, &DriverError{Op: "cuDevicePrimaryCtxRetain", Code: r})
		}
	} else if r := cuCtxCreate(&handle, 0, dev); r != 0 {
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("cuda: open device %d: %w", index, &DriverError{Op: "cuCtxCreate", Code: r})
	}
	// cuCtxCreate makes the new context current on the creating thread. Setting it again is
	// cheap and makes the requirement explicit, so a later change that moves the create call
	// cannot leave the context current on some other thread without this failing first.
	if r := cuCtxSetCurrent(handle); r != 0 {
		if primary {
			cuDevicePrimaryCtxRelease(dev)
		} else {
			cuCtxDestroy(handle)
		}
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("cuda: open device %d: %w", index, &DriverError{Op: "cuCtxSetCurrent", Code: r})
	}
	return &Context{handle: handle, device: index, thread: syscall.Gettid(), primary: primary}, nil
}

// MakeCurrent makes this context current on the calling OS thread. NCCL and cuBLAS calls both
// depend on it, and a collective may leave another context current; the worker restores its own
// before the next job.
func (c *Context) MakeCurrent() error {
	if c.handle == 0 {
		return fmt.Errorf("cuda: make current: context is closed")
	}
	if r := cuCtxSetCurrent(c.handle); r != 0 {
		return fmt.Errorf("cuda: make current: %w", &DriverError{Op: "cuCtxSetCurrent", Code: r})
	}
	return nil
}

// Close destroys the context and releases the goroutine's OS thread lock. Closing an already
// closed context returns nil.
func (c *Context) Close() error {
	if c.handle == 0 {
		return nil
	}
	if tid := syscall.Gettid(); tid != c.thread {
		return fmt.Errorf("cuda: close: context belongs to OS thread %d but ran on %d; close it from the goroutine that opened it",
			c.thread, tid)
	}
	handle := c.handle
	c.handle = 0
	var r CUresult
	if c.primary {
		var dev int32
		if r = cuDeviceGet(&dev, int32(c.device)); r == 0 {
			r = cuDevicePrimaryCtxRelease(dev)
		}
		// Releasing the retain does not unbind the primary context from this OS thread. Clear it
		// so a later worker on the same thread can retain and bind it again.
		if r == 0 {
			if e := cuCtxSetCurrent(0); e != 0 {
				r = e
			}
		}
		_ = handle
	} else {
		r = cuCtxDestroy(handle)
	}
	runtime.UnlockOSThread()
	if r != 0 {
		return &DriverError{Op: "cuCtxDestroy", Code: r}
	}
	return nil
}

// Sync blocks until every requested operation on the context has completed, including kernel
// launches. A kernel's output is only valid afterwards; reading it without Sync returns
// whatever the copy saw at that moment.
func (c *Context) Sync() error {
	if err := c.check("cuCtxSynchronize"); err != nil {
		return err
	}
	if r := cuCtxSynchronize(); r != 0 {
		return &DriverError{Op: "cuCtxSynchronize", Code: r}
	}
	return nil
}

// Alloc reserves nbytes of device memory. The allocation is not zeroed.
func (c *Context) Alloc(nbytes int) (Buffer, error) {
	if err := c.check("cuMemAlloc"); err != nil {
		return Buffer{}, err
	}
	if nbytes <= 0 {
		return Buffer{}, fmt.Errorf("cuda: alloc %d bytes: size must be positive", nbytes)
	}
	var ptr uint64
	if r := cuMemAlloc(&ptr, uint64(nbytes)); r != 0 {
		return Buffer{}, &DriverError{Op: "cuMemAlloc", Code: r}
	}
	return Buffer{ptr: DevicePtr(ptr), size: nbytes}, nil
}

// MemInfo reports the free and total device memory visible to the current context.
//
// The result is a snapshot: another process can consume the free bytes between this call and
// the next Alloc, which is why callers still handle an allocation failure. It is useful at
// load time to reject a configuration before a partly allocated model is abandoned.
func (c *Context) MemInfo() (free, total uint64, err error) {
	if err := c.check("cuMemGetInfo"); err != nil {
		return 0, 0, err
	}
	if r := cuMemGetInfo(&free, &total); r != 0 {
		return 0, 0, &DriverError{Op: "cuMemGetInfo", Code: r}
	}
	return free, total, nil
}

// Upload copies data into a new allocation, so the caller can drop data immediately.
func (c *Context) Upload(data []byte) (Buffer, error) {
	buf, err := c.Alloc(len(data))
	if err != nil {
		return Buffer{}, err
	}
	if err := c.CopyTo(buf, data); err != nil {
		if freeErr := c.Free(buf); freeErr != nil {
			return Buffer{}, errors.Join(err, freeErr)
		}
		return Buffer{}, err
	}
	return buf, nil
}

// CopyTo copies host bytes into buf. len(data) must not exceed buf.Size, and the copy is
// synchronous.
func (c *Context) CopyTo(buf Buffer, data []byte) error {
	if err := c.check("cuMemcpyHtoD"); err != nil {
		return err
	}
	if len(data) > buf.size {
		return fmt.Errorf("cuda: copy %d host bytes into a %d-byte buffer", len(data), buf.size)
	}
	if len(data) == 0 {
		return nil
	}
	if r := cuMemcpyHtoD(uint64(buf.ptr), unsafe.Pointer(&data[0]), uint64(len(data))); r != 0 {
		return &DriverError{Op: "cuMemcpyHtoD", Code: r}
	}
	runtime.KeepAlive(data)
	return nil
}

// CopyFrom copies device bytes from buf into dst. len(dst) must not exceed buf.Size, and the
// copy is synchronous.
func (c *Context) CopyFrom(buf Buffer, dst []byte) error {
	if err := c.check("cuMemcpyDtoH"); err != nil {
		return err
	}
	if len(dst) > buf.size {
		return fmt.Errorf("cuda: copy %d bytes from a %d-byte buffer", len(dst), buf.size)
	}
	if len(dst) == 0 {
		return nil
	}
	if r := cuMemcpyDtoH(unsafe.Pointer(&dst[0]), uint64(buf.ptr), uint64(len(dst))); r != 0 {
		return &DriverError{Op: "cuMemcpyDtoH", Code: r}
	}
	runtime.KeepAlive(dst)
	return nil
}

// AllocHost allocates page-locked host memory for asynchronous copies. The caller must call
// FreeHost from the same goroutine before the context is closed.
func (c *Context) AllocHost(nbytes int) (HostBuffer, error) {
	if err := c.check("cuMemHostAlloc"); err != nil {
		return HostBuffer{}, err
	}
	if nbytes <= 0 {
		return HostBuffer{}, fmt.Errorf("cuda: alloc host %d bytes: size must be positive", nbytes)
	}
	var ptr unsafe.Pointer
	if r := cuMemHostAlloc(&ptr, uintptr(nbytes), 0); r != 0 {
		return HostBuffer{}, &DriverError{Op: "cuMemHostAlloc", Code: r}
	}
	return HostBuffer{ptr: ptr, size: nbytes}, nil
}

// FreeHost releases a page-locked host allocation. It is a no-op for the zero HostBuffer.
func (c *Context) FreeHost(buf HostBuffer) error {
	if err := c.check("cuMemFreeHost"); err != nil {
		return err
	}
	if buf.ptr == nil {
		return nil
	}
	if r := cuMemFreeHost(buf.ptr); r != 0 {
		return &DriverError{Op: "cuMemFreeHost", Code: r}
	}
	return nil
}

// CopyToAsync enqueues a host-to-device copy of nbytes from pinned host memory on stream. The
// caller must synchronize the stream before relying on the device contents.
func (c *Context) CopyToAsync(stream *Stream, dst Buffer, src HostBuffer, nbytes int) error {
	if err := c.check("cuMemcpyHtoDAsync"); err != nil {
		return err
	}
	if stream == nil || stream.ctx != c {
		return fmt.Errorf("cuda: copy to device: stream belongs to another context")
	}
	if err := stream.check("cuMemcpyHtoDAsync"); err != nil {
		return err
	}
	if nbytes < 0 || nbytes > dst.Size() || nbytes > src.Size() {
		return fmt.Errorf("cuda: copy %d bytes from %d pinned into %d device bytes",
			nbytes, src.Size(), dst.Size())
	}
	if nbytes == 0 {
		return nil
	}
	if r := cuMemcpyHtoDAsync(uint64(dst.Ptr()), src.ptr, uint64(nbytes), stream.handle); r != 0 {
		return &DriverError{Op: "cuMemcpyHtoDAsync", Code: r}
	}
	return nil
}

// CopyFromAsync enqueues a device-to-host copy of nbytes into pinned host memory on stream. The
// caller must synchronize the stream before reading the host buffer.
func (c *Context) CopyFromAsync(stream *Stream, dst HostBuffer, src Buffer, nbytes int) error {
	if err := c.check("cuMemcpyDtoHAsync"); err != nil {
		return err
	}
	if stream == nil || stream.ctx != c {
		return fmt.Errorf("cuda: copy from device: stream belongs to another context")
	}
	if err := stream.check("cuMemcpyDtoHAsync"); err != nil {
		return err
	}
	if nbytes < 0 || nbytes > src.Size() || nbytes > dst.Size() {
		return fmt.Errorf("cuda: copy %d bytes from %d device into %d pinned bytes",
			nbytes, src.Size(), dst.Size())
	}
	if nbytes == 0 {
		return nil
	}
	if r := cuMemcpyDtoHAsync(dst.ptr, uint64(src.Ptr()), uint64(nbytes), stream.handle); r != 0 {
		return &DriverError{Op: "cuMemcpyDtoHAsync", Code: r}
	}
	return nil
}

// Free releases buf. A Buffer is invalid after Free, and freeing it twice is a driver error
// rather than a no-op, so the caller keeps the ownership rule.
func (c *Context) Free(buf Buffer) error {
	if err := c.check("cuMemFree"); err != nil {
		return err
	}
	if buf.ptr == 0 {
		return nil
	}
	if r := cuMemFree(uint64(buf.ptr)); r != 0 {
		return &DriverError{Op: "cuMemFree", Code: r}
	}
	return nil
}

// LoadPTX loads PTX source into a module and JIT-compiles it for the context's device.
//
// The image is copied and NUL-terminated here, because cuModuleLoadData reads a C string and
// the embedded PTX ends with a newline. Failures are DriverError, usually INVALID_IMAGE for
// bytes that are not PTX and UNSUPPORTED_PTX_VERSION for PTX newer than the driver.
func (c *Context) LoadPTX(ptx []byte) (*Module, error) {
	if err := c.check("cuModuleLoadData"); err != nil {
		return nil, err
	}
	if len(ptx) == 0 {
		return nil, errors.New("cuda: load PTX: empty image")
	}
	image := make([]byte, len(ptx)+1)
	copy(image, ptx)
	var handle uintptr
	if r := cuModuleLoadData(&handle, unsafe.Pointer(&image[0])); r != 0 {
		return nil, &DriverError{Op: "cuModuleLoadData", Code: r}
	}
	runtime.KeepAlive(image)
	return &Module{ctx: c, handle: handle}, nil
}

// Module is a loaded PTX module. Its kernels and the module itself are only valid while the
// context that loaded it is open.
type Module struct {
	ctx    *Context
	handle uintptr
}

// Kernel looks up one function in the module. The name is the function's name in the PTX, or
// for a C++ source file its mangled name; the embedded kernels are declared extern "C" so they
// keep the names in cuda.go.
func (m *Module) Kernel(name string) (*Kernel, error) {
	if err := m.ctx.check("cuModuleGetFunction"); err != nil {
		return nil, err
	}
	if m.handle == 0 {
		return nil, errors.New("cuda: kernel lookup: module is closed")
	}
	if name == "" {
		return nil, errors.New("cuda: kernel lookup: empty name")
	}
	cname := append([]byte(name), 0)
	var handle uintptr
	if r := cuModuleGetFunction(&handle, m.handle, &cname[0]); r != 0 {
		return nil, fmt.Errorf("cuda: kernel %q: %w", name, &DriverError{Op: "cuModuleGetFunction", Code: r})
	}
	runtime.KeepAlive(cname)
	return &Kernel{ctx: m.ctx, name: name, handle: handle}, nil
}

// Close unloads the module. Closing an already closed module returns nil.
func (m *Module) Close() error {
	if m.handle == 0 {
		return nil
	}
	if err := m.ctx.check("cuModuleUnload"); err != nil {
		return err
	}
	handle := m.handle
	m.handle = 0
	if r := cuModuleUnload(handle); r != 0 {
		return &DriverError{Op: "cuModuleUnload", Code: r}
	}
	return nil
}

// Kernel is one function in a loaded module. It has no Close of its own: the module owns the
// handle.
type Kernel struct {
	ctx    *Context
	handle uintptr
	name   string
}

// Launch runs the kernel over a grid of blocks.
//
// args holds one pointer per kernel parameter, in order, each pointing at that argument's
// value; the pointed-to values and args itself must stay alive for the duration of the call.
// The launch is asynchronous: call Context.Sync before reading the output. A zero component in
// grid or block is rejected here, before the driver can return an error that does not say
// which dimension was zero.
func (k *Kernel) Launch(grid, block Dim3, args []unsafe.Pointer) error {
	return k.launchOn(0, grid, block, args)
}

// LaunchOn is Launch on a non-default stream. Capturing a CUDA graph requires launches on a
// stream, so this is the entry point a graph prototype records; ordinary callers use Launch.
func (k *Kernel) LaunchOn(s *Stream, grid, block Dim3, args []unsafe.Pointer) error {
	if s == nil {
		return k.Launch(grid, block, args)
	}
	if s.ctx != k.ctx {
		return fmt.Errorf("cuda: launch %q: stream belongs to another context", k.name)
	}
	if err := s.check("cuLaunchKernel"); err != nil {
		return err
	}
	return k.launchOn(s.handle, grid, block, args)
}

func (k *Kernel) launchOn(stream uintptr, grid, block Dim3, args []unsafe.Pointer) error {
	if grid.X == 0 || grid.Y == 0 || grid.Z == 0 || block.X == 0 || block.Y == 0 || block.Z == 0 {
		return fmt.Errorf("cuda: launch %q: grid %+v and block %+v must have non-zero dimensions", k.name, grid, block)
	}
	if err := k.ctx.check("cuLaunchKernel"); err != nil {
		return err
	}
	var params unsafe.Pointer
	if len(args) > 0 {
		params = unsafe.Pointer(&args[0])
	}
	if r := cuLaunchKernel(k.handle,
		grid.X, grid.Y, grid.Z,
		block.X, block.Y, block.Z,
		0, stream, params, nil); r != 0 {
		return fmt.Errorf("cuda: launch %q: %w", k.name, &DriverError{Op: "cuLaunchKernel", Code: r})
	}
	runtime.KeepAlive(args)
	return nil
}

// Event is a CUDA event used by the opt-in prefill profiler. It belongs to the context that
// created it and must be recorded and read on that context's worker.
type Event struct {
	ctx    *Context
	handle uintptr
}

// NewEvent creates a timing event (the default, non-blocking flags).
func (c *Context) NewEvent() (*Event, error) {
	if c.handle == 0 {
		return nil, fmt.Errorf("cuda: new event: context is closed")
	}
	var h uintptr
	if r := cuEventCreate(&h, 0); r != 0 {
		return nil, fmt.Errorf("cuda: new event: %w", &DriverError{Op: "cuEventCreate", Code: r})
	}
	return &Event{ctx: c, handle: h}, nil
}

// Record enqueues the event on stream (nil means the default stream).
func (e *Event) Record(stream *Stream) error {
	if e.handle == 0 {
		return fmt.Errorf("cuda: record event: event is closed")
	}
	if stream != nil && stream.ctx != e.ctx {
		return fmt.Errorf("cuda: record event: stream belongs to another context")
	}
	var h uintptr
	if stream != nil {
		h = stream.handle
	}
	if r := cuEventRecord(e.handle, h); r != 0 {
		return fmt.Errorf("cuda: record event: %w", &DriverError{Op: "cuEventRecord", Code: r})
	}
	return nil
}

// Elapsed returns milliseconds from e to end. Both events must have completed.
func (e *Event) Elapsed(end *Event) (float32, error) {
	if e.handle == 0 || end == nil || end.handle == 0 {
		return 0, fmt.Errorf("cuda: event elapsed: event is closed")
	}
	var ms float32
	if r := cuEventElapsedTime(&ms, e.handle, end.handle); r != 0 {
		return 0, fmt.Errorf("cuda: event elapsed: %w", &DriverError{Op: "cuEventElapsedTime", Code: r})
	}
	return ms, nil
}

// Close destroys the event. It is idempotent.
func (e *Event) Close() error {
	if e.handle == 0 {
		return nil
	}
	h := e.handle
	e.handle = 0
	if r := cuEventDestroy(h); r != 0 {
		return fmt.Errorf("cuda: close event: %w", &DriverError{Op: "cuEventDestroy", Code: r})
	}
	return nil
}
