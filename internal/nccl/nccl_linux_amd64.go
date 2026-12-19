//go:build linux && amd64

package nccl

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// UniqueID is ncclUniqueId: 128 opaque bytes.
type UniqueID [128]byte

// Status is ncclResult_t.
type Status int32

const (
	StatusSuccess          Status = 0
	StatusUnhandledCuda    Status = 1
	StatusSystem           Status = 2
	StatusInternal         Status = 3
	StatusInvalidArgument  Status = 4
	StatusInvalidUsage     Status = 5
	StatusNumRanks         Status = 6
	StatusInvalidDevice    Status = 7
	StatusInvalidOperation Status = 8
)

var statusNames = map[Status]string{
	StatusSuccess:          "ncclSuccess",
	StatusUnhandledCuda:    "ncclUnhandledCudaError",
	StatusSystem:           "ncclSystemError",
	StatusInternal:         "ncclInternalError",
	StatusInvalidArgument:  "ncclInvalidArgument",
	StatusInvalidUsage:     "ncclInvalidUsage",
	StatusNumRanks:         "ncclNumRanks",
	StatusInvalidDevice:    "ncclInvalidDevice",
	StatusInvalidOperation: "ncclInvalidOperation",
}

func (s Status) String() string {
	if name, ok := statusNames[s]; ok {
		return name
	}
	return fmt.Sprintf("ncclStatus(%d)", int32(s))
}

// Error is a failed NCCL call.
type Error struct {
	Op   string
	Code Status
}

func (e *Error) Error() string { return fmt.Sprintf("nccl: %s: %s", e.Op, e.Code) }

// Data types and reduction ops used by the TP path.
const (
	Float32 int32 = 7
	Sum     int32 = 0
)

var (
	loadOnce sync.Once
	loadErr  error

	ncclGetUniqueID          func(*UniqueID) Status
	ncclCommInitRankScalable func(*uintptr, int32, int32, int32, *UniqueID, unsafe.Pointer) Status
	ncclAllReduce            func(uintptr, uintptr, uintptr, int32, int32, uintptr, uintptr) Status
	ncclAllGather            func(uintptr, uintptr, uintptr, int32, uintptr, uintptr) Status
	ncclSend                 func(uintptr, uintptr, int32, int32, uintptr, uintptr) Status
	ncclRecv                 func(uintptr, uintptr, int32, int32, uintptr, uintptr) Status
	ncclGroupStart           func() Status
	ncclGroupEnd             func() Status
	ncclCommDestroy          func(uintptr) Status
)

func load() error {
	loadOnce.Do(func() {
		name := libraryPath()
		handle, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			loadErr = fmt.Errorf("nccl: dlopen %s: %w", name, err)
			return
		}
		symbols := []struct {
			name string
			fn   any
		}{
			{"ncclGetUniqueId", &ncclGetUniqueID},
			{"ncclCommInitRankScalable", &ncclCommInitRankScalable},
			{"ncclAllReduce", &ncclAllReduce},
			{"ncclAllGather", &ncclAllGather},
			{"ncclSend", &ncclSend},
			{"ncclRecv", &ncclRecv},
			{"ncclGroupStart", &ncclGroupStart},
			{"ncclGroupEnd", &ncclGroupEnd},
			{"ncclCommDestroy", &ncclCommDestroy},
		}
		for _, sym := range symbols {
			addr, err := purego.Dlsym(handle, sym.name)
			if err != nil {
				loadErr = fmt.Errorf("nccl: resolve %s: %w", sym.name, err)
				return
			}
			purego.RegisterFunc(sym.fn, addr)
		}
	})
	return loadErr
}

// libraryPath resolves NCCL the same way cublas resolves its library: an exact file wins, then
// the ORBIX_CUDA_LIB_DIR directory, then the system soname. NCCL is often installed outside the
// CUDA toolkit, so a container that mounts only libnccl needs no rebuild.
func libraryPath() string {
	if p := os.Getenv("ORBIX_NCCL_LIB"); p != "" {
		return p
	}
	if dir := os.Getenv("ORBIX_CUDA_LIB_DIR"); dir != "" {
		return filepath.Join(dir, "libnccl.so.2")
	}
	return "libnccl.so.2"
}

// Available reports whether libnccl.so.2 loads and its symbols resolve.
func Available() bool { return load() == nil }

// GetUniqueID returns a fresh communicator id. It does not require a current CUDA context.
func GetUniqueID() (UniqueID, error) {
	var id UniqueID
	if err := load(); err != nil {
		return id, err
	}
	if st := ncclGetUniqueID(&id); st != StatusSuccess {
		return id, &Error{Op: "ncclGetUniqueId", Code: st}
	}
	return id, nil
}

// Comm is one rank's NCCL communicator.
type Comm struct {
	handle uintptr
}

// InitRank creates the communicator for rank on the calling goroutine's CUDA context. It is
// collective: every rank must call it concurrently with the same id and nranks.
func InitRank(nranks, rank int, id UniqueID) (*Comm, error) {
	if err := load(); err != nil {
		return nil, err
	}
	if nranks < 2 || rank < 0 || rank >= nranks {
		return nil, fmt.Errorf("nccl: init rank %d of %d is invalid", rank, nranks)
	}
	var handle uintptr
	// ncclCommInitRankScalable takes a pointer to the id list, which avoids passing the 128-byte
	// ncclUniqueId struct by value through purego's ABI.
	if st := ncclCommInitRankScalable(&handle, int32(nranks), int32(rank), 1, &id, nil); st != StatusSuccess {
		return nil, &Error{Op: "ncclCommInitRankScalable", Code: st}
	}
	return &Comm{handle: handle}, nil
}

// Handle is the raw ncclComm_t.
func (c *Comm) Handle() uintptr { return c.handle }

// GroupStart opens a group of NCCL calls that are submitted together.
func GroupStart() error {
	if err := load(); err != nil {
		return err
	}
	if st := ncclGroupStart(); st != StatusSuccess {
		return &Error{Op: "ncclGroupStart", Code: st}
	}
	return nil
}

// GroupEnd closes a group opened by GroupStart.
func GroupEnd() error {
	if err := load(); err != nil {
		return err
	}
	if st := ncclGroupEnd(); st != StatusSuccess {
		return &Error{Op: "ncclGroupEnd", Code: st}
	}
	return nil
}

// AllReduce performs an in-place sum on the rank's stream.
func (c *Comm) AllReduce(buf uintptr, count int, stream uintptr) error {
	if c.handle == 0 {
		return fmt.Errorf("nccl: allreduce: communicator is closed")
	}
	if count < 0 {
		return fmt.Errorf("nccl: allreduce: negative count %d", count)
	}
	if st := ncclAllReduce(buf, buf, uintptr(count), Float32, Sum, c.handle, stream); st != StatusSuccess {
		return &Error{Op: "ncclAllReduce", Code: st}
	}
	return nil
}

// AllGather collects every rank's send buffer into recv, rank-major, on the rank's stream.
// send and recv must not overlap; count is the number of float32 values per rank.
func (c *Comm) AllGather(send, recv uintptr, count int, stream uintptr) error {
	if c.handle == 0 {
		return fmt.Errorf("nccl: allgather: communicator is closed")
	}
	if count < 0 {
		return fmt.Errorf("nccl: allgather: negative count %d", count)
	}
	if st := ncclAllGather(send, recv, uintptr(count), Float32, c.handle, stream); st != StatusSuccess {
		return &Error{Op: "ncclAllGather", Code: st}
	}
	return nil
}

// Send enqueues a float32 send to peer's matching Recv on the rank's stream. Multiple sends and
// receives between the ranks must be wrapped in GroupStart/GroupEnd, or NCCL may serialize the
// first call and deadlock on the matching receive.
func (c *Comm) Send(buf uintptr, count int, peer int, stream uintptr) error {
	if c.handle == 0 {
		return fmt.Errorf("nccl: send: communicator is closed")
	}
	if count < 0 || peer < 0 {
		return fmt.Errorf("nccl: send: invalid count %d or peer %d", count, peer)
	}
	if st := ncclSend(buf, uintptr(count), Float32, int32(peer), c.handle, stream); st != StatusSuccess {
		return &Error{Op: "ncclSend", Code: st}
	}
	return nil
}

// Recv enqueues a float32 receive from peer's matching Send on the rank's stream.
func (c *Comm) Recv(buf uintptr, count int, peer int, stream uintptr) error {
	if c.handle == 0 {
		return fmt.Errorf("nccl: recv: communicator is closed")
	}
	if count < 0 || peer < 0 {
		return fmt.Errorf("nccl: recv: invalid count %d or peer %d", count, peer)
	}
	if st := ncclRecv(buf, uintptr(count), Float32, int32(peer), c.handle, stream); st != StatusSuccess {
		return &Error{Op: "ncclRecv", Code: st}
	}
	return nil
}

// Close destroys the communicator. It is idempotent.
func (c *Comm) Close() error {
	if c.handle == 0 {
		return nil
	}
	handle := c.handle
	c.handle = 0
	if st := ncclCommDestroy(handle); st != StatusSuccess {
		return &Error{Op: "ncclCommDestroy", Code: st}
	}
	return nil
}
