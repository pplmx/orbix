//go:build !linux || !amd64

package nccl

import "fmt"

// UniqueID is unavailable on this platform.
type UniqueID [128]byte

// Status is unavailable on this platform.
type Status int32

func (s Status) String() string { return fmt.Sprintf("ncclStatus(%d)", int32(s)) }

// Error is unavailable on this platform.
type Error struct {
	Op   string
	Code Status
}

func (e *Error) Error() string { return fmt.Sprintf("nccl: %s: %s", e.Op, e.Code) }

const (
	Float32 int32 = 7
	Sum     int32 = 0
)

// Available reports false: NCCL bindings are linux/amd64-only.
func Available() bool { return false }

// GetUniqueID reports the platform is unsupported.
func GetUniqueID() (UniqueID, error) {
	return UniqueID{}, fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// GroupStart reports the platform is unsupported.
func GroupStart() error { return fmt.Errorf("nccl: bindings are linux/amd64 only") }

// GroupEnd reports the platform is unsupported.
func GroupEnd() error { return fmt.Errorf("nccl: bindings are linux/amd64 only") }

// Comm has no NCCL representation on this platform.
type Comm struct{}

// InitRank reports the platform is unsupported.
func InitRank(int, int, UniqueID) (*Comm, error) {
	return nil, fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// Handle reports zero.
func (c *Comm) Handle() uintptr { return 0 }

// AllReduce reports the platform is unsupported.
func (c *Comm) AllReduce(uintptr, int, uintptr) error {
	return fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// AllGather reports the platform is unsupported.
func (c *Comm) AllGather(uintptr, uintptr, int, uintptr) error {
	return fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// Send reports the platform is unsupported.
func (c *Comm) Send(uintptr, int, int, uintptr) error {
	return fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// Recv reports the platform is unsupported.
func (c *Comm) Recv(uintptr, int, int, uintptr) error {
	return fmt.Errorf("nccl: bindings are linux/amd64 only")
}

// Close reports the platform is unsupported.
func (c *Comm) Close() error { return fmt.Errorf("nccl: bindings are linux/amd64 only") }
