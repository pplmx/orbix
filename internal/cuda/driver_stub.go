//go:build !linux || !amd64

package cuda

import (
	"fmt"
	"unsafe"
)

// This file is the whole package on every platform without driver bindings. It exists so the
// CLI and the cross-build matrix keep compiling: cmd/orbix calls Available and Devices from
// gpu-info, and a Windows or darwin binary must fail at run time with a sentence, not at build
// time with an unresolved symbol.

// Available always reports false: no bindings are compiled for this platform.
func Available() bool { return false }

// DriverVersion reports ErrUnsupported.
func DriverVersion() (int, error) { return 0, ErrUnsupported }

// Devices reports ErrUnsupported.
func Devices() ([]Device, error) { return nil, ErrUnsupported }

// Context has no driver representation on this platform.
type Context struct{}

// Open reports ErrUnsupported.
func OpenPrimary(index int) (*Context, error) { return nil, ErrUnsupported }

func Open(index int) (*Context, error) {
	return nil, fmt.Errorf("cuda: open device %d: %w", index, ErrUnsupported)
}

// MakeCurrent reports ErrUnsupported.
func (c *Context) MakeCurrent() error { return ErrUnsupported }

// Close reports ErrUnsupported.
func (c *Context) Close() error { return ErrUnsupported }

// DeviceIndex reports -1: no context can be opened on this platform.
func (c *Context) DeviceIndex() int { return -1 }

// Sync reports ErrUnsupported.
func (c *Context) Sync() error { return ErrUnsupported }

// Alloc reports ErrUnsupported.
func (c *Context) Alloc(int) (Buffer, error) { return Buffer{}, ErrUnsupported }

// MemInfo reports ErrUnsupported.
func (c *Context) MemInfo() (free, total uint64, err error) { return 0, 0, ErrUnsupported }

// Upload reports ErrUnsupported.
func (c *Context) Upload([]byte) (Buffer, error) { return Buffer{}, ErrUnsupported }

// CopyTo reports ErrUnsupported.
func (c *Context) CopyTo(Buffer, []byte) error { return ErrUnsupported }

// AllocHost reports ErrUnsupported.
func (c *Context) AllocHost(int) (HostBuffer, error) { return HostBuffer{}, ErrUnsupported }

// FreeHost reports ErrUnsupported.
func (c *Context) FreeHost(HostBuffer) error { return ErrUnsupported }

// CopyToAsync reports ErrUnsupported.
func (c *Context) CopyToAsync(*Stream, Buffer, HostBuffer, int) error { return ErrUnsupported }

// CopyFromAsync reports ErrUnsupported.
func (c *Context) CopyFromAsync(*Stream, HostBuffer, Buffer, int) error { return ErrUnsupported }

// CopyFrom reports ErrUnsupported.
func (c *Context) CopyFrom(Buffer, []byte) error { return ErrUnsupported }

// Free reports ErrUnsupported.
func (c *Context) Free(Buffer) error { return ErrUnsupported }

// LoadPTX reports ErrUnsupported.
func (c *Context) LoadPTX([]byte) (*Module, error) { return nil, ErrUnsupported }

// Module has no driver representation on this platform.
type Module struct{}

// Kernel reports ErrUnsupported.
func (m *Module) Kernel(string) (*Kernel, error) { return nil, ErrUnsupported }

// Close reports ErrUnsupported.
func (m *Module) Close() error { return ErrUnsupported }

// Kernel has no driver representation on this platform.
type Kernel struct{}

// Launch reports ErrUnsupported.
func (k *Kernel) Launch(Dim3, Dim3, []unsafe.Pointer) error { return ErrUnsupported }

// LaunchOn reports ErrUnsupported.
func (k *Kernel) LaunchOn(*Stream, Dim3, Dim3, []unsafe.Pointer) error { return ErrUnsupported }

// Stream has no driver representation on this platform.
type Stream struct{}

// NewStream reports ErrUnsupported.
func (c *Context) NewStream() (*Stream, error) { return nil, ErrUnsupported }

// Handle reports zero on this platform.
func (s *Stream) Handle() uintptr { return 0 }

// Sync reports ErrUnsupported.
func (s *Stream) Sync() error { return ErrUnsupported }

// BeginCapture reports ErrUnsupported.
func (s *Stream) BeginCapture() error { return ErrUnsupported }

// EndCapture reports ErrUnsupported.
func (s *Stream) EndCapture() (*Graph, error) { return nil, ErrUnsupported }

// Close reports ErrUnsupported.
func (s *Stream) Close() error { return ErrUnsupported }

// Graph has no driver representation on this platform.
type Graph struct{}

// Instantiate reports ErrUnsupported.
func (g *Graph) Instantiate() (*GraphExec, error) { return nil, ErrUnsupported }

// Close reports ErrUnsupported.
func (g *Graph) Close() error { return ErrUnsupported }

// GraphExec has no driver representation on this platform.
type GraphExec struct{}

// Launch reports ErrUnsupported.
func (e *GraphExec) Launch(*Stream) error { return ErrUnsupported }

// Close reports ErrUnsupported.
func (e *GraphExec) Close() error { return ErrUnsupported }

// RowDotPTX is empty on this platform: there is no driver to load it into.
func RowDotPTX() []byte { return nil }

// AttentionPTX is empty on this platform: there is no driver to load it into.
func AttentionPTX() []byte { return nil }

// Event has no driver representation on this platform.
type Event struct{}

// NewEvent reports ErrUnsupported.
func (c *Context) NewEvent() (*Event, error) { return nil, ErrUnsupported }

// Record reports ErrUnsupported.
func (e *Event) Record(*Stream) error { return ErrUnsupported }

// Elapsed reports ErrUnsupported.
func (e *Event) Elapsed(*Event) (float32, error) { return 0, ErrUnsupported }

// Close reports ErrUnsupported.
func (e *Event) Close() error { return ErrUnsupported }
