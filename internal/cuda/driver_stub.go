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
func Open(index int) (*Context, error) {
	return nil, fmt.Errorf("cuda: open device %d: %w", index, ErrUnsupported)
}

// Close reports ErrUnsupported.
func (c *Context) Close() error { return ErrUnsupported }

// DeviceIndex reports -1: no context can be opened on this platform.
func (c *Context) DeviceIndex() int { return -1 }

// Sync reports ErrUnsupported.
func (c *Context) Sync() error { return ErrUnsupported }

// Alloc reports ErrUnsupported.
func (c *Context) Alloc(int) (Buffer, error) { return Buffer{}, ErrUnsupported }

// Upload reports ErrUnsupported.
func (c *Context) Upload([]byte) (Buffer, error) { return Buffer{}, ErrUnsupported }

// CopyTo reports ErrUnsupported.
func (c *Context) CopyTo(Buffer, []byte) error { return ErrUnsupported }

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

// RowDotPTX is empty on this platform: there is no driver to load it into.
func RowDotPTX() []byte { return nil }
