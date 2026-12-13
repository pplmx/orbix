//go:build linux && amd64

package nccl

import (
	"path/filepath"
	"testing"
)

func TestLibraryPathEnv(t *testing.T) {
	t.Setenv("ORBIX_NCCL_LIB", "/opt/nccl/libnccl.so.2")
	if got := libraryPath(); got != "/opt/nccl/libnccl.so.2" {
		t.Fatalf("exact override = %q", got)
	}
	t.Setenv("ORBIX_NCCL_LIB", "")
	t.Setenv("ORBIX_CUDA_LIB_DIR", "/opt/nccl")
	if got, want := libraryPath(), filepath.Join("/opt/nccl", "libnccl.so.2"); got != want {
		t.Fatalf("dir override = %q, want %q", got, want)
	}
	t.Setenv("ORBIX_CUDA_LIB_DIR", "")
	if got := libraryPath(); got != "libnccl.so.2" {
		t.Fatalf("default = %q", got)
	}
}
