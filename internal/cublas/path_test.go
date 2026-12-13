//go:build linux && amd64

package cublas

import (
	"path/filepath"
	"testing"
)

func TestLibraryPathEnv(t *testing.T) {
	t.Setenv("ORBIX_CUBLAS_LIB", "/opt/cuda/libcublas.so.12")
	if got := libraryPath(); got != "/opt/cuda/libcublas.so.12" {
		t.Fatalf("exact override = %q", got)
	}
	t.Setenv("ORBIX_CUBLAS_LIB", "")
	t.Setenv("ORBIX_CUDA_LIB_DIR", "/opt/cuda/lib64")
	if got, want := libraryPath(), filepath.Join("/opt/cuda/lib64", "libcublas.so.12"); got != want {
		t.Fatalf("dir override = %q, want %q", got, want)
	}
	t.Setenv("ORBIX_CUDA_LIB_DIR", "")
	if got := libraryPath(); got != "libcublas.so.12" {
		t.Fatalf("default = %q", got)
	}
}
