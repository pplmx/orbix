//go:build linux && amd64

package cuda

import _ "embed"

//go:embed kernels/rowdot.ptx
var rowDotPTX []byte

// RowDotPTX returns the embedded PTX image that defines Q4_0RowDotKernel and
// Q8_0RowDotKernel. It is compiled for compute_80 by `just cuda-ptx`; the driver JITs it for
// the device at load time, so a pre-sm_80 device reports CUDA_ERROR_NO_BINARY_FOR_GPU.
func RowDotPTX() []byte { return rowDotPTX }
