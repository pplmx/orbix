// Package nccl binds NCCL through purego for the tensor-parallel all-reduce.
//
// The prototype needs an in-place float32 sum across the TP ranks on each device. NCCL is the
// vendor collective library; this package deliberately exposes only the calls that path uses:
// get a unique communicator id, initialize one communicator per rank on the rank's own CUDA
// context/thread, all-reduce a device buffer on the rank's stream, and destroy the communicator.
//
// A communicator is created by the goroutine that owns the CUDA context (the qmat worker), so
// ncclCommInitRankScalable runs concurrently on all ranks; that collective initialization is why
// the caller dispatches it to every worker at once. NCCL is an optional runtime dependency: a
// machine without libnccl.so.2 reports the load error and the llama TP path falls back to its
// host all-reduce rather than silently using ranks that never initialised.
package nccl
