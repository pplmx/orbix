// Package cublas binds cuBLAS through purego for the opt-in FP32 projection fast path.
//
// It exists because the row-dot kernel in internal/cuda wins only for the output projection: one
// thread per output row leaves an A100 with a few active blocks on the 896-row matrices, and the
// measured full-upload decode was slower than the CPU session. cuBLAS is the vendor GEMM/GEMV
// implementation, which gives the fast path a batched GEMM and a GEMV over dequantized FP32
// weights. FP16 was measured and rejected for the small GEMVs in this workload.
//
// This is not a bit-exact path. FP32 weights and cuBLAS's internal accumulation order differ
// from quant.BlockCodec.DotRow, so results are compared with a tolerance; the exact row-dot path
// behind llama.Options.GPUDevice is unchanged and remains the default. The fast path is opt-in
// (`--gpu-fast`) and documented as non-bitwise in docs/performance.md.
//
// The handle is created on the goroutine that owns the CUDA context: cuBLAS uses the current
// context and, without an explicit stream, the legacy default stream. A caller must therefore
// keep the handle on that goroutine and close it before the context.
package cublas
