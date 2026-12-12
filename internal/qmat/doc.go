// Package qmat multiplies a matrix whose weights stay in their GGUF block-quantized form,
// decoding each block inside the multiply.
//
// # Why this exists
//
// A quantized checkpoint's matrices dominate its memory, and widening them to float32 at load
// is what internal/llama used to do for every tensor. A widened weight is 4 bytes against
// 18/32 = 0.5625 for Q4_0 and 34/32 = 1.0625 for Q8_0, so the copy is 4/0.5625 = 7.11x and
// 4/1.0625 = 3.76x the encoded bytes respectively. A decode step reads every weight matrix once
// per token, so the widened copy is also the bytes that have to come from DRAM again on the next
// token. Keeping the blocks removes the resident copy; whether it also removes enough traffic to
// be faster is a measurement, and the answer is narrower than the memory result.
//
// To recompute a checkpoint's ratio, sum each tensor's encoded bytes against four bytes per
// element: `orbix model inspect --json` reports the byte count and dimensions, and the ratio is
// the two sums divided. Measured that way on Qwen2.5-0.5B Q4_0 (169 Q4_0, 1 Q8_0, 121 F32
// tensors): 422,782,464 encoded bytes against 2,520,669,696 widened, 5.96x overall, with the
// Q4_0 matrices alone at 7.11x.
//
// # What a fused multiply costs
//
// The decode is work the widened path does once at load, and this path does on every call. It is
// a good trade only while the weight read dominates over that decode work. That is the case for
// one sequence reading a large matrix, and -- once the dot products interleave their
// accumulators -- also for a batch: four activation rows' additions are independent, so the
// fused path keeps the weight read saving instead of serialising on one accumulator per row.
//
// Measured on Qwen2.5-0.5B Q4_0 on a 128-core EPYC 7742, 72-token prompt and 128 decode steps
// through DecodeStep, medians of three runs each: one sequence 20.71 tok/s fused against 19.24
// widened; eight sequences 51.61 against 46.63. The single-sequence result is a small gain, not
// the 1.3x the row routines show in isolation, because a decode step is a chain of 169
// projections and the small ones are bounded by the dispatch latency between them rather than by
// their arithmetic: an empty 128-part dispatch costs about 150 us (internal/kernel's dispatch
// benchmarks), which is the same order as several of the per-projection computations. Resident
// memory is unchanged by that: weight bytes 2,520,383,488 -> 422,496,256 (5.97x), RSS after load
// 2.99 GB -> 533 MB (5.61x), load 2.55 s -> 2.78 s.
//
// The decode command is
//
//	MODEL=<file.gguf> ORBIX_BENCH_WORKERS=128 go test -run '^$' \
//	  -bench BenchmarkDecodeStepQuantized -benchtime=2s -count=3 ./internal/llama/
//
// Add ORBIX_BENCH_BATCH=8 for the batched shape. The single-matrix comparison is
// BenchmarkMatVecQ4_0 against BenchmarkMatVecFloat32 in this package; the row routines are
// BenchmarkRowDot/Rows in internal/quant, and the batched loop orders are BenchmarkMulVariants.
//
// The batched multiply decodes a row into a buffer that cannot be shared between workers; the
// buffers come from a package-level pool keyed by row width, so a call reuses them instead of
// allocating one per worker. The single-sequence path needs no such buffer at all.
//
// # The numerical contract
//
// A fused multiply returns exactly the bits the widened path returns. That is not an
// approximation: each block is decoded into a float32 scratch buffer by the same decoder
// internal/quant uses at load, and the products are then accumulated in ascending p order, the
// order the kernel's scalar loop uses. Nothing is regrouped, so no addition is reassociated.
// Tests compare float32 bit patterns, not a tolerance; a "close enough" result here would be a
// different function.
//
// That rules out the faster form of a quantized dot product, which accumulates the integer
// codes and multiplies by the block scale once at the end. It roughly halves the arithmetic per
// weight and changes the last bits -- see internal/quant's qmatvec test for the measurement that
// compared the two. This package is the bit-exact one.
//
// # Where the format knowledge lives
//
// Nowhere in this package. It asks internal/quant for a BlockCodec and calls its decoder; the
// scale fields, nibble interleaving and K-quant bit planes stay in that package, which is the
// one checked byte for byte against ggml. A layout mistake cannot be introduced here because
// there is no layout read here.
//
// # Parallelism
//
// Splits are over independent outputs -- output rows for MatVec, output columns for
// MatMulTransposed -- and the reduction is never split, for the same reason internal/kernel
// never splits it: float32 addition is not associative. Within one worker, the row-dot paths
// interleave a group of four output rows and the batched path interleaves four activation rows,
// which is instruction-level parallelism: four independent accumulators, each still summing its
// own output in ascending weight order. The fan-out is asked of kernel.Runner.Parts, so this
// package inherits the kernel's measured crossover instead of carrying a second copy of the
// constants.
package qmat
