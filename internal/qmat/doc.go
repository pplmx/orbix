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
// Shared-input projections are one dispatch. Query, key and value read the same normalized
// activation, as do the feed-forward gate and up projections; MatVecMany takes the several
// matrices and one v, flattens their row groups, and schedules the combined set once. A decode
// step's projection count falls from 169 to 97, and the merged dispatch also spreads the small
// matrices' rows over all workers instead of running a 64-row projection on its own fan-out.
// The remaining barriers separate dependent projections (attention output, the down projection,
// the final logits) and cannot be merged without changing the model's data flow.
//
// Measured on Qwen2.5-0.5B Q4_0 on a 128-core EPYC 7742, 72-token prompt and 128 decode steps
// through DecodeStep, medians: one sequence 23.03-23.53 tok/s fused against 18.9-19.7 widened;
// the same checkpoint's unfused single-sequence build measured 20.26. Eight sequences improved to
// 54.55 against the widened path's 45.80 when the batched arm stopped taking a pool lock inside
// every worker. Batches of two and three, which used to trail the widened path by 21% and 10%,
// now lead it: 31.20 against 29.94 and 34.99 against 31.08 tok/s (before the batched arm changed,
// 22.02 and 27.58). A batch of three used to finish with one activation row on a single
// accumulator; the three-row arm removed it, and a batch of two decodes two weight rows per
// iteration for four accumulators. Five and six had the same problem one shape over: five ran a
// four-row group and a serial row, six a four-row group and a two-row one. The remainder is now
// partitioned as a five-row group for five and two three-row groups for six, the same split the
// five-row arm gives a remainder of five after longer runs (9 and 13), with 10 and 14 ending in
// two three-row groups; 12 and 16 are whole four-row groups and keep that arm. Batch 5 went from
// 42.88 to 47.49 tok/s (widened 39.38); batch 6 measured 49.06 against 42.75, its row-loop gain
// sitting inside the step's other costs. Every batch from one to eight now leads the widened
// path. Batches above eight were checked at 12 and 16: both are whole four-row groups, and the
// serial comparison put that partition ahead of three- and five-row groupings, so the rule stops
// at the sizes that actually have a remainder. Resident memory is unchanged by that: weight bytes 2,520,383,488 -> 422,496,256 (5.97x),
// RSS after load 2.99 GB -> 533 MB (5.61x), load 2.55 s -> 2.78 s.
//
// Four output rows at a time was also compared with one at a time for the single-sequence path on
// cold copies of the output projection, a rotating set larger than the last-level cache
// (BenchmarkDotRowsColdVocab): grouping stayed about 4% faster for both Q4_0 and Q8_0, so the
// package does not switch by matrix size.
//
// The decode command is
//
//	MODEL=<file.gguf> ORBIX_BENCH_WORKERS=128 go test -run '^$' \
//	  -bench BenchmarkDecodeStepQuantized -benchtime=2s -count=5 ./internal/llama/
//
// Add ORBIX_BENCH_BATCH=8 for the batched shape. The single-matrix comparison is
// BenchmarkMatVecQ4_0 against BenchmarkMatVecFloat32 in this package; the fused dispatch is
// BenchmarkMatVecMany, the row routines BenchmarkRowDot/Rows in internal/quant, the batched loop
// orders BenchmarkMulVariants, and the cold output-projection comparison
// BenchmarkDotRowsColdVocab.
//
// The batched multiply decodes a weight row into a buffer that cannot be shared between workers;
// each call takes one region from a package-level pool keyed by slot size, gives every worker a
// padded slice, and returns it when the dispatch joins. A two-row batch decodes two weight rows
// per iteration, so its slot holds two rows. The single-sequence path needs no such buffer.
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
// own output in ascending weight order. MatVecMany extends the same grouping across matrices
// that share an activation vector, so its dispatch covers several matrices' row groups at once.
// The fan-out is asked of kernel.Runner.Parts, so this package inherits the kernel's measured
// crossover instead of carrying a second copy of the constants. Capping it lower was measured on
// the single-sequence decode step: 96, 64, 48 and 32 parts each came out slower than the
// runner's 128 (23.0, 22.6, 22.4 and 21.5 tok/s against 23.3, medians of three). A projection's
// cost here is a fixed dispatch latency plus work spread over the parts, so removing parts takes
// parallelism away faster than it takes overhead away.
//
// # Optional device backend
//
// GPU runs encoded matrices on a CUDA device, through row-dot kernels, cuBLAS projections or
// the whole-layer device attention paths. It is additive: a matrix the caller did not upload
// reports handled == false and the caller runs the CPU arm it already had; formats the device
// does not implement stay on the CPU. The context is
// owned by one worker goroutine -- cuda.Context is bound to an OS thread -- so calls are jobs
// over a channel, and the upload happens once at load. No inference path in this package
// requires it; a Matrix that never sees a device behaves exactly as before. The dispatch cost is
// why internal/llama uploads only matrices above a measured size floor, and docs/performance.md
// has the comparison that chose it.
package qmat
