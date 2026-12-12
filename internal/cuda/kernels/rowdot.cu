// Row dot products for Q4_0 and Q8_0, one thread per output row.
//
// The arithmetic order is a contract, not an implementation detail: internal/quant's
// BlockCodec.DotRow is the reference, and the caller requires bit-identical results. Three
// consequences follow, and each one is load-bearing:
//
//   - blocks run in ascending order and, inside a Q4_0 block, the low nibbles of all 16 bytes
//     before the high nibbles. That is the order the CPU decoder writes the 32 weights in.
//   - every multiply and add goes through __fmul_rn/__fadd_rn, and the file is compiled with
//     -fmad=false (see the `cuda-ptx` recipe). Without both, nvcc may contract mul+add into an
//     fma and round once instead of twice, which moves the last bits.
//   - each product is (q * d) * v, not q * (d * v): the CPU expression is float32(q)*d*v and
//     Go evaluates it left to right.
//
// The block scale is binary16. __half2float is exact for every finite half, while NaN payloads
// are not preserved -- f16.ToFloat32 on the CPU side does preserve them, so the contract covers
// finite weights only, which is what a quantized checkpoint stores.
//
// Rebuild the embedded PTX with `just cuda-ptx` after editing this file. The repository commits
// the .ptx so a machine without the CUDA toolkit can still build and run the bindings.

#include <cuda_fp16.h>

namespace {

constexpr int kQ4_0Block = 32;
constexpr int kQ4_0Bytes = 18;
constexpr int kQ8_0Block = 32;
constexpr int kQ8_0Bytes = 34;

}  // namespace

// args: encoded rows (row-major), float32 vector, float32 output, rows, columns
extern "C" __global__ void orbix_q4_0_dot_rows(
    const unsigned char* __restrict__ rows,
    const float* __restrict__ v,
    float* __restrict__ out,
    int nrows,
    int ncols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const int blocks = ncols / kQ4_0Block;
    const unsigned char* rowp = rows + static_cast<size_t>(row) * static_cast<size_t>(blocks) * kQ4_0Bytes;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = rowp + static_cast<size_t>(b) * kQ4_0Bytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float* vb = v + static_cast<size_t>(b) * kQ4_0Block;
#pragma unroll
        for (int j = 0; j < kQ4_0Block / 2; ++j) {
            const float q = static_cast<float>(static_cast<int>(blk[2 + j] & 0x0f) - 8);
            sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(q, d), vb[j]));
        }
#pragma unroll
        for (int j = 0; j < kQ4_0Block / 2; ++j) {
            const float q = static_cast<float>(static_cast<int>(blk[2 + j] >> 4) - 8);
            sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(q, d), vb[kQ4_0Block / 2 + j]));
        }
    }
    out[row] = sum;
}

// args: encoded rows (row-major), float32 vector, float32 output, rows, columns
extern "C" __global__ void orbix_q8_0_dot_rows(
    const unsigned char* __restrict__ rows,
    const float* __restrict__ v,
    float* __restrict__ out,
    int nrows,
    int ncols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const int blocks = ncols / kQ8_0Block;
    const unsigned char* rowp = rows + static_cast<size_t>(row) * static_cast<size_t>(blocks) * kQ8_0Bytes;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = rowp + static_cast<size_t>(b) * kQ8_0Bytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float* vb = v + static_cast<size_t>(b) * kQ8_0Block;
#pragma unroll
        for (int j = 0; j < kQ8_0Block; ++j) {
            const float q = static_cast<float>(static_cast<int>(static_cast<signed char>(blk[2 + j])));
            sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(q, d), vb[j]));
        }
    }
    out[row] = sum;
}
