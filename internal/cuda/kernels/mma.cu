// Single-warp int4 tensor-core numeric probe: one warp computes a 16x8xK GEMM with
// mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32. A arrives packed two s4 per byte (low nibble
// first) row-major, B as one signed byte per element; the kernel packs each lane's fragments from
// the PTX ISA row/column formulas, assuming the eight nibbles of a b32 are filled low-to-high from
// the first element. The test compares the result with a CPU int32 reference; it exists to pin
// those packing assumptions, not as a fast path. K must be a multiple of 64.
//
// Build: the `cuda-ptx` just recipe compiles this to mma.ptx next to the file. Only
// internal/cuda's tests embed it; the server binary does not.

namespace {

}  // namespace

extern "C" __global__ void orbix_int4_mma_tile(
    const unsigned char* __restrict__ a,
    const signed char* __restrict__ b,
    int* __restrict__ d,
    int kcols,
    int rows) {
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int rowBase = blockIdx.x * 16;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int k0 = 0; k0 < kcols; k0 += 64) {
        unsigned pa[4];
        for (int r = 0; r < 4; ++r) {
            unsigned packed = 0;
            for (int j = 0; j < 8; ++j) {
                const int i = r * 8 + j;
                int row = (i < 8 || (i >= 16 && i < 24)) ? group : group + 8;
                row += rowBase;
                int col = k0 + tid * 8 + (i & 7);
                if (i >= 16) {
                    col += 32;
                }
                if (row < rows) {
                    const unsigned char byte = a[row * (kcols / 2) + (col >> 1)];
                    const unsigned nib = (col & 1) ? (byte >> 4) : (byte & 0x0f);
                    packed |= (unsigned)nib << (4 * j);
                }
            }
            pa[r] = packed;
        }

        unsigned pb[2];
        for (int r = 0; r < 2; ++r) {
            unsigned packed = 0;
            for (int j = 0; j < 8; ++j) {
                const int i = r * 8 + j;
                const int row = k0 + tid * 8 + (i & 7) + (i >= 8 ? 32 : 0);
                const int col = group;
                packed |= (unsigned)(b[row * 8 + col] & 0x0f) << (4 * j);
            }
            pb[r] = packed;
        }

        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(pb[0]), "r"(pb[1]));
    }

    const int acc[4] = {d0, d1, d2, d3};
    for (int i = 0; i < 4; ++i) {
        const int row = rowBase + group + (i >= 2 ? 8 : 0);
        const int col = tid * 2 + (i & 1);
        if (row < rows) {
            d[row * 8 + col] = acc[i];
        }
    }
}
