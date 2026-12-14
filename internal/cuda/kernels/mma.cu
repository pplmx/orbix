// Single-warp int4 tensor-core numeric probe: one warp computes a 16x8xK GEMM with
// mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32, one mma per 64-wide K tile, and applies a
// per-row per-tile FP32 scale after each tile. A is packed two s4 per byte (low nibble first)
// row-major; B is one signed byte per s4; scale is [rows][K/64]; D is FP32 [rows][8].
//
// The scale step is what a Q4_0-style group scale needs: the mma's K reduction would otherwise
// mix differently-scaled groups. It costs a second accumulation path (FP32) on top of the mma.
//
// This is a layout/numerics probe, not a fast path. K must be a multiple of 64. The test compares
// the result with a CPU float32 reference over the same dequantized weights.

extern "C" __global__ void orbix_int4_mma_tile(
    const unsigned char* __restrict__ a,
    const signed char* __restrict__ b,
    const float* __restrict__ scale,
    float* __restrict__ d,
    int kcols,
    int rows) {
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int rowBase = blockIdx.x * 16;
    const int tiles = kcols / 64;
    const int row0 = rowBase + group;
    const int row1 = row0 + 8;

    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) {
        const int k0 = tile * 64;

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

        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
            : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(pb[0]), "r"(pb[1]));

        const float s0 = row0 < rows ? scale[row0 * tiles + tile] : 0.0f;
        const float s1 = row1 < rows ? scale[row1 * tiles + tile] : 0.0f;
        out0 += s0 * (float)t0;
        out1 += s0 * (float)t1;
        out2 += s1 * (float)t2;
        out3 += s1 * (float)t3;
    }

    if (row0 < rows) {
        d[row0 * 8 + tid * 2] = out0;
        d[row0 * 8 + tid * 2 + 1] = out1;
    }
    if (row1 < rows) {
        d[row1 * 8 + tid * 2] = out2;
        d[row1 * 8 + tid * 2 + 1] = out3;
    }
}

// Split-K variant: blockIdx.y selects a disjoint subset of the K tiles and the partial results are
// added into D with FP32 atomics. D must be zeroed before the launch. This is the first answer to
// the down projection's serial 76-tile loop; it is still one warp per 16-row tile, no shared-memory
// reduction, and the atomic order makes the result non-deterministic at the last bits.
extern "C" __global__ void orbix_int4_mma_tile_splitk(
    const unsigned char* __restrict__ a,
    const signed char* __restrict__ b,
    const float* __restrict__ scale,
    float* __restrict__ d,
    int kcols,
    int rows,
    int ksplit) {
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int rowBase = blockIdx.x * 16;
    const int tiles = kcols / 64;
    const int row0 = rowBase + group;
    const int row1 = row0 + 8;

    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    for (int tile = blockIdx.y; tile < tiles; tile += ksplit) {
        const int k0 = tile * 64;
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
        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
            : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(pb[0]), "r"(pb[1]));
        const float s0 = row0 < rows ? scale[row0 * tiles + tile] : 0.0f;
        const float s1 = row1 < rows ? scale[row1 * tiles + tile] : 0.0f;
        out0 += s0 * (float)t0;
        out1 += s0 * (float)t1;
        out2 += s1 * (float)t2;
        out3 += s1 * (float)t3;
    }
    if (row0 < rows) {
        atomicAdd(&d[row0 * 8 + tid * 2], out0);
        atomicAdd(&d[row0 * 8 + tid * 2 + 1], out1);
    }
    if (row1 < rows) {
        atomicAdd(&d[row1 * 8 + tid * 2], out2);
        atomicAdd(&d[row1 * 8 + tid * 2 + 1], out3);
    }
}

// N-tile variant: the same 16-row output block serves up to eight 8-column activation tiles, so
// one A fragment load feeds 64 batch columns. This is the prefill-side question -- whether the
// int4 kernel can amortize its fragment/scale work when N is large. B is [kcols][ncols] s8, D is
// [rows][ncols] f32; one warp per row tile, no split-K.
extern "C" __global__ void orbix_int4_mma_tile_n(
    const unsigned char* __restrict__ a,
    const signed char* __restrict__ b,
    const float* __restrict__ scale,
    float* __restrict__ d,
    int kcols,
    int ncols,
    int rows) {
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int rowBase = blockIdx.x * 16;
    const int tiles = kcols / 64;
    const int ntiles = ncols / 8;
    const int row0 = rowBase + group;
    const int row1 = row0 + 8;

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    for (int tile = 0; tile < tiles; ++tile) {
        const int k0 = tile * 64;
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
        for (int nt = 0; nt < ntiles; ++nt) {
            unsigned pb[2];
            for (int r = 0; r < 2; ++r) {
                unsigned packed = 0;
                for (int j = 0; j < 8; ++j) {
                    const int i = r * 8 + j;
                    const int row = k0 + tid * 8 + (i & 7) + (i >= 8 ? 32 : 0);
                    const int col = nt * 8 + group;
                    packed |= (unsigned)(b[row * ncols + col] & 0x0f) << (4 * j);
                }
                pb[r] = packed;
            }
            int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
                : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(pb[0]), "r"(pb[1]));
            const float s0 = row0 < rows ? scale[row0 * tiles + tile] : 0.0f;
            const float s1 = row1 < rows ? scale[row1 * tiles + tile] : 0.0f;
            o0[nt] += s0 * (float)t0;
            o1[nt] += s0 * (float)t1;
            o2[nt] += s1 * (float)t2;
            o3[nt] += s1 * (float)t3;
        }
    }
    for (int nt = 0; nt < ntiles; ++nt) {
        const int col = nt * 8 + tid * 2;
        if (row0 < rows) {
            d[row0 * ncols + col] = o0[nt];
            d[row0 * ncols + col + 1] = o1[nt];
        }
        if (row1 < rows) {
            d[row1 * ncols + col] = o2[nt];
            d[row1 * ncols + col + 1] = o3[nt];
        }
    }
}
