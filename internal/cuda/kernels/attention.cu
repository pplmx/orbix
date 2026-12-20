// Decode-attention kernels for the device-KV path. They keep one sequence's q/k/v and KV cache
// on the device; the softmax and weighted sum use float32 and are compared with the CPU path
// under a tolerance, not bit for bit.
//
// Layouts:
//   qkv     [qdim | kvdim | kvdim] float32, q then k then v
//   kcache  [kvHeads][maxPos][headDim] float32
//   vcache  same shape
//   scores  [heads][maxPos] float32
//   out     [heads*headDim] float32

extern "C" __global__ void qkv_bias(float* qkv,
                                    const float* qbias,
                                    const float* kbias,
                                    const float* vbias,
                                    int qdim, int kvdim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < qdim) {
        qkv[i] += qbias[i];
    } else if (i < qdim + kvdim) {
        qkv[i] += kbias[i - qdim];
    } else if (i < qdim + 2 * kvdim) {
        qkv[i] += vbias[i - qdim - kvdim];
    }
}

// rope_qk rotates q and k for one position. neox selects the NEOX pairing (k, half+k) over the
// adjacent pairing (2k, 2k+1); dims past ropeDim are left alone, matching rope.apply.
extern "C" __global__ void rope_qk(float* q, float* k,
                                   const float* cos,
                                   const float* sin,
                                   int heads, int kvHeads, int headDim,
                                   int ropeDim, int neox) {
    int half = ropeDim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (heads + kvHeads) * half) {
        return;
    }
    int part = idx / half;
    int kk = idx % half;
    int i0 = neox ? kk : 2 * kk;
    int i1 = neox ? half + kk : 2 * kk + 1;
    float* x = part < heads ? q + part * headDim : k + (part - heads) * headDim;
    float x0 = x[i0];
    float x1 = x[i1];
    x[i0] = x0 * cos[kk] - x1 * sin[kk];
    x[i1] = x0 * sin[kk] + x1 * cos[kk];
}

extern "C" __global__ void kv_append(const float* k, const float* v,
                                     float* kcache, float* vcache,
                                     int kvHeads, int headDim, int maxPos, int pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = kvHeads * headDim;
    if (i >= n) {
        return;
    }
    int h = i / headDim;
    int d = i % headDim;
    long long dst = ((long long)h * maxPos + pos) * headDim + d;
    kcache[dst] = k[i];
    vcache[dst] = v[i];
}

// attention_decode runs one block per head. Threads cooperatively compute the scores and the
// softmax sum; thread d then accumulates output dimension d over all positions. This is the
// simplest shape that keeps a head's arithmetic in one block; it is not a tensor-core kernel.
extern "C" __global__ void attention_decode(const float* q,
                                            const float* kcache,
                                            const float* vcache,
                                            float* scores,
                                            float* out,
                                            int heads, int kvHeads, int headDim,
                                            int maxPos, int npos, int group, float scale,
                                            int qHeadStart, float softcap, int window) {
    int h = blockIdx.x;
    if (h >= heads) {
        return;
    }
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int kv = (qHeadStart + h) / group;
    const float* qh = q + h * headDim;
    const float* kh = kcache + (long long)kv * maxPos * headDim;
    const float* vh = vcache + (long long)kv * maxPos * headDim;
    float* sh = scores + (long long)h * maxPos;
    // A positive window keeps only the most recent positions; 0 means the full context.
    int first = (window > 0 && npos > window) ? npos - window : 0;

    float localMax = -INFINITY;
    for (int p = first + tid; p < npos; p += nthreads) {
        const float* kp = kh + (long long)p * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) {
            dot += qh[d] * kp[d];
        }
        dot *= scale;
        if (softcap > 0.0f) {
            dot = softcap * tanhf(dot / softcap);
        }
        sh[p] = dot;
        if (dot > localMax) {
            localMax = dot;
        }
    }
    __shared__ float red[256];
    red[tid] = localMax;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride && red[tid + stride] > red[tid]) {
            red[tid] = red[tid + stride];
        }
        __syncthreads();
    }
    float maxv = red[0];

    float localSum = 0.0f;
    for (int p = first + tid; p < npos; p += nthreads) {
        float e = __expf(sh[p] - maxv);
        sh[p] = e;
        localSum += e;
    }
    red[tid] = localSum;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        __syncthreads();
    }
    float invSum = 1.0f / red[0];
    __syncthreads();
    if (tid < headDim) {
        float acc = 0.0f;
        for (int p = first; p < npos; ++p) {
            acc += sh[p] * invSum * vh[(long long)p * headDim + tid];
        }
        out[h * headDim + tid] = acc;
    }
}



// kv_append_batch copies one token's K/V for every sequence in a batch into its own KV slot.
// blockIdx.y selects the sequence; seqs and poses are device int32 arrays. qkv rows are
// [n, qStride] with q at offset qdim, then k and v.
extern "C" __global__ void kv_append_batch(const float* qkv, float* kcache, float* vcache,
                                           const int* seqs, const int* poses,
                                           int n, int qStride, int qdim,
                                           int kvHeads, int headDim, int maxPos) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long perSeq = (long long)kvHeads * headDim;
    if (idx >= (long long)n * perSeq) {
        return;
    }
    int si = (int)(idx / perSeq);
    int i = (int)(idx % perSeq);
    int h = i / headDim;
    int d = i % headDim;
    int seq = seqs[si];
    int pos = poses[si];
    long long dst = ((long long)seq * kvHeads + h) * maxPos * headDim + (long long)pos * headDim + d;
    const float* row = qkv + (long long)si * qStride;
    kcache[dst] = row[qdim + h * headDim + d];
    vcache[dst] = row[qdim + kvHeads * headDim + h * headDim + d];
}

// attention_decode_batch is attention_decode for n independent sequences in one launch. blockIdx.y
// selects the sequence; each sequence has its own Q row, KV cache slot, scores scratch and
// output row. seqs, poses and npos are device arrays of n int32 values (the sequence slot, its
// current position, and position+1), so the host issues one launch per layer instead of n.
extern "C" __global__ void attention_decode_batch(const float* q,
                                                  const float* kcache,
                                                  const float* vcache,
                                                  float* scores,
                                                  float* out,
                                                  const int* seqs,
                                                  const int* nposArr,
                                                  int n, int qStride,
                                                  int heads, int kvHeads, int headDim,
                                                  int maxPos, int group, float scale,
                                                  int qHeadStart, float softcap, int window) {
    int si = blockIdx.y;
    int h = blockIdx.x;
    if (si >= n || h >= heads) {
        return;
    }
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int seq = seqs[si];
    int npos = nposArr[si];
    int kv = (qHeadStart + h) / group;
    const float* qh = q + (long long)si * qStride + h * headDim;
    long long seqOff = (long long)seq * kvHeads * maxPos * headDim;
    const float* kh = kcache + seqOff + (long long)kv * maxPos * headDim;
    const float* vh = vcache + seqOff + (long long)kv * maxPos * headDim;
    float* sh = scores + ((long long)si * heads + h) * maxPos;
    int first = (window > 0 && npos > window) ? npos - window : 0;

    float localMax = -INFINITY;
    for (int p = first + tid; p < npos; p += nthreads) {
        const float* kp = kh + (long long)p * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) {
            dot += qh[d] * kp[d];
        }
        dot *= scale;
        if (softcap > 0.0f) {
            dot = softcap * tanhf(dot / softcap);
        }
        sh[p] = dot;
        if (dot > localMax) {
            localMax = dot;
        }
    }
    __shared__ float red[256];
    red[tid] = localMax;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride && red[tid + stride] > red[tid]) {
            red[tid] = red[tid + stride];
        }
        __syncthreads();
    }
    float maxv = red[0];

    float localSum = 0.0f;
    for (int p = first + tid; p < npos; p += nthreads) {
        float e = __expf(sh[p] - maxv);
        sh[p] = e;
        localSum += e;
    }
    red[tid] = localSum;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        __syncthreads();
    }
    float invSum = 1.0f / red[0];
    __syncthreads();
    if (tid < headDim) {
        float acc = 0.0f;
        for (int p = first; p < npos; ++p) {
            acc += sh[p] * invSum * vh[(long long)p * headDim + tid];
        }
        out[((long long)si * heads + h) * headDim + tid] = acc;
    }
}

// silu_mul applies the gated feed-forward activation in place: the buffer is [gate | up] and the
// first half becomes silu(gate) * up. It runs between the gate/up and down cuBLAS calls, so the
// only host copy in the FFN segment is the normalised input and the down output.
extern "C" __global__ void silu_mul(float* gate_up, int ffn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ffn) {
        return;
    }
    float g = gate_up[i];
    float silu = g / (1.0f + __expf(-g));
    gate_up[i] = silu * gate_up[ffn + i];
}

// qk_norm_rows applies Qwen3's per-head RMSNorm to every query and key head in place. The qkv
// buffer is [rows, qStride] with q at offset 0 (qHeads heads), k at qHeads*headDim (kvHeads
// heads) and v after; only q and k are normalized, with one shared weight vector per layer.
// Each block owns one (row, head) pair.
extern "C" __global__ void qk_norm_rows(float* qkv, const float* qWeight, const float* kWeight,
                                        int rows, int qHeads, int kvHeads, int headDim,
                                        int qStride, float eps) {
    long long idx = (long long)blockIdx.x;
    long long total = (long long)rows * (qHeads + kvHeads);
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / (qHeads + kvHeads));
    int h = (int)(idx % (qHeads + kvHeads));
    float* x;
    const float* weight;
    if (h < qHeads) {
        x = qkv + (long long)r * qStride + (long long)h * headDim;
        weight = qWeight;
    } else {
        x = qkv + (long long)r * qStride + (long long)qHeads * headDim + (long long)(h - qHeads) * headDim;
        weight = kWeight;
    }
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float ss = 0.0f;
    for (int i = tid; i < headDim; i += nthreads) {
        float v = x[i];
        ss += v * v;
    }
    __shared__ float red[256];
    red[tid] = ss;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        __syncthreads();
    }
    float scale = rsqrtf(red[0] / headDim + eps);
    for (int i = tid; i < headDim; i += nthreads) {
        x[i] = x[i] * scale * weight[i];
    }
}

// gelu_mul is silu_mul with Gemma's tanh-approximated GELU: the gate half of [gate | up]
// becomes gelu(gate) * up. The constants match kernel.GELU (sqrt(2/pi), 0.044715).
extern "C" __global__ void gelu_mul(float* gate_up, int ffn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ffn) {
        return;
    }
    float g = gate_up[i];
    float f = (float)g;
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (f + 0.044715f * f * f * f)));
    gate_up[i] = gelu * gate_up[ffn + i];
}

// gelu_mul_rows is gelu_mul for a batch of rows: input [gateUp] is [rows, 2*ffn] and the
// result [rows, ffn] is written to gateOut.
extern "C" __global__ void gelu_mul_rows(const float* gateUp, float* gateOut, int rows, int ffn) {
    long long total = (long long)rows * ffn;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / ffn);
    int j = (int)(idx % ffn);
    float g = gateUp[(long long)r * 2 * ffn + j];
    float u = gateUp[(long long)r * 2 * ffn + ffn + j];
    float f = (float)g;
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (f + 0.044715f * f * f * f)));
    gateOut[idx] = gelu * u;
}

// rmsnorm computes one row's RMS normalisation with the same maths as kernel.RMSNorm:
// mean of squares over the hidden width, rsqrt(mean + eps), then scale by the weight. One block
// per row; the reduction order is not the CPU's, so the whole-layer path stays tolerance-based.
extern "C" __global__ void rmsnorm(const float* x, const float* weight, float* out,
                                   int hidden, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (long long)row * hidden;
    float* orow = out + (long long)row * hidden;
    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    __shared__ float red[256];
    red[tid] = ss;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        __syncthreads();
    }
    float scale = rsqrtf(red[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        orow[i] = xr[i] * scale * weight[i];
    }
}

extern "C" __global__ void residual_add(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i];
    }
}

// qkv_bias_rows adds the three projection biases to every row of a [rows, qdim+2*kvdim] buffer.
extern "C" __global__ void qkv_bias_rows(float* qkv, const float* qbias, const float* kbias,
                                         const float* vbias, int rows, int qdim, int kvdim) {
    long long total = (long long)rows * (qdim + 2 * kvdim);
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int col = (int)(idx % (qdim + 2 * kvdim));
    if (col < qdim) {
        qkv[idx] += qbias[col];
    } else if (col < qdim + kvdim) {
        qkv[idx] += kbias[col - qdim];
    } else {
        qkv[idx] += vbias[col - qdim - kvdim];
    }
}

// rope_qk_rows rotates every row of q/k with that row's cos/sin table. The cos/sin arrays are
// [rows, ropeDim/2], matching the per-position tables the llama layer already computes.
extern "C" __global__ void rope_qk_rows(float* qkv, const float* cos, const float* sin,
                                        int rows, int heads, int kvHeads, int headDim,
                                        int ropeDim, int neox, int qStride) {
    int half = ropeDim / 2;
    long long total = (long long)rows * (heads + kvHeads) * half;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int kk = (int)(idx % half);
    long long rest = idx / half;
    int part = (int)(rest % (heads + kvHeads));
    int row = (int)(rest / (heads + kvHeads));
    int i0 = neox ? kk : 2 * kk;
    int i1 = neox ? half + kk : 2 * kk + 1;
    float* x;
    if (part < heads) {
        x = qkv + (long long)row * qStride + (long long)part * headDim;
    } else {
        x = qkv + (long long)row * qStride + (long long)heads * headDim + (long long)(part - heads) * headDim;
    }
    int table = row * half + kk;
    float c = cos[table], s = sin[table];
    float x0 = x[i0], x1 = x[i1];
    x[i0] = x0 * c - x1 * s;
    x[i1] = x0 * s + x1 * c;
}

// kv_append_rows copies all rows' k/v into the sequence's KV cache, starting at startPos.
extern "C" __global__ void kv_append_rows(const float* qkv, float* kcache, float* vcache,
                                          int rows, int kvHeads, int headDim, int maxPos,
                                          int startPos, int qStride, int qdim) {
    long long total = (long long)rows * kvHeads * headDim;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int d = (int)(idx % headDim);
    long long rest = idx / headDim;
    int h = (int)(rest % kvHeads);
    int row = (int)(rest / kvHeads);
    long long dst = ((long long)h * maxPos + startPos + row) * headDim + d;
    long long src = (long long)row * qStride + qdim + (long long)h * headDim + d;
    kcache[dst] = qkv[src];
    vcache[dst] = qkv[src + (long long)kvHeads * headDim];
}

// silu_mul_rows applies silu(gate)*up for every row. Inputs are separate [rows, ffn] buffers;
// the result is written to gate so the down GEMM reads one contiguous matrix.
extern "C" __global__ void silu_mul_rows(const float* gateUp, float* gateOut, int rows, int ffn) {
    long long total = (long long)rows * ffn;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / ffn);
    int j = (int)(idx % ffn);
    float g = gateUp[(long long)r * 2 * ffn + j];
    float u = gateUp[(long long)r * 2 * ffn + ffn + j];
    gateOut[idx] = (g / (1.0f + __expf(-g))) * u;
}

// attention_prefill computes causal attention for one sequence. One block handles Q_TILE=16
// query rows for one head. A 32-key K/V tile is staged once for all 16 queries; the online
// softmax and the 16x128 accumulator live in shared memory. Scores and the weighted-V pass use
// float4 loads (headDim is divisible by four). The block is 256 threads; each thread owns one or
// more 4-float accumulator groups, so headDim=64 maps each thread to one group and headDim=128
// maps two groups per thread. qHeadStart is the global index of this block's first q head. A
// tensor-parallel rank holds a contiguous q-head slice but every KV head, so head h of the slice
// reads KV head (qHeadStart+h)/group.
extern "C" __global__ void attention_prefill(const float* q, const float* kcache,
                                             const float* vcache, float* out,
                                             int heads, int kvHeads, int headDim, int maxPos,
                                             int nQueries, int startPos, int group, float scale,
                                             int qStride, int qHeadStart, float softcap, int window) {
    const int Q_TILE = 16;
    const int TILE = 32;
    // 128 dims is the widest head the prefill tile supports: the shared K/V tiles are 32 x 128
    // floats each and the accumulator holds 16 rows x 32 float4 groups (~42 KiB total).
    __shared__ float kTile[TILE * 128];
    __shared__ float vTile[TILE * 128];
    __shared__ float scores[Q_TILE * TILE];
    __shared__ float4 acc4[Q_TILE * 32];
    __shared__ float rowMax[Q_TILE];
    __shared__ float rowSum[Q_TILE];
    __shared__ float rowAlpha[Q_TILE];
    if (headDim > 128 || headDim % 4 != 0 || blockDim.x < 256) {
        return;
    }
    const int vecs = headDim / 4;
    int tid = threadIdx.x;
    int h = blockIdx.y;
    int baseRow = blockIdx.x * Q_TILE;
    if (h >= heads || baseRow >= nQueries) {
        return;
    }
    int lastRow = min(baseRow + Q_TILE - 1, nQueries - 1);
    int maxNpos = startPos + lastRow + 1;
    // A positive window limits how far back each query reads. The key loop below masks
    // entries outside [qPos+1-window, qPos] so every query in this tile sees its own last
    // `window` positions, matching the CPU trimSpans reach (window is already reach+1).
    int kv = (qHeadStart + h) / group;
    const float* kh = kcache + (long long)kv * maxPos * headDim;
    const float* vh = vcache + (long long)kv * maxPos * headDim;
    if (tid < Q_TILE) {
        rowMax[tid] = -INFINITY;
        rowSum[tid] = 0.0f;
        rowAlpha[tid] = 0.0f;
    }
    // Zero every accumulator slot: the row stride is fixed at 32 groups so headDim=64 and
    // headDim=128 share one indexing scheme, and leaving the unused half uninitialised would
    // read whatever the previous block left in shared memory.
    for (int i = tid; i < Q_TILE * 32; i += blockDim.x) {
        acc4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    for (int base = 0; base < maxNpos; base += TILE) {
        int count = min(TILE, maxNpos - base);
        for (int i = tid; i < count * headDim; i += blockDim.x) {
            int r = i / headDim, d = i % headDim;
            kTile[i] = kh[(long long)(base + r) * headDim + d];
            vTile[i] = vh[(long long)(base + r) * headDim + d];
        }
        __syncthreads();
        // float4 score dots
        for (int i = tid; i < Q_TILE * TILE; i += blockDim.x) {
            int qi = i / TILE, r = i % TILE;
            int qRow = min(baseRow + qi, nQueries - 1);
            int qPos = startPos + qRow + 1;
            float4 dot4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < count && base + r < qPos && (window <= 0 || base + r >= qPos - window)) {
                const float* qRowPtr = q + (long long)qRow * qStride + (long long)h * headDim;
                const float4* q4 = (const float4*)qRowPtr;
                const float4* k4 = (const float4*)(kTile + r * headDim);
                for (int j = 0; j < vecs; ++j) {
                    float4 a = q4[j], b = k4[j];
                    dot4.x += a.x * b.x;
                    dot4.y += a.y * b.y;
                    dot4.z += a.z * b.z;
                    dot4.w += a.w * b.w;
                }
                float dot = (dot4.x + dot4.y + dot4.z + dot4.w) * scale;
                if (softcap > 0.0f) {
                    dot = softcap * tanhf(dot / softcap);
                }
                scores[i] = dot;
            } else {
                scores[i] = -INFINITY;
            }
        }
        __syncthreads();
        if (tid < Q_TILE) {
            int qi = tid;
            float tileMax = -INFINITY;
            for (int r = 0; r < TILE; ++r) {
                tileMax = fmaxf(tileMax, scores[qi * TILE + r]);
            }
            float newMax = fmaxf(rowMax[qi], tileMax);
            float alpha = rowMax[qi] == -INFINITY ? 0.0f : __expf(rowMax[qi] - newMax);
            rowAlpha[qi] = alpha;
            rowMax[qi] = newMax;
            rowSum[qi] *= alpha;
            float sum = 0.0f;
            for (int r = 0; r < TILE; ++r) {
                float e = __expf(scores[qi * TILE + r] - newMax);
                scores[qi * TILE + r] = e;
                sum += e;
            }
            rowSum[qi] += sum;
        }
        __syncthreads();
        for (int i = tid; i < Q_TILE * vecs; i += blockDim.x) {
            int qi = i / vecs, g = i % vecs;
            float4 a = acc4[qi * 32 + g];
            float alpha = rowAlpha[qi];
            a.x *= alpha;
            a.y *= alpha;
            a.z *= alpha;
            a.w *= alpha;
            for (int r = 0; r < count; ++r) {
                float w = scores[qi * TILE + r];
                float4 v = ((const float4*)vTile)[r * vecs + g];
                a.x += w * v.x;
                a.y += w * v.y;
                a.z += w * v.z;
                a.w += w * v.w;
            }
            acc4[qi * 32 + g] = a;
        }
        __syncthreads();
    }
    for (int i = tid; i < Q_TILE * vecs; i += blockDim.x) {
        int qi = i / vecs, g = i % vecs;
        int qRow = baseRow + qi;
        if (qRow < nQueries) {
            float4 a = acc4[qi * 32 + g];
            float inv = 1.0f / rowSum[qi];
            float4 o = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
            float* dst = out + ((long long)qRow * heads + h) * headDim + (long long)g * 4;
            *(float4*)dst = o;
        }
    }
}
