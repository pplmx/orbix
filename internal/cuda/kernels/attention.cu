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
                                            int qHeadStart) {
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

    float localMax = -INFINITY;
    for (int p = tid; p < npos; p += nthreads) {
        const float* kp = kh + (long long)p * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) {
            dot += qh[d] * kp[d];
        }
        dot *= scale;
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
    for (int p = tid; p < npos; p += nthreads) {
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
        for (int p = 0; p < npos; ++p) {
            acc += sh[p] * invSum * vh[(long long)p * headDim + tid];
        }
        out[h * headDim + tid] = acc;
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
