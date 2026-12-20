package cuda_test

import (
	"math"
	"testing"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// TestAttentionKernels checks the four decode-attention kernels on small arrays against a CPU
// implementation with the same layouts. It exists before the llama device path: a wrong lda,
// pointer offset or RoPE pairing in one kernel moves every logit, and this test names the kernel
// instead of a token.
func TestAttentionKernels(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	names := []string{"qkv_bias", "rope_qk", "kv_append", "attention_decode"}
	ks := make(map[string]*cuda.Kernel, len(names))
	for _, n := range names {
		k, err := module.Kernel(n)
		if err != nil {
			t.Fatalf("Kernel(%q): %v", n, err)
		}
		ks[n] = k
	}

	const heads, kvHeads, headDim, ropeDim, maxPos = 2, 1, 4, 4, 8
	qdim := heads * headDim
	kvdim := kvHeads * headDim
	pos := 3
	npos := pos + 1
	q := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	k := []float32{0.5, -1, 2, 0.25}
	v := []float32{1, -2, 0.5, 3}
	qb := []float32{.1, .2, .3, .4, .5, .6, .7, .8}
	kb := []float32{-.1, -.2, -.3, -.4}
	vb := []float32{-.5, .25, .75, -1}
	cos := []float32{0.6, 0.8}
	sin := []float32{0.8, 0.6}

	// CPU reference: bias, NEOX RoPE, append, attention over the new KV plus prior rows.
	qc := append([]float32(nil), q...)
	kc := append([]float32(nil), k...)
	vc := append([]float32(nil), v...)
	for i := range qdim {
		qc[i] += qb[i]
	}
	for i := range kvdim {
		kc[i] += kb[i]
		vc[i] += vb[i]
	}
	rot := func(x []float32) {
		half := ropeDim / 2
		for i := range half {
			i0, i1 := i, half+i
			x0, x1 := x[i0], x[i1]
			x[i0] = x0*cos[i] - x1*sin[i]
			x[i1] = x0*sin[i] + x1*cos[i]
		}
	}
	for h := range heads {
		rot(qc[h*headDim : (h+1)*headDim])
	}
	for h := range kvHeads {
		rot(kc[h*headDim : (h+1)*headDim])
	}
	kCache := make([]float32, kvHeads*maxPos*headDim)
	vCache := make([]float32, kvHeads*maxPos*headDim)
	for p := range pos {
		for i := range kvdim {
			kCache[p*headDim+i] = float32(p*10+i) / 7
			vCache[p*headDim+i] = float32(p*5-i) / 9
		}
	}
	for i := range kvdim {
		kCache[pos*headDim+i] = kc[i]
		vCache[pos*headDim+i] = vc[i]
	}
	want := make([]float32, qdim)
	scores := make([]float32, npos)
	for h := range heads {
		kv := h / (heads / kvHeads)
		var maxv float32 = -math.MaxFloat32
		for p := 0; p < npos; p++ {
			var dot float32
			for d := range headDim {
				dot += qc[h*headDim+d] * kCache[(kv*maxPos+p)*headDim+d]
			}
			dot *= 1 / float32(math.Sqrt(float64(headDim)))
			scores[p] = dot
			if dot > maxv {
				maxv = dot
			}
		}
		var sum float32
		for p := range npos {
			scores[p] = float32(math.Exp(float64(scores[p] - maxv)))
			sum += scores[p]
		}
		for d := range headDim {
			var acc float32
			for p := 0; p < npos; p++ {
				acc += scores[p] / sum * vCache[(kv*maxPos+p)*headDim+d]
			}
			want[h*headDim+d] = acc
		}
	}

	// Device buffers.
	const n = 1
	upload := func(v []float32) cuda.Buffer {
		b, err := ctx.Upload(float32sToBytes(v))
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		t.Cleanup(func() { _ = ctx.Free(b) })
		return b
	}
	qkvHost := make([]float32, qdim+2*kvdim)
	copy(qkvHost, q)
	copy(qkvHost[qdim:], k)
	copy(qkvHost[qdim+kvdim:], v)
	qkvBuf := upload(qkvHost)
	qbBuf, kbBuf, vbBuf := upload(qb), upload(kb), upload(vb)
	cosBuf, sinBuf := upload(cos), upload(sin)
	kBuf, vBuf := upload(kCache), upload(vCache)
	scoresBuf := upload(make([]float32, heads*maxPos))
	outBuf := upload(make([]float32, qdim))
	_ = n

	qdimI, kvdimI := int32(qdim), int32(kvdim)
	args := func() []unsafe.Pointer {
		return []unsafe.Pointer{
			unsafe.Pointer(&qkvBuf), unsafe.Pointer(&qbBuf), unsafe.Pointer(&kbBuf), unsafe.Pointer(&vbBuf),
			unsafe.Pointer(&qdimI), unsafe.Pointer(&kvdimI),
		}
	}
	_ = args
	// Launch in the same order the qmat path uses; arguments are locals with stable addresses.
	{
		qptr, qbptr, kbptr, vbptr := qkvBuf.Ptr(), qbBuf.Ptr(), kbBuf.Ptr(), vbBuf.Ptr()
		qd, kd := qdim, kvdim
		if err := ks["qkv_bias"].Launch(
			cuda.Dim3{X: uint32((qdim + 2*kvdim + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qptr), unsafe.Pointer(&qbptr), unsafe.Pointer(&kbptr), unsafe.Pointer(&vbptr),
				unsafe.Pointer(&qd), unsafe.Pointer(&kd),
			}); err != nil {
			t.Fatalf("qkv_bias: %v", err)
		}
	}
	{
		qptr := qkvBuf.Ptr()
		kptr := cuda.DevicePtr(uint64(qptr) + uint64(qdim)*4)
		cptr, sptr := cosBuf.Ptr(), sinBuf.Ptr()
		hd, kvd, hdim, rd := heads, kvHeads, headDim, ropeDim
		neox := 1
		if err := ks["rope_qk"].Launch(
			cuda.Dim3{X: uint32(((heads+kvHeads)*(ropeDim/2) + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qptr), unsafe.Pointer(&kptr), unsafe.Pointer(&cptr), unsafe.Pointer(&sptr),
				unsafe.Pointer(&hd), unsafe.Pointer(&kvd), unsafe.Pointer(&hdim), unsafe.Pointer(&rd),
				unsafe.Pointer(&neox),
			}); err != nil {
			t.Fatalf("rope_qk: %v", err)
		}
	}
	{
		base := qkvBuf.Ptr()
		kptr := cuda.DevicePtr(uint64(base) + uint64(qdim)*4)
		vptr := cuda.DevicePtr(uint64(base) + uint64(qdim+kvdim)*4)
		kcp, vcp := kBuf.Ptr(), vBuf.Ptr()
		kvd, hdim, mp, p := kvHeads, headDim, maxPos, pos
		if err := ks["kv_append"].Launch(
			cuda.Dim3{X: uint32((kvdim + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&kptr), unsafe.Pointer(&vptr), unsafe.Pointer(&kcp), unsafe.Pointer(&vcp),
				unsafe.Pointer(&kvd), unsafe.Pointer(&hdim), unsafe.Pointer(&mp), unsafe.Pointer(&p),
			}); err != nil {
			t.Fatalf("kv_append: %v", err)
		}
	}
	{
		qptr := qkvBuf.Ptr()
		kcp, vcp, scp, op := kBuf.Ptr(), vBuf.Ptr(), scoresBuf.Ptr(), outBuf.Ptr()
		hd, kvd, hdim, mp, np, grp := heads, kvHeads, headDim, maxPos, npos, 2
		scaleArg := 1 / float32(math.Sqrt(float64(headDim)))
		qStartArg := int32(0)
		softcapArg := float32(0)
		windowArg := int32(0)
		if err := ks["attention_decode"].Launch(
			cuda.Dim3{X: uint32(hd), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qptr), unsafe.Pointer(&kcp), unsafe.Pointer(&vcp),
				unsafe.Pointer(&scp), unsafe.Pointer(&op),
				unsafe.Pointer(&hd), unsafe.Pointer(&kvd), unsafe.Pointer(&hdim), unsafe.Pointer(&mp),
				unsafe.Pointer(&np), unsafe.Pointer(&grp), unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg),
				unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg),
			}); err != nil {
			t.Fatalf("attention_decode: %v", err)
		}
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, qdim*4)
	if err := ctx.CopyFrom(outBuf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	for i := range want {
		if diff := math.Abs(float64(got[i] - want[i])); diff > 5e-3 {
			t.Fatalf("out[%d] = %v, want %v (diff %g)", i, got[i], want[i], diff)
		}
	}
}

func decodeFloat32s(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		u := uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
		v[i] = math.Float32frombits(u)
	}
	return v
}

// TestSiLUMulKernel checks the device FFN activation against the same expression the CPU kernel
// uses. The buffer layout is [gate | up] and the first half is overwritten with silu(gate)*up.
func TestSiLUMulKernel(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	k, err := module.Kernel("silu_mul")
	if err != nil {
		t.Fatalf("Kernel(silu_mul): %v", err)
	}
	const ffn = 37
	gate := []float32{2, -1, 0.5, -3, 1.25}
	up := []float32{0.25, 4, -2, 0.5, 3}
	input := make([]float32, 2*ffn)
	for i := range ffn {
		input[i] = gate[i%len(gate)]
		input[ffn+i] = up[i%len(up)]
	}
	buf, err := ctx.Upload(float32sToBytes(input))
	if err != nil {
		t.Fatalf("upload: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(buf) })
	ptr := buf.Ptr()
	ffnArg := int32(ffn)
	if err := k.Launch(cuda.Dim3{X: uint32((ffn + 127) / 128), Y: 1, Z: 1},
		cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&ffnArg)}); err != nil {
		t.Fatalf("silu_mul: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, 2*ffn*4)
	if err := ctx.CopyFrom(buf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	for i := range ffn {
		g := got[i]
		x := input[i]
		want := x / (1 + float32(math.Exp(float64(-x)))) * input[ffn+i]
		if diff := math.Abs(float64(g - want)); diff > 1e-5 {
			t.Fatalf("silu[%d] = %v, want %v (diff %g)", i, g, want, diff)
		}
	}
}

// TestRMSNormResidualKernels covers the two whole-layer kernels the CPU normalisations and
// residual adds moved onto the device. The CPU reference is the same expression as
// kernel.RMSNorm and the upstream residual adds.
func TestRMSNormResidualKernels(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	rms, err := module.Kernel("rmsnorm")
	if err != nil {
		t.Fatalf("Kernel(rmsnorm): %v", err)
	}
	res, err := module.Kernel("residual_add")
	if err != nil {
		t.Fatalf("Kernel(residual_add): %v", err)
	}
	const rows, hidden = 2, 37
	const eps = 1e-6
	x := make([]float32, rows*hidden)
	w := make([]float32, hidden)
	for i := range x {
		x[i] = float32((i*7)%23-11) / 13
	}
	for i := range w {
		w[i] = float32((i*5)%17+1) / 11
	}
	xBuf, err := ctx.Upload(float32sToBytes(x))
	if err != nil {
		t.Fatalf("upload x: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(xBuf) })
	wBuf, err := ctx.Upload(float32sToBytes(w))
	if err != nil {
		t.Fatalf("upload w: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(wBuf) })
	outBuf, err := ctx.Alloc(rows * hidden * 4)
	if err != nil {
		t.Fatalf("alloc out: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(outBuf) })
	xp, wp, op := xBuf.Ptr(), wBuf.Ptr(), outBuf.Ptr()
	hiddenArg := int32(hidden)
	epsArg := float32(eps)
	if err := rms.Launch(cuda.Dim3{X: rows, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&xp), unsafe.Pointer(&wp), unsafe.Pointer(&op),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)}); err != nil {
		t.Fatalf("rmsnorm: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, rows*hidden*4)
	if err := ctx.CopyFrom(outBuf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	for row := range rows {
		var ss float32
		for i := range hidden {
			v := x[row*hidden+i]
			ss += v * v
		}
		scale := float32(1 / math.Sqrt(float64(ss/hidden+eps)))
		for i := range hidden {
			want := x[row*hidden+i] * scale * w[i]
			if diff := math.Abs(float64(got[row*hidden+i] - want)); diff > 5e-4 {
				t.Fatalf("rmsnorm row %d col %d = %v, want %v (diff %g)", row, i, got[row*hidden+i], want, diff)
			}
		}
	}
	// residual_add on the first row.
	y := make([]float32, hidden)
	for i := range y {
		y[i] = float32(i) / 9
	}
	yBuf, err := ctx.Upload(float32sToBytes(y))
	if err != nil {
		t.Fatalf("upload y: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(yBuf) })
	yp := yBuf.Ptr()
	nArg := int32(hidden)
	if err := res.Launch(cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&xp), unsafe.Pointer(&yp), unsafe.Pointer(&nArg)}); err != nil {
		t.Fatalf("residual_add: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync residual: %v", err)
	}
	if err := ctx.CopyFrom(xBuf, raw[:hidden*4]); err != nil {
		t.Fatalf("download residual: %v", err)
	}
	gotRes := decodeFloat32s(raw[:hidden*4])
	for i := range hidden {
		want := x[i] + y[i]
		if diff := math.Abs(float64(gotRes[i] - want)); diff > 1e-5 {
			t.Fatalf("residual[%d] = %v, want %v", i, gotRes[i], want)
		}
	}
}

// TestAttentionBatchKernels checks the batched KV-append and decode-attention kernels against
// the single-sequence kernels: two sequences at different positions, each reading its own KV
// slot and scores scratch, must produce the same outputs as the per-sequence launches.
func TestAttentionBatchKernels(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	singleAppend, err := module.Kernel("kv_append")
	if err != nil {
		t.Fatalf("Kernel(kv_append): %v", err)
	}
	singleAttn, err := module.Kernel("attention_decode")
	if err != nil {
		t.Fatalf("Kernel(attention_decode): %v", err)
	}
	batchAppend, err := module.Kernel("kv_append_batch")
	if err != nil {
		t.Fatalf("Kernel(kv_append_batch): %v", err)
	}
	batchAttn, err := module.Kernel("attention_decode_batch")
	if err != nil {
		t.Fatalf("Kernel(attention_decode_batch): %v", err)
	}
	const heads, kvHeads, headDim, maxPos = 2, 1, 4, 8
	const n = 2
	qdim, kvdim := heads*headDim, kvHeads*headDim
	qkvStride := qdim + 2*kvdim
	seqs := []int32{1, 0}
	poses := []int32{2, 4}
	// Each row differs so a swapped sequence would change both the appended KV and the logits.
	qkvHost := make([]float32, n*qkvStride)
	for i := range qkvHost {
		qkvHost[i] = float32((i*7)%19-9) / 10
	}
	qkvBuf, err := ctx.Upload(float32sToBytes(qkvHost))
	if err != nil {
		t.Fatalf("upload qkv: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(qkvBuf) })
	metaHost := make([]int32, 3*n)
	copy(metaHost[0:n], seqs)
	copy(metaHost[n:2*n], poses)
	for i := range n {
		metaHost[2*n+i] = poses[i] + 1
	}
	seqBuf, err := ctx.Upload(cudaBytes(metaHost[0:n]))
	if err != nil {
		t.Fatalf("upload seqs: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(seqBuf) })
	posBuf, err := ctx.Upload(cudaBytes(metaHost[n : 2*n]))
	if err != nil {
		t.Fatalf("upload poses: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(posBuf) })
	nposBuf, err := ctx.Upload(cudaBytes(metaHost[2*n:]))
	if err != nil {
		t.Fatalf("upload npos: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(nposBuf) })

	kvSize := n * kvHeads * maxPos * headDim
	kcache, err := ctx.Alloc(kvSize * 4)
	if err != nil {
		t.Fatalf("alloc kcache: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(kcache) })
	vcache, err := ctx.Alloc(kvSize * 4)
	if err != nil {
		t.Fatalf("alloc vcache: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(vcache) })
	// Seed every slot so the prior positions carry different values per sequence.
	seed := make([]float32, kvSize)
	for i := range seed {
		seed[i] = float32((i*5)%17-8) / 13
	}
	if err := ctx.CopyTo(kcache, float32sToBytes(seed)); err != nil {
		t.Fatalf("seed kcache: %v", err)
	}
	if err := ctx.CopyTo(vcache, float32sToBytes(seed)); err != nil {
		t.Fatalf("seed vcache: %v", err)
	}

	qkvPtr, kcPtr, vcPtr := qkvBuf.Ptr(), kcache.Ptr(), vcache.Ptr()
	nArg, strideArg, qdimArg := int32(n), int32(qkvStride), int32(qdim)
	kvArg, hdArg, mpArg := int32(kvHeads), int32(headDim), int32(maxPos)
	seqsPtr, posesPtr, nposPtr := seqBuf.Ptr(), posBuf.Ptr(), nposBuf.Ptr()
	if err := batchAppend.Launch(cuda.Dim3{X: uint32((n*kvdim + 127) / 128), Y: 1, Z: 1},
		cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kcPtr), unsafe.Pointer(&vcPtr),
			unsafe.Pointer(&seqsPtr), unsafe.Pointer(&posesPtr),
			unsafe.Pointer(&nArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg),
			unsafe.Pointer(&kvArg), unsafe.Pointer(&hdArg), unsafe.Pointer(&mpArg)}); err != nil {
		t.Fatalf("kv_append_batch: %v", err)
	}
	scoresSize := n * heads * maxPos
	scoresBuf, err := ctx.Alloc(scoresSize * 4)
	if err != nil {
		t.Fatalf("alloc scores: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(scoresBuf) })
	outSize := n * qdim
	outBuf, err := ctx.Alloc(outSize * 4)
	if err != nil {
		t.Fatalf("alloc out: %v", err)
	}
	t.Cleanup(func() { _ = ctx.Free(outBuf) })
	scoresPtr, outPtr := scoresBuf.Ptr(), outBuf.Ptr()
	headsArg, kvHeadsArg, headDimArg := int32(heads), int32(kvHeads), int32(headDim)
	groupArg := int32(heads / kvHeads)
	scaleArg := float32(1 / math.Sqrt(float64(headDim)))
	qStartArg := int32(0)
	softcapArg := float32(0)
	windowArg := int32(0)
	if err := batchAttn.Launch(cuda.Dim3{X: uint32(heads), Y: uint32(n), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kcPtr), unsafe.Pointer(&vcPtr),
			unsafe.Pointer(&scoresPtr), unsafe.Pointer(&outPtr),
			unsafe.Pointer(&seqsPtr), unsafe.Pointer(&nposPtr),
			unsafe.Pointer(&nArg), unsafe.Pointer(&strideArg),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&mpArg), unsafe.Pointer(&groupArg),
			unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg),
			unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg)}); err != nil {
		t.Fatalf("attention_decode_batch: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync batch: %v", err)
	}
	got := make([]float32, outSize)
	raw := make([]byte, outSize*4)
	if err := ctx.CopyFrom(outBuf, raw); err != nil {
		t.Fatalf("download batch out: %v", err)
	}
	copy(got, decodeFloat32s(raw))

	// Same two rows through the single-sequence kernels on separate buffers.
	kcRef, _ := ctx.Alloc(kvSize * 4)
	t.Cleanup(func() { _ = ctx.Free(kcRef) })
	vcRef, _ := ctx.Alloc(kvSize * 4)
	t.Cleanup(func() { _ = ctx.Free(vcRef) })
	if err := ctx.CopyTo(kcRef, float32sToBytes(seed)); err != nil {
		t.Fatalf("seed ref kcache: %v", err)
	}
	if err := ctx.CopyTo(vcRef, float32sToBytes(seed)); err != nil {
		t.Fatalf("seed ref vcache: %v", err)
	}
	scoresRef, _ := ctx.Alloc(heads * maxPos * 4)
	t.Cleanup(func() { _ = ctx.Free(scoresRef) })
	outRef, _ := ctx.Alloc(outSize * 4)
	t.Cleanup(func() { _ = ctx.Free(outRef) })
	kRef, vRef := kcRef.Ptr(), vcRef.Ptr()
	scRef, oRef := scoresRef.Ptr(), outRef.Ptr()
	kvHeadsArg2, headDimArg2 := int32(kvHeads), int32(headDim)
	for i := range n {
		rowPtr := cuda.DevicePtr(uint64(qkvPtr) + uint64(i*qkvStride*4))
		kRow := cuda.DevicePtr(uint64(rowPtr) + uint64(qdim*4))
		vRow := cuda.DevicePtr(uint64(rowPtr) + uint64((qdim+kvdim)*4))
		// attention_decode expects q at the start of the row; copy the row into a fresh buffer
		// so the q layout and the qkv layout stay independent.
		qRow, err := ctx.Alloc(qdim * 4)
		if err != nil {
			t.Fatalf("alloc qRow: %v", err)
		}
		t.Cleanup(func() { _ = ctx.Free(qRow) })
		rowHost := append([]float32(nil), qkvHost[i*qkvStride:i*qkvStride+qdim]...)
		if err := ctx.CopyTo(qRow, float32sToBytes(rowHost)); err != nil {
			t.Fatalf("copy qRow: %v", err)
		}
		qp := qRow.Ptr()
		posArg := int32(poses[i])
		seqOff := uint64(seqs[i]) * uint64(kvHeads*maxPos*headDim) * 4
		kSlot := cuda.DevicePtr(uint64(kRef) + seqOff)
		vSlot := cuda.DevicePtr(uint64(vRef) + seqOff)
		if err := singleAppend.Launch(cuda.Dim3{X: uint32((kvdim + 127) / 128), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&kRow), unsafe.Pointer(&vRow), unsafe.Pointer(&kSlot), unsafe.Pointer(&vSlot),
				unsafe.Pointer(&kvHeadsArg2), unsafe.Pointer(&headDimArg2), unsafe.Pointer(&mpArg), unsafe.Pointer(&posArg)}); err != nil {
			t.Fatalf("kv_append row %d: %v", i, err)
		}
		nposArg := int32(poses[i] + 1)
		oq := cuda.DevicePtr(uint64(oRef) + uint64(i*qdim*4))
		if err := singleAttn.Launch(cuda.Dim3{X: uint32(heads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qp), unsafe.Pointer(&kSlot), unsafe.Pointer(&vSlot),
				unsafe.Pointer(&scRef), unsafe.Pointer(&oq),
				unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
				unsafe.Pointer(&mpArg), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
				unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg),
				unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg)}); err != nil {
			t.Fatalf("attention_decode row %d: %v", i, err)
		}
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync ref: %v", err)
	}
	refRaw := make([]byte, outSize*4)
	if err := ctx.CopyFrom(outRef, refRaw); err != nil {
		t.Fatalf("download ref out: %v", err)
	}
	ref := decodeFloat32s(refRaw)
	for i := range got {
		if diff := math.Abs(float64(got[i] - ref[i])); diff > 1e-5 {
			t.Fatalf("batch out[%d] = %v, single = %v (diff %g)", i, got[i], ref[i], diff)
		}
	}
}

func cudaBytes(v []int32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

// TestAttentionPrefillKernel covers the causal prefill kernel at headDim 64 and 128 against a
// CPU reference. Both widths run the same shared-memory tile: the 64 arm keeps the old geometry
// and the 128 arm exercises the extra accumulator groups, so an index that still assumes 16
// groups fails here.
func TestAttentionPrefillKernel(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("attention_prefill")
	if err != nil {
		t.Fatalf("Kernel(attention_prefill): %v", err)
	}
	// No t.Run here: a CUDA context is bound to the OS thread that opened it, and a subtest
	// body runs on a new goroutine. Both widths run in this goroutine with a zero softcap, which
	// leaves the scores unchanged and checks the new argument does not perturb the old path.
	for _, headDim := range []int{64, 128} {
		const (
			heads    = 2
			kvHeads  = 1
			nQueries = 19
			startPos = 6
			maxPos   = 64
		)
		qdim, kvdim := heads*headDim, kvHeads*headDim
		qStride := qdim + 2*kvdim
		// A deterministic, non-symmetric pattern makes a swapped row, head or dimension
		// visible in the output.
		qkvHost := make([]float32, nQueries*qStride)
		for i := range qkvHost {
			qkvHost[i] = float32((i*37)%101-50) / 31
		}
		kCache := make([]float32, kvHeads*maxPos*headDim)
		vCache := make([]float32, kvHeads*maxPos*headDim)
		for p := 0; p < maxPos; p++ {
			for d := 0; d < headDim; d++ {
				kCache[p*headDim+d] = float32((p*13+d*7)%41-20) / 23
				vCache[p*headDim+d] = float32((p*5-d*11)%29-14) / 17
			}
		}
		// The kernel reads the query rows straight out of one qkv buffer and appends the
		// rows' K/V into the cache at startPos, like the device prefill path.
		kCacheHost := append([]float32(nil), kCache...)
		vCacheHost := append([]float32(nil), vCache...)
		for qRow := 0; qRow < nQueries; qRow++ {
			row := qkvHost[qRow*qStride : (qRow+1)*qStride]
			copy(kCacheHost[(startPos+qRow)*headDim:], row[qdim:qdim+kvdim])
			copy(vCacheHost[(startPos+qRow)*headDim:], row[qdim+kvdim:])
		}
		scale := float32(1 / math.Sqrt(float64(headDim)))
		want := make([]float32, nQueries*qdim)
		for h := 0; h < heads; h++ {
			kv := h / (heads / kvHeads)
			for qRow := 0; qRow < nQueries; qRow++ {
				qpos := startPos + qRow + 1
				scores := make([]float32, qpos)
				maxv := float32(-math.MaxFloat32)
				for p := 0; p < qpos; p++ {
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += qkvHost[qRow*qStride+h*headDim+d] * kCacheHost[(kv*maxPos+p)*headDim+d]
					}
					dot *= scale
					scores[p] = dot
					if dot > maxv {
						maxv = dot
					}
				}
				var sum float32
				for p := range scores {
					scores[p] = float32(math.Exp(float64(scores[p] - maxv)))
					sum += scores[p]
				}
				for d := 0; d < headDim; d++ {
					var acc float32
					for p := 0; p < qpos; p++ {
						acc += scores[p] / sum * vCacheHost[(kv*maxPos+p)*headDim+d]
					}
					want[qRow*qdim+h*headDim+d] = acc
				}
			}
		}
		upload := func(v []float32) cuda.Buffer {
			b, err := ctx.Upload(float32sToBytes(v))
			if err != nil {
				t.Fatalf("upload: %v", err)
			}
			t.Cleanup(func() { _ = ctx.Free(b) })
			return b
		}
		qkvBuf := upload(qkvHost)
		kBuf, vBuf := upload(kCacheHost), upload(vCacheHost)
		outBuf := upload(make([]float32, nQueries*qdim))
		qkvPtr, kPtr, vPtr, outPtr := qkvBuf.Ptr(), kBuf.Ptr(), vBuf.Ptr(), outBuf.Ptr()
		headsArg, kvHeadsArg, headDimArg := int32(heads), int32(kvHeads), int32(headDim)
		maxPosArg, nArg, startArg := int32(maxPos), int32(nQueries), int32(startPos)
		groupArg, scaleArg, strideArg := int32(heads/kvHeads), scale, int32(qStride)
		qStartArg := int32(0)
		softcapArg := float32(0)
		windowArg := int32(0)
		if err := kernel.Launch(cuda.Dim3{X: uint32((nQueries + 15) / 16), Y: uint32(heads), Z: 1},
			cuda.Dim3{X: 256, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&vPtr),
				unsafe.Pointer(&outPtr), unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg),
				unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nArg),
				unsafe.Pointer(&startArg), unsafe.Pointer(&groupArg), unsafe.Pointer(&scaleArg),
				unsafe.Pointer(&strideArg), unsafe.Pointer(&qStartArg),
				unsafe.Pointer(&softcapArg), unsafe.Pointer(&windowArg)}); err != nil {
			t.Fatalf("attention_prefill: %v", err)
		}
		if err := ctx.Sync(); err != nil {
			t.Fatalf("sync: %v", err)
		}
		raw := make([]byte, len(want)*4)
		if err := ctx.CopyFrom(outBuf, raw); err != nil {
			t.Fatalf("download: %v", err)
		}
		got := decodeFloat32s(raw)
		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
				t.Fatalf("out[%d] = %v, want %v (diff %g)", i, got[i], want[i], diff)
			}
		}
	}
}

// TestAttentionSoftcapKernel checks attention_decode applies the softcap after the scale (the
// same order as kernel.SoftcapValue), so a saturated score lands at the cap rather than past it.
// A large query/key makes an uncapped score exceed the cap by a wide margin; the reference
// repeats the CPU path's scaled-then-capped arithmetic. The batched and prefill call sites
// share the same scalar argument and are covered by the llama softcap fixtures.
func TestAttentionSoftcapKernel(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	decode, err := module.Kernel("attention_decode")
	if err != nil {
		t.Fatalf("Kernel(attention_decode): %v", err)
	}
	const (
		heads    = 2
		kvHeads  = 1
		headDim  = 4
		maxPos   = 8
		npos     = 5
		group    = 2
		softcap  = 5.0
		scaleVal = 0.5
	)
	q := make([]float32, heads*headDim)
	for i := range q {
		q[i] = float32(i+1) * 4
	}
	kCache := make([]float32, kvHeads*maxPos*headDim)
	vCache := make([]float32, kvHeads*maxPos*headDim)
	for p := range maxPos {
		for d := range headDim {
			kCache[p*headDim+d] = float32(p+1)*3 + float32(d)
			vCache[p*headDim+d] = float32(p+1)*0.5 - float32(d)*0.25
		}
	}
	want := make([]float32, heads*headDim)
	scores := make([]float32, npos)
	for h := range heads {
		kv := h / group
		maxv := float32(-math.MaxFloat32)
		for p := range npos {
			dot := float32(0)
			for d := range headDim {
				dot += q[h*headDim+d] * kCache[(kv*maxPos+p)*headDim+d]
			}
			scaled := dot * scaleVal
			// tanh(score/softcap)*softcap, the expression kernel.SoftcapValue uses.
			scaled = float32(softcap) * float32(math.Tanh(float64(scaled/float32(softcap))))
			scores[p] = scaled
			if scaled > maxv {
				maxv = scaled
			}
		}
		var sum float32
		for p := range npos {
			scores[p] = float32(math.Exp(float64(scores[p] - maxv)))
			sum += scores[p]
		}
		for d := range headDim {
			var acc float32
			for p := range npos {
				acc += scores[p] / sum * vCache[(kv*maxPos+p)*headDim+d]
			}
			want[h*headDim+d] = acc
		}
	}
	upload := func(v []float32) cuda.Buffer {
		b, err := ctx.Upload(float32sToBytes(v))
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		t.Cleanup(func() { _ = ctx.Free(b) })
		return b
	}
	qBuf, kBuf, vBuf := upload(q), upload(kCache), upload(vCache)
	scoresBuf := upload(make([]float32, heads*maxPos))
	outBuf := upload(make([]float32, heads*headDim))
	qPtr, kPtr, vPtr := qBuf.Ptr(), kBuf.Ptr(), vBuf.Ptr()
	sPtr, oPtr := scoresBuf.Ptr(), outBuf.Ptr()
	headsArg, kvHeadsArg, headDimArg := int32(heads), int32(kvHeads), int32(headDim)
	maxPosArg, nposArg, groupArg := int32(maxPos), int32(npos), int32(group)
	scaleArg, qStartArg, softcapArg := float32(scaleVal), int32(0), float32(softcap)
	windowArg := int32(0)
	if err := decode.Launch(cuda.Dim3{X: uint32(heads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&vPtr),
			unsafe.Pointer(&sPtr), unsafe.Pointer(&oPtr),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
			unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg), unsafe.Pointer(&softcapArg),
			unsafe.Pointer(&windowArg)}); err != nil {
		t.Fatalf("attention_decode: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, len(want)*4)
	if err := ctx.CopyFrom(outBuf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	for i := range want {
		if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
			t.Fatalf("out[%d] = %v, want %v (diff %g)", i, got[i], want[i], diff)
		}
	}
}

// TestAttentionWindowKernel checks the sliding window trims old keys after the causal mask in
// attention_decode. Two positions are visible without a window but only the recent one is kept
// with window=2; the CPU reference applies the same first-position rule.
func TestAttentionWindowKernel(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	decode, err := module.Kernel("attention_decode")
	if err != nil {
		t.Fatalf("Kernel(attention_decode): %v", err)
	}
	const (
		heads, kvHeads, headDim, maxPos, npos, group = 1, 1, 4, 8, 5, 1
		window                                       = 3
	)
	q := []float32{1, 0, 0, 0}
	kCache := make([]float32, kvHeads*maxPos*headDim)
	vCache := make([]float32, kvHeads*maxPos*headDim)
	for p := range maxPos {
		// Distinct scores per key so the softmax is not uniform: a wrong window membership
		// changes the weighted average, not just the number of terms.
		kCache[p*headDim] = float32(p+1) * 0.5
		vCache[p*headDim] = float32(p + 1)
	}
	// With npos=5 and window=3, keys 2,3,4 are visible and key 0,1 are masked. Scores are
	// q*k = 0.5*(p+1), so the softmax weights are not uniform.
	first := npos - window
	wantVal := float32(0)
	var maxScore float32 = -math.MaxFloat32
	for p := first; p < npos; p++ {
		if sc := q[0] * kCache[p*headDim]; sc > maxScore {
			maxScore = sc
		}
	}
	var sum float32
	for p := first; p < npos; p++ {
		e := float32(math.Exp(float64(q[0]*kCache[p*headDim] - maxScore)))
		wantVal += e * vCache[p*headDim]
		sum += e
	}
	wantVal /= sum
	upload := func(v []float32) cuda.Buffer {
		b, err := ctx.Upload(float32sToBytes(v))
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		t.Cleanup(func() { _ = ctx.Free(b) })
		return b
	}
	qBuf, kBuf, vBuf := upload(q), upload(kCache), upload(vCache)
	scoresBuf := upload(make([]float32, heads*maxPos))
	outBuf := upload(make([]float32, heads*headDim))
	qPtr, kPtr, vPtr := qBuf.Ptr(), kBuf.Ptr(), vBuf.Ptr()
	sPtr, oPtr := scoresBuf.Ptr(), outBuf.Ptr()
	headsArg, kvHeadsArg, headDimArg := int32(heads), int32(kvHeads), int32(headDim)
	maxPosArg, nposArg, groupArg := int32(maxPos), int32(npos), int32(group)
	scaleArg, qStartArg, softcapArg, windowArg := float32(1), int32(0), float32(0), int32(window)
	if err := decode.Launch(cuda.Dim3{X: uint32(heads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&vPtr),
			unsafe.Pointer(&sPtr), unsafe.Pointer(&oPtr),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
			unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg), unsafe.Pointer(&softcapArg),
			unsafe.Pointer(&windowArg)}); err != nil {
		t.Fatalf("attention_decode: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, heads*headDim*4)
	if err := ctx.CopyFrom(outBuf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	if diff := math.Abs(float64(got[0] - wantVal)); diff > 1e-5 {
		t.Fatalf("windowed out[0] = %v, want %v (diff %g)", got[0], wantVal, diff)
	}
	// The visible positions must be the last `window`, not the first: a shifted window that
	// kept 0..2 would output 2 instead of 4.
	if math.Abs(float64(got[0]-2)) < 1e-5 {
		t.Fatal("window kept the oldest positions instead of the newest")
	}
}

// TestQKNormKernel checks qk_norm_rows against a CPU RMSNorm per head: q and k heads are
// normalized with their own weight, v is untouched, and the row stride puts k after all q heads.
func TestQKNormKernel(t *testing.T) {
	ctx := openTestContext(t)
	module, err := ctx.LoadPTX(cuda.AttentionPTX())
	if err != nil {
		t.Fatalf("LoadPTX(AttentionPTX): %v", err)
	}
	t.Cleanup(func() { _ = module.Close() })
	kernel, err := module.Kernel("qk_norm_rows")
	if err != nil {
		t.Fatalf("Kernel(qk_norm_rows): %v", err)
	}
	const (
		rows, qHeads, kvHeads, headDim = 2, 3, 1, 4
		eps                            = 1e-5
	)
	qdim, kvdim := qHeads*headDim, kvHeads*headDim
	stride := qdim + 2*kvdim
	qWeight := []float32{1.1, 0.9, 1.2, 0.8}
	kWeight := []float32{0.7, 1.3, 0.85, 1.15}
	qkv := make([]float32, rows*stride)
	for i := range qkv {
		qkv[i] = float32((i*7)%13-6) * 0.35
	}
	// v must stay bit-identical; copy before the kernel runs.
	vBefore := append([]float32(nil), qkv...)
	rms := func(x []float32, w []float32) {
		var ss float32
		for _, v := range x {
			ss += v * v
		}
		scale := float32(math.Sqrt(float64(ss/float32(headDim) + eps)))
		for i := range x {
			x[i] = x[i] / scale * w[i]
		}
	}
	for r := range rows {
		for h := range qHeads {
			rms(qkv[r*stride+h*headDim:r*stride+(h+1)*headDim], qWeight)
		}
		for h := range kvHeads {
			off := r*stride + qdim + h*headDim
			rms(qkv[off:off+headDim], kWeight)
		}
	}
	upload := func(v []float32) cuda.Buffer {
		b, err := ctx.Upload(float32sToBytes(v))
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		t.Cleanup(func() { _ = ctx.Free(b) })
		return b
	}
	qkvBuf := upload(append([]float32(nil), vBefore...))
	wqBuf, wkBuf := upload(qWeight), upload(kWeight)
	qkvPtr := qkvBuf.Ptr()
	qwPtr, kwPtr := wqBuf.Ptr(), wkBuf.Ptr()
	rowsArg, qHeadsArg, kvHeadsArg := int32(rows), int32(qHeads), int32(kvHeads)
	headDimArg, strideArg, epsArg := int32(headDim), int32(stride), float32(eps)
	if err := kernel.Launch(cuda.Dim3{X: uint32(rows * (qHeads + kvHeads)), Y: 1, Z: 1},
		cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkvPtr), unsafe.Pointer(&qwPtr), unsafe.Pointer(&kwPtr),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg),
			unsafe.Pointer(&headDimArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&epsArg)}); err != nil {
		t.Fatalf("qk_norm_rows: %v", err)
	}
	if err := ctx.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	raw := make([]byte, len(qkv)*4)
	if err := ctx.CopyFrom(qkvBuf, raw); err != nil {
		t.Fatalf("download: %v", err)
	}
	got := decodeFloat32s(raw)
	for i := range qkv {
		if diff := math.Abs(float64(got[i] - qkv[i])); diff > 1e-4 {
			t.Fatalf("qkv[%d] = %v, want %v (diff %g)", i, got[i], qkv[i], diff)
		}
	}
	// The seeded values must have changed somewhere, or the assertion above would pass on a
	// no-op kernel.
	changed := false
	for i := range got {
		if got[i] != vBefore[i] {
			changed = true
			break
		}
	}
	if !changed {
		t.Fatal("qk_norm_rows left the buffer unchanged")
	}
}
