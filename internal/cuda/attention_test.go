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
		if err := ks["attention_decode"].Launch(
			cuda.Dim3{X: uint32(hd), Y: 1, Z: 1},
			cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{
				unsafe.Pointer(&qptr), unsafe.Pointer(&kcp), unsafe.Pointer(&vcp),
				unsafe.Pointer(&scp), unsafe.Pointer(&op),
				unsafe.Pointer(&hd), unsafe.Pointer(&kvd), unsafe.Pointer(&hdim), unsafe.Pointer(&mp),
				unsafe.Pointer(&np), unsafe.Pointer(&grp), unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg),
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
