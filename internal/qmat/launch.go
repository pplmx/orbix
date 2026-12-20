package qmat

import (
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// This file builds the kernel argument blocks shared by the single-row and batched device
// attention paths. Keeping the argument packing in one place matters because the PTX kernels
// take long positional argument lists: a mode copying the list by hand can drift in stride,
// head count or position semantics while still launching successfully.

func (st *gpuState) rmsNormEpsilon() float32 {
	if eps := st.attn.cfg.Epsilon; eps != 0 {
		return eps
	}
	return 1e-6
}

// rowRMSNorm launches one RMSNorm over a single hidden row.
func (st *gpuState) rowRMSNorm(src, weight, dst cuda.DevicePtr) error {
	hiddenArg := int32(st.attn.cfg.Hidden)
	epsArg := st.rmsNormEpsilon()
	return st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: 1, Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&weight), unsafe.Pointer(&dst),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)})
}

// batchRMSNorm launches one RMSNorm per row of a batched activation buffer.
func (st *gpuState) batchRMSNorm(src, weight, dst cuda.DevicePtr, rows, hidden int) error {
	hiddenArg := int32(hidden)
	epsArg := st.rmsNormEpsilon()
	return st.attn.rmsK.LaunchOn(st.fast.stream, cuda.Dim3{X: uint32(rows), Y: 1, Z: 1},
		cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&weight), unsafe.Pointer(&dst),
			unsafe.Pointer(&hiddenArg), unsafe.Pointer(&epsArg)})
}

// rowQKVBias adds q/k/v bias to one qkv row.
func (st *gpuState) rowQKVBias(qkv, qb, kb, vb cuda.DevicePtr, qdim, kvdim int) error {
	qdimArg, kvdimArg := int32(qdim), int32(kvdim)
	return st.attn.qkvBiasK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((qdim + 2*kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&qb), unsafe.Pointer(&kb), unsafe.Pointer(&vb),
			unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)})
}

// batchQKVBias adds q/k/v bias to every row of a batched qkv buffer.
func (st *gpuState) batchQKVBias(qkv, qb, kb, vb cuda.DevicePtr, rows, qdim, kvdim int) error {
	rowsArg, qdimArg, kvdimArg := int32(rows), int32(qdim), int32(kvdim)
	return st.attn.qkvBiasRowsK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((rows*(qdim+2*kvdim) + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&qb), unsafe.Pointer(&kb), unsafe.Pointer(&vb),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&qdimArg), unsafe.Pointer(&kvdimArg)})
}

// rowRoPE applies one layer's rotation table to one qkv row.
func (st *gpuState) rowRoPE(qkv, cosPtr, sinPtr cuda.DevicePtr, qdim, qHeads, kvHeads, headDim, ropeDim int, neox bool) error {
	half := ropeDim / 2
	qPtr := qkv
	kPtr := devOff(qPtr, qdim*4)
	qHeadsArg, kvHeadsArg := int32(qHeads), int32(kvHeads)
	headDimArg, ropeDimArg := int32(headDim), int32(ropeDim)
	neoxArg := int32(0)
	if neox {
		neoxArg = 1
	}
	return st.attn.ropeK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32(((qHeads+kvHeads)*half + 127) / 128), Y: 1, Z: 1},
		cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
			unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg)})
}

// batchRoPE applies one layer's rotation table to every row of a batched qkv buffer.
func (st *gpuState) batchRoPE(qkv, cosPtr, sinPtr cuda.DevicePtr, rows, qHeads, kvHeads, headDim, ropeDim, stride int, neox bool) error {
	half := ropeDim / 2
	qHeadsArg, kvHeadsArg := int32(qHeads), int32(kvHeads)
	rowsArg, headDimArg, ropeDimArg, strideArg := int32(rows), int32(headDim), int32(ropeDim), int32(stride)
	neoxArg := int32(0)
	if neox {
		neoxArg = 1
	}
	return st.attn.ropeRowsK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((rows*(qHeads+kvHeads)*half + 127) / 128), Y: 1, Z: 1},
		cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&cosPtr), unsafe.Pointer(&sinPtr),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg),
			unsafe.Pointer(&headDimArg), unsafe.Pointer(&ropeDimArg), unsafe.Pointer(&neoxArg),
			unsafe.Pointer(&strideArg)})
}

// launchQKNorm applies Qwen3's per-head q/k RMSNorm to the q and k heads of every row in qkv.
// It runs after the q/k/v bias and before RoPE, the same order as llama.attentionBatch. A
// no-op unless the model config sets QKNorm.
func (st *gpuState) launchQKNorm(ls *deviceAttentionLayerState, qkv cuda.DevicePtr, rows, qHeads, kvHeads, headDim, stride int) error {
	if !st.attn.cfg.QKNorm {
		return nil
	}
	if ls.qNorm.Size() == 0 || ls.kNorm.Size() == 0 {
		return fmt.Errorf("qmat: qk-norm is enabled but the layer has no q/k norm weights")
	}
	rowsArg, qHeadsArg, kvHeadsArg := int32(rows), int32(qHeads), int32(kvHeads)
	headDimArg, strideArg := int32(headDim), int32(stride)
	epsArg := st.rmsNormEpsilon()
	total := rows * (qHeads + kvHeads)
	return st.attn.qkNormK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32(total), Y: 1, Z: 1}, cuda.Dim3{X: 256, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&ls.qNorm), unsafe.Pointer(&ls.kNorm),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&qHeadsArg), unsafe.Pointer(&kvHeadsArg),
			unsafe.Pointer(&headDimArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&epsArg)})
}

// rowKVAppend appends one row's k/v into a sequence's device KV slot.
func (st *gpuState) rowKVAppend(qkv, kCache, vCache cuda.DevicePtr, qdim, kvdim, kvHeads, headDim, maxPos, pos int) error {
	appendKPtr := devOff(qkv, qdim*4)
	appendVPtr := devOff(qkv, (qdim+kvdim)*4)
	kvHeadsArg, headDimArg := int32(kvHeads), int32(headDim)
	maxPosArg, posArg := int32(maxPos), int32(pos)
	return st.attn.appendK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((kvdim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&appendKPtr), unsafe.Pointer(&appendVPtr), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
			unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg), unsafe.Pointer(&posArg)})
}

// batchKVAppend appends every row's k/v into its sequence's device KV slot.
func (st *gpuState) batchKVAppend(qkv, kCache, vCache, seqsPtr, posesPtr cuda.DevicePtr, rows, stride, qdim, kvHeads, headDim, maxPos int) error {
	rowsArg, strideArg, qdimArg := int32(rows), int32(stride), int32(qdim)
	kvHeadsArg, headDimArg, maxPosArg := int32(kvHeads), int32(headDim), int32(maxPos)
	return st.attn.appendBatchK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((rows*kvHeads*headDim + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
			unsafe.Pointer(&seqsPtr), unsafe.Pointer(&posesPtr),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg), unsafe.Pointer(&qdimArg),
			unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg), unsafe.Pointer(&maxPosArg)})
}

// rowAttention runs one decode attention kernel over one sequence and its local query heads.
func (st *gpuState) rowAttention(qkv, kCache, vCache, scores, out cuda.DevicePtr, qHeads, kvHeads, headDim, maxPos, pos, group, qStart, window int) error {
	headsArg, kvHeadsArg, headDimArg := int32(qHeads), int32(kvHeads), int32(headDim)
	maxPosArg, nposArg, groupArg := int32(maxPos), int32(pos+1), int32(group)
	scaleArg := st.attn.cfg.Scale
	qStartArg := int32(qStart)
	softcapArg := st.attn.cfg.Softcap
	windowArg := int32(window)
	return st.attn.attnK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32(qHeads), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
			unsafe.Pointer(&scores), unsafe.Pointer(&out),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&maxPosArg), unsafe.Pointer(&nposArg), unsafe.Pointer(&groupArg),
			unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg), unsafe.Pointer(&softcapArg),
			unsafe.Pointer(&windowArg)})
}

// batchAttention runs one decode attention kernel over every sequence and local query head.
func (st *gpuState) batchAttention(qkv, kCache, vCache, scores, out, seqsPtr, nposPtr cuda.DevicePtr, rows, stride, qHeads, kvHeads, headDim, maxPos, group, qStart, window int) error {
	rowsArg, strideArg := int32(rows), int32(stride)
	headsArg, kvHeadsArg, headDimArg := int32(qHeads), int32(kvHeads), int32(headDim)
	maxPosArg, groupArg, qStartArg := int32(maxPos), int32(group), int32(qStart)
	scaleArg := st.attn.cfg.Scale
	softcapArg := st.attn.cfg.Softcap
	windowArg := int32(window)
	return st.attn.attnBatchK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32(qHeads), Y: uint32(rows), Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&kCache), unsafe.Pointer(&vCache),
			unsafe.Pointer(&scores), unsafe.Pointer(&out),
			unsafe.Pointer(&seqsPtr), unsafe.Pointer(&nposPtr),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&strideArg),
			unsafe.Pointer(&headsArg), unsafe.Pointer(&kvHeadsArg), unsafe.Pointer(&headDimArg),
			unsafe.Pointer(&maxPosArg), unsafe.Pointer(&groupArg),
			unsafe.Pointer(&scaleArg), unsafe.Pointer(&qStartArg), unsafe.Pointer(&softcapArg),
			unsafe.Pointer(&windowArg)})
}
