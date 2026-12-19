package qmat

import (
	"errors"
	"fmt"

	"github.com/pplmx/orbix/internal/cublas"
	"github.com/pplmx/orbix/internal/cuda"
)

// FastMatVec answers one row's product through cuBLAS and reports whether it did.
//
// It is the opt-in fast path's counterpart to MatVec: the matrix must have been uploaded with
// UploadFast (dequantized to FP32 on the device), and the result is not bit-identical to the
// exact row dot -- FP32 weights plus cuBLAS's own accumulation order are compared with a
// tolerance. A matrix that was not uploaded returns handled == false and the exact path runs.
func (g *GPU) FastMatVec(m *Matrix, dst, v []float32, n, k int) (bool, error) {
	if m == nil {
		return false, nil
	}
	if err := m.checkShape(n, k); err != nil {
		return true, err
	}
	if len(v) < k {
		return true, fmt.Errorf("qmat: v has %d values, need %d", len(v), k)
	}
	if len(dst) < n {
		return true, fmt.Errorf("qmat: dst has %d values, need %d", len(dst), n)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		if st.fast == nil {
			return nil
		}
		buf, ok := st.fast.mats[m]
		if !ok {
			return nil
		}
		handled = true
		if err := st.fast.matvec(st, m, buf, dst[:n], v[:k]); err != nil {
			return err
		}
		g.calls.Add(1)
		g.launches.Add(1)
		g.rows.Add(uint64(n))
		return nil
	})
	return handled, err
}

// FastMatMul is FastMatVec for several activation rows: dst is rows*n row-major, a is
// rows*k row-major. One matrix upload, one activation upload, one GEMM and one download serve
// every row, so a batched decode reads the FP32 weights once. The result is the cuBLAS FP32
// accumulation order, compared with a tolerance rather than bit for bit.
func (g *GPU) FastMatMul(m *Matrix, dst, a []float32, rows, n, k int) (bool, error) {
	if m == nil {
		return false, nil
	}
	if err := m.checkShape(n, k); err != nil {
		return true, err
	}
	if rows < 1 {
		return true, fmt.Errorf("qmat: fast matmul needs at least one row, got %d", rows)
	}
	if len(a) < rows*k {
		return true, fmt.Errorf("qmat: fast matmul a has %d values, need %d", len(a), rows*k)
	}
	if len(dst) < rows*n {
		return true, fmt.Errorf("qmat: fast matmul dst has %d values, need %d", len(dst), rows*n)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		if st.fast == nil {
			return nil
		}
		buf, ok := st.fast.mats[m]
		if !ok {
			return nil
		}
		handled = true
		if err := st.fast.matmul(st, m, buf, dst[:rows*n], a[:rows*k], rows, n, k); err != nil {
			return err
		}
		g.calls.Add(1)
		g.launches.Add(1)
		g.rows.Add(uint64(rows * n))
		return nil
	})
	return handled, err
}

// FastMatVecMany is FastMatVec for several matrices that share one activation vector: one
// activation upload, one synchronization, one output download, and one cuBLAS GEMV per target.
// The llama fast path uses it for q/k/v and gate/up, which are the only groups that multiply the
// same activation.
//
// As with the exact path's MatVecMany, either every target has an FP32 copy and the group runs on
// the device, or handled is false and the caller runs its CPU arm. The device output for the
// group is contiguous, so the targets are split after one download.
func (g *GPU) FastMatVecMany(v []float32, targets []MatVecTarget) (bool, error) {
	if len(targets) == 0 {
		return false, nil
	}
	if targets[0].Matrix == nil {
		return false, fmt.Errorf("qmat: FastMatVecMany target 0 has no matrix")
	}
	cols := targets[0].Matrix.cols
	total := 0
	for i, t := range targets {
		if t.Matrix == nil {
			return false, fmt.Errorf("qmat: FastMatVecMany target %d has no matrix", i)
		}
		if err := t.Matrix.checkShape(t.Matrix.rows, cols); err != nil {
			return false, fmt.Errorf("qmat: FastMatVecMany target %d: %w", i, err)
		}
		if len(t.Dst) < t.Matrix.rows {
			return false, fmt.Errorf("qmat: FastMatVecMany target %d destination has %d values, need %d",
				i, len(t.Dst), t.Matrix.rows)
		}
		total += t.Matrix.rows
	}
	if len(v) < cols {
		return false, fmt.Errorf("qmat: FastMatVecMany v has %d values, need %d", len(v), cols)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		if st.fast == nil {
			return nil
		}
		bufs := make([]cuda.Buffer, len(targets))
		for i, t := range targets {
			buf, ok := st.fast.mats[t.Matrix]
			if !ok {
				return nil
			}
			bufs[i] = buf
		}
		handled = true
		if err := st.fast.matvecMany(st, g, targets, bufs, v[:cols], total); err != nil {
			return err
		}
		g.calls.Add(1)
		g.rows.Add(uint64(total))
		return nil
	})
	return handled, err
}

// UploadFast dequantizes each matrix to FP32, uploads it once, and opens the cuBLAS handle on
// the worker goroutine. It is idempotent per matrix and may be called once after OpenGPU.
//
// Only matrices the exact path would keep encoded are accepted; formats without a block decoder
// never reach this package. The FP32 copy is deliberately simple: the load-time cost is CPU
// decode plus one PCIe upload, and it keeps the hot path free of per-call conversion. FP16 was
// measured too and is not used here because the 0.5B token mix's small GEMVs were slower with
// half operands than with FP32 (docs/performance.md).
func (g *GPU) UploadFast(mats []*Matrix) error {
	return g.dispatch(func(st *gpuState) error {
		if _, err := st.ensureFast(); err != nil {
			return err
		}
		for _, m := range mats {
			if m == nil {
				continue
			}
			if _, ok := st.fast.mats[m]; ok {
				continue
			}
			f32 := make([]float32, m.rows*m.cols)
			if err := m.dequantize(f32); err != nil {
				return err
			}
			buf, err := st.ctx.Upload(float32Bytes(f32))
			if err != nil {
				return fmt.Errorf("qmat: upload %dx%d %s matrix: %w", m.rows, m.cols, m.format, err)
			}
			st.fast.mats[m] = buf
			st.fast.weighted += int64(len(f32)) * 4
		}
		g.fastMatrices.Store(int64(len(st.fast.mats)) + int64(st.fast.groupedMatrices))
		g.fastWeighted.Store(st.fast.weighted)
		return nil
	})
}

// FastGroup is one device FP32 row-major matrix formed by concatenating the rows of several
// encoded matrices that share a column count: q/k/v and gate/up are the two groups the fast path
// uses. One group is one cuBLAS GEMV per token instead of one per component.
//
// A group owns its device buffer through the GPU backend that uploaded it; the caller must not
// use it after Close. It is created by UploadFastGroup, not by the zero value.
type FastGroup struct {
	rows  int
	cols  int
	parts []int // row count per component, in upload order
}

// UploadFastGroup concatenates the rows of mats into one FP32 device matrix and returns its
// handle. All matrices must be non-nil and share a column count; their rows are appended in
// argument order, and FastGroupMatVec splits the output in that same order.
//
// The component matrices should not also be passed to UploadFast: the group buffer is their
// device copy, and uploading both would double the device memory for no dispatch benefit.
func (g *GPU) UploadFastGroup(mats []*Matrix) (*FastGroup, error) {
	if len(mats) == 0 {
		return nil, fmt.Errorf("qmat: FastGroup needs at least one matrix")
	}
	cols := mats[0].cols
	total := 0
	parts := make([]int, len(mats))
	for i, m := range mats {
		if m == nil {
			return nil, fmt.Errorf("qmat: FastGroup matrix %d is nil", i)
		}
		if m.cols != cols {
			return nil, fmt.Errorf("qmat: FastGroup matrix %d has %d columns, want %d", i, m.cols, cols)
		}
		parts[i] = m.rows
		total += m.rows
	}
	grp := &FastGroup{rows: total, cols: cols, parts: parts}
	err := g.dispatch(func(st *gpuState) error {
		if _, err := st.ensureFast(); err != nil {
			return err
		}
		combined := make([]float32, total*cols)
		offset := 0
		for _, m := range mats {
			if err := m.dequantize(combined[offset*cols : (offset+m.rows)*cols]); err != nil {
				return err
			}
			offset += m.rows
		}
		buf, err := st.ctx.Upload(float32Bytes(combined))
		if err != nil {
			return fmt.Errorf("qmat: upload %dx%d fast group: %w", total, cols, err)
		}
		st.fast.groups[grp] = buf
		st.fast.groupedMatrices += len(mats)
		st.fast.weighted += int64(len(combined)) * 4
		g.fastMatrices.Store(int64(len(st.fast.mats)) + int64(st.fast.groupedMatrices))
		g.fastWeighted.Store(st.fast.weighted)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return grp, nil
}

// FastGroupMatVec computes the group's concatenated matrix times one activation row and splits
// the result into dsts in upload order. It is one cuBLAS GEMV, one activation upload, one
// synchronization and one download for the whole group.
func (g *GPU) FastGroupMatVec(grp *FastGroup, dsts [][]float32, v []float32) (bool, error) {
	if grp == nil {
		return false, nil
	}
	if len(dsts) != len(grp.parts) {
		return false, fmt.Errorf("qmat: FastGroup has %d parts, got %d destinations", len(grp.parts), len(dsts))
	}
	for i, n := range grp.parts {
		if len(dsts[i]) < n {
			return false, fmt.Errorf("qmat: FastGroup destination %d has %d values, need %d", i, len(dsts[i]), n)
		}
	}
	if len(v) < grp.cols {
		return false, fmt.Errorf("qmat: FastGroup v has %d values, need %d", len(v), grp.cols)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		if st.fast == nil {
			return nil
		}
		buf, ok := st.fast.groups[grp]
		if !ok {
			return nil
		}
		handled = true
		if err := st.fast.groupMatvec(st, grp, buf, dsts, v[:grp.cols]); err != nil {
			return err
		}
		g.calls.Add(1)
		g.launches.Add(1)
		g.rows.Add(uint64(grp.rows))
		return nil
	})
	return handled, err
}

// FastGroupMatMul is FastGroupMatVec for rows activation rows: a is rows*cols row-major and
// each dsts[i] receives rows*parts[i] row-major rows. One GEMM covers the concatenated group
// for the whole batch.
func (g *GPU) FastGroupMatMul(grp *FastGroup, dsts [][]float32, a []float32, rows int) (bool, error) {
	if grp == nil {
		return false, nil
	}
	if len(dsts) != len(grp.parts) {
		return false, fmt.Errorf("qmat: FastGroup has %d parts, got %d destinations", len(grp.parts), len(dsts))
	}
	if rows < 1 {
		return false, fmt.Errorf("qmat: fast group matmul needs at least one row, got %d", rows)
	}
	for i, n := range grp.parts {
		if len(dsts[i]) < rows*n {
			return false, fmt.Errorf("qmat: FastGroup destination %d has %d values, need %d", i, len(dsts[i]), rows*n)
		}
	}
	if len(a) < rows*grp.cols {
		return false, fmt.Errorf("qmat: FastGroup a has %d values, need %d", len(a), rows*grp.cols)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		if st.fast == nil {
			return nil
		}
		buf, ok := st.fast.groups[grp]
		if !ok {
			return nil
		}
		handled = true
		if err := st.fast.groupMatmul(st, grp, buf, dsts, a[:rows*grp.cols], rows); err != nil {
			return err
		}
		g.calls.Add(1)
		g.launches.Add(1)
		g.rows.Add(uint64(rows * grp.rows))
		return nil
	})
	return handled, err
}

// dequantize expands a matrix's encoded rows into dst, block by block, with the same decoder the
// CPU path uses. It is a load-time operation; the decode is paid once here rather than per
// projection.
func (m *Matrix) dequantize(dst []float32) error {
	if len(dst) < m.rows*m.cols {
		return fmt.Errorf("qmat: dequantize %dx%d needs %d values, got %d",
			m.rows, m.cols, m.rows*m.cols, len(dst))
	}
	scratch := make([]float32, m.codec.Block)
	rowBytes := m.rowBytes()
	for row := range m.rows {
		src := m.raw[row*rowBytes:]
		base := row * m.cols
		for b := range m.cols / m.codec.Block {
			m.codec.Decode(scratch, src[b*m.codec.Bytes:])
			copy(dst[base+b*m.codec.Block:], scratch)
		}
	}
	return nil
}

// fastState is the worker's cuBLAS state. Like gpuState it is touched only by the worker.
type fastState struct {
	handle          *cublas.Handle
	mats            map[*Matrix]cuda.Buffer
	groups          map[*FastGroup]cuda.Buffer
	groupedMatrices int
	weighted        int64
	xBuf            cuda.Buffer
	xCap            int
	xPin            cuda.HostBuffer
	outBuf          cuda.Buffer
	outCap          int
	outPin          cuda.HostBuffer
	// stream is the deadline for the fast path's asynchronous host<->device copies. The cuBLAS
	// handle is bound to it, so one stream synchronization per group covers the activation
	// upload, the GEMV and the output download.
	stream *cuda.Stream
}

// ensureFast creates the cuBLAS handle and the two device maps on the worker. It is the one
// place that opens the vendor library, whether the first upload is a matrix or a group.
func (st *gpuState) ensureFast() (*fastState, error) {
	if st.fast != nil {
		return st.fast, nil
	}
	handle, err := cublas.Open()
	if err != nil {
		return nil, fmt.Errorf("qmat: open cuBLAS: %w", err)
	}
	stream, err := st.ctx.NewStream()
	if err != nil {
		if cerr := handle.Close(); cerr != nil {
			return nil, errors.Join(fmt.Errorf("qmat: create fast stream: %w", err),
				fmt.Errorf("qmat: close cuBLAS handle: %w", cerr))
		}
		return nil, fmt.Errorf("qmat: create fast stream: %w", err)
	}
	if err := handle.SetStream(stream.Handle()); err != nil {
		if cerr := stream.Close(); cerr != nil {
			return nil, errors.Join(fmt.Errorf("qmat: bind cuBLAS stream: %w", err),
				fmt.Errorf("qmat: close fast stream: %w", cerr))
		}
		_ = handle.Close()
		return nil, fmt.Errorf("qmat: bind cuBLAS stream: %w", err)
	}
	st.fast = &fastState{
		handle: handle,
		stream: stream,
		mats:   make(map[*Matrix]cuda.Buffer),
		groups: make(map[*FastGroup]cuda.Buffer),
	}
	return st.fast, nil
}

// groupMatvec is matvecMany after the weights were concatenated: one GEMV, one download, then a
// split into the component destinations.
func (st *fastState) groupMatvec(gs *gpuState, grp *FastGroup, w cuda.Buffer, dsts [][]float32, v []float32) error {
	if err := st.ensureX(gs.ctx, len(v)); err != nil {
		return err
	}
	if err := st.ensureOut(gs.ctx, grp.rows); err != nil {
		return err
	}
	copy(st.xPin.Float32s()[:len(v)], v)
	if err := gs.ctx.CopyToAsync(st.stream, st.xBuf, st.xPin, len(v)*4); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	if err := st.handle.SgemvRowMajor(uintptr(w.Ptr()), uintptr(st.xBuf.Ptr()), uintptr(st.outBuf.Ptr()),
		grp.rows, grp.cols); err != nil {
		return err
	}
	if err := gs.ctx.CopyFromAsync(st.stream, st.outPin, st.outBuf, grp.rows*4); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	if err := st.stream.Sync(); err != nil {
		return fmt.Errorf("qmat: sync stream: %w", err)
	}
	offset := 0
	for i, n := range grp.parts {
		copy(dsts[i][:n], st.outPin.Float32s()[offset:offset+n])
		offset += n
	}
	return nil
}

// groupMatmul is groupMatvec for rows activation rows. The concatenated group's output is
// rows*grp.rows row-major; each part's rows sit at the same column offset in every row, so the
// download is unpacked row by row into the caller's per-part buffers.
func (st *fastState) groupMatmul(gs *gpuState, grp *FastGroup, w cuda.Buffer, dsts [][]float32, a []float32, rows int) error {
	totalIn, totalOut := rows*grp.cols, rows*grp.rows
	if err := st.ensureX(gs.ctx, totalIn); err != nil {
		return err
	}
	if err := st.ensureOut(gs.ctx, totalOut); err != nil {
		return err
	}
	copy(st.xPin.Float32s()[:totalIn], a[:totalIn])
	if err := gs.ctx.CopyToAsync(st.stream, st.xBuf, st.xPin, totalIn*4); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	if rows == 1 {
		if err := st.handle.SgemvRowMajor(uintptr(w.Ptr()), uintptr(st.xBuf.Ptr()),
			uintptr(st.outBuf.Ptr()), grp.rows, grp.cols); err != nil {
			return err
		}
	} else if err := gemmRows(st.handle, w.Ptr(), st.xBuf.Ptr(), st.outBuf.Ptr(), rows, grp.rows, grp.cols); err != nil {
		return err
	}
	if err := gs.ctx.CopyFromAsync(st.stream, st.outPin, st.outBuf, totalOut*4); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	if err := st.stream.Sync(); err != nil {
		return fmt.Errorf("qmat: sync stream: %w", err)
	}
	host := st.outPin.Float32s()[:totalOut]
	for r := range rows {
		offset := 0
		for i, part := range grp.parts {
			copy(dsts[i][r*part:(r+1)*part], host[r*grp.rows+offset:r*grp.rows+offset+part])
			offset += part
		}
	}
	return nil
}

// matvec uploads the activation, runs one row-major GEMV, and downloads the FP32 output.
//
// One synchronization per projection is the same pattern the exact path uses; the cuBLAS call
// itself is enqueued on the default stream, and the download must not start before it finishes.
func (st *fastState) matvec(gs *gpuState, m *Matrix, w cuda.Buffer, dst, v []float32) error {
	if err := st.ensureX(gs.ctx, len(v)); err != nil {
		return err
	}
	if err := st.ensureOut(gs.ctx, len(dst)); err != nil {
		return err
	}
	copy(st.xPin.Float32s()[:len(v)], v)
	if err := gs.ctx.CopyToAsync(st.stream, st.xBuf, st.xPin, len(v)*4); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	if err := st.handle.SgemvRowMajor(uintptr(w.Ptr()), uintptr(st.xBuf.Ptr()), uintptr(st.outBuf.Ptr()),
		m.rows, m.cols); err != nil {
		return err
	}
	if err := gs.ctx.CopyFromAsync(st.stream, st.outPin, st.outBuf, len(dst)*4); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	if err := st.stream.Sync(); err != nil {
		return fmt.Errorf("qmat: sync stream: %w", err)
	}
	copy(dst, st.outPin.Float32s()[:len(dst)])
	return nil
}

// matmul is matvec for rows activation rows: one activation upload, one cuBLAS GEMM and one
// download. rows==1 keeps the dedicated SGEMMV kernel the single-row fast path measured.
func (st *fastState) matmul(gs *gpuState, m *Matrix, w cuda.Buffer, dst, a []float32, rows, n, k int) error {
	totalIn, totalOut := rows*k, rows*n
	if err := st.ensureX(gs.ctx, totalIn); err != nil {
		return err
	}
	if err := st.ensureOut(gs.ctx, totalOut); err != nil {
		return err
	}
	copy(st.xPin.Float32s()[:totalIn], a[:totalIn])
	if err := gs.ctx.CopyToAsync(st.stream, st.xBuf, st.xPin, totalIn*4); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	if rows == 1 {
		if err := st.handle.SgemvRowMajor(uintptr(w.Ptr()), uintptr(st.xBuf.Ptr()),
			uintptr(st.outBuf.Ptr()), n, k); err != nil {
			return err
		}
	} else if err := gemmRows(st.handle, w.Ptr(), st.xBuf.Ptr(), st.outBuf.Ptr(), rows, n, k); err != nil {
		return err
	}
	if err := gs.ctx.CopyFromAsync(st.stream, st.outPin, st.outBuf, totalOut*4); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	if err := st.stream.Sync(); err != nil {
		return fmt.Errorf("qmat: sync stream: %w", err)
	}
	copy(dst[:totalOut], st.outPin.Float32s()[:totalOut])
	return nil
}

// matvecMany enqueues one GEMV per target, then synchronizes once and splits the contiguous
// device output into the targets. The activation is uploaded once.
func (st *fastState) matvecMany(gs *gpuState, g *GPU, targets []MatVecTarget, bufs []cuda.Buffer, v []float32, total int) error {
	if err := st.ensureX(gs.ctx, len(v)); err != nil {
		return err
	}
	if err := st.ensureOut(gs.ctx, total); err != nil {
		return err
	}
	copy(st.xPin.Float32s()[:len(v)], v)
	if err := gs.ctx.CopyToAsync(st.stream, st.xBuf, st.xPin, len(v)*4); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	offset := 0
	for i, t := range targets {
		outPtr := uintptr(st.outBuf.Ptr()) + uintptr(offset)*4
		if err := st.handle.SgemvRowMajor(uintptr(bufs[i].Ptr()), uintptr(st.xBuf.Ptr()), outPtr,
			t.Matrix.rows, t.Matrix.cols); err != nil {
			return err
		}
		g.launches.Add(1)
		offset += t.Matrix.rows
	}
	if err := gs.ctx.CopyFromAsync(st.stream, st.outPin, st.outBuf, total*4); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	if err := st.stream.Sync(); err != nil {
		return fmt.Errorf("qmat: sync stream: %w", err)
	}
	offset = 0
	for _, t := range targets {
		copy(t.Dst[:t.Matrix.rows], st.outPin.Float32s()[offset:offset+t.Matrix.rows])
		offset += t.Matrix.rows
	}
	return nil
}

func (st *fastState) ensureX(ctx *cuda.Context, cols int) error {
	if st.xCap >= cols*4 {
		return nil
	}
	if st.xBuf.Size() > 0 {
		freeErr := ctx.Free(st.xBuf)
		hostErr := ctx.FreeHost(st.xPin)
		st.xBuf = cuda.Buffer{}
		st.xPin = cuda.HostBuffer{}
		st.xCap = 0
		if err := errors.Join(freeErr, hostErr); err != nil {
			return err
		}
	}
	buf, err := ctx.Alloc(cols * 4)
	if err != nil {
		return fmt.Errorf("qmat: alloc %d-byte activation buffer: %w", cols*4, err)
	}
	pin, err := ctx.AllocHost(cols * 4)
	if err != nil {
		_ = ctx.Free(buf)
		return fmt.Errorf("qmat: alloc %d-byte pinned activation buffer: %w", cols*4, err)
	}
	st.xBuf, st.xPin, st.xCap = buf, pin, cols*4
	return nil
}

func (st *fastState) ensureOut(ctx *cuda.Context, rows int) error {
	if st.outCap >= rows*4 {
		return nil
	}
	if st.outBuf.Size() > 0 {
		freeErr := ctx.Free(st.outBuf)
		hostErr := ctx.FreeHost(st.outPin)
		st.outBuf = cuda.Buffer{}
		st.outPin = cuda.HostBuffer{}
		st.outCap = 0
		if err := errors.Join(freeErr, hostErr); err != nil {
			return err
		}
	}
	buf, err := ctx.Alloc(rows * 4)
	if err != nil {
		return fmt.Errorf("qmat: alloc %d-byte output buffer: %w", rows*4, err)
	}
	pin, err := ctx.AllocHost(rows * 4)
	if err != nil {
		_ = ctx.Free(buf)
		return fmt.Errorf("qmat: alloc %d-byte pinned output buffer: %w", rows*4, err)
	}
	st.outBuf, st.outPin, st.outCap = buf, pin, rows*4
	return nil
}

func (st *fastState) close(ctx *cuda.Context) error {
	var errs []error
	if st.stream != nil {
		if err := st.stream.Sync(); err != nil {
			errs = append(errs, err)
		}
	}
	if st.handle != nil {
		if err := st.handle.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if st.stream != nil {
		if err := st.stream.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, buf := range st.mats {
		if err := ctx.Free(buf); err != nil {
			errs = append(errs, err)
		}
	}
	for _, buf := range st.groups {
		if err := ctx.Free(buf); err != nil {
			errs = append(errs, err)
		}
	}
	st.mats = nil
	st.groups = nil
	if st.xPin.Size() > 0 {
		if err := ctx.FreeHost(st.xPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.outPin.Size() > 0 {
		if err := ctx.FreeHost(st.outPin); err != nil {
			errs = append(errs, err)
		}
	}
	if st.xBuf.Size() > 0 {
		if err := ctx.Free(st.xBuf); err != nil {
			errs = append(errs, err)
		}
	}
	if st.outBuf.Size() > 0 {
		if err := ctx.Free(st.outBuf); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
