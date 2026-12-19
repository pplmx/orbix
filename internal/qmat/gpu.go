package qmat

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/nccl"
)

// ErrGPUClosed is returned by a GPU call made after Close.
var ErrGPUClosed = errors.New("qmat: GPU backend is closed")

// blockRows is the block size of the row-dot kernels: one thread per output row, 256 threads
// per block. It matches the size the embedded PTX was written for.
const blockRows = 256

// GPUStats is a snapshot of one GPU backend's counters, for an operator or a benchmark that has
// to show the device path ran rather than assume it.
type GPUStats struct {
	// Device is the CUDA device index the backend was opened on.
	Device int
	// Matrices is how many encoded matrices are resident on the device.
	Matrices int
	// WeightBytes is the encoded size of those matrices.
	WeightBytes int64
	// FastMatrices and FastWeightBytes describe the dequantized cuBLAS weights: how many
	// matrices are resident and their FP32 size on the device. They are zero when --gpu-fast is
	// not in use.
	FastMatrices    int
	FastWeightBytes int64
	// Calls is how many jobs the device handled: MatVec, MatVecMany, MatMulTransposed, FastMatVec
	// or FastMatVecMany.
	Calls uint64
	// Launches is how many kernels those jobs ran: a many-matrix call is one launch per matrix,
	// and the fast path's grouped SGEMMVs are counted there.
	Launches uint64
	// Rows is how many output rows the kernels computed. It exists to answer "did the large
	// projection actually run on the device", which a call count alone cannot.
	Rows uint64
	// DeviceNanos is how long the worker spent inside jobs: activation upload, kernel launches,
	// synchronization and output download. It separates the device's share of a decode step from
	// the CPU work that surrounds it, which is what a report on a slower-than-CPU path needs to
	// say where the time went.
	DeviceNanos uint64
}

// GPU runs single-row qmat multiplies on one CUDA device.
//
// It exists because cuda.Context is bound to one OS thread: the goroutine that opens the context
// must also make every subsequent driver call, and Go moves goroutines between threads. A GPU
// therefore owns one worker goroutine that opens the context and serves every job from a channel;
// callers in the forward pass send a job and wait for its result. That keeps the thread rule in
// one place instead of relying on the caller, and it serialises the device, which is what the
// engine wants anyway -- it drives one forward pass at a time.
//
// The backend is optional and additive. A matrix that was never uploaded and every
// non-Q4_0/Q8_0 matrix are left to the CPU: the methods report handled == false and the caller
// runs its existing path. The fast and device-attention modes upload FP32 copies and cover
// multi-row projections and whole-layer execution separately. A device error is returned instead of
// falling back, because falling back after a failed upload or launch would hide the failure that
// the caller asked for by enabling the device.
type GPU struct {
	device  int
	primary bool
	jobs    chan gpuJob
	done    chan error

	mu     sync.Mutex
	closed bool

	matrices     atomic.Int64
	weightBytes  atomic.Int64
	fastMatrices atomic.Int64
	fastWeighted atomic.Int64
	calls        atomic.Uint64
	launches     atomic.Uint64
	rows         atomic.Uint64
	deviceNanos  atomic.Uint64
}

type gpuJob struct {
	fn   func(*gpuState) error
	done chan error
}

// gpuState is the worker's view of the device. Every field is touched only by the worker
// goroutine, so no lock guards them; the counters on GPU are atomics because Stats reads them.
type gpuState struct {
	ctx      *cuda.Context
	module   *cuda.Module
	q4       *cuda.Kernel
	q8       *cuda.Kernel
	mats     map[*Matrix]gpuMatrix
	weighted int64
	// fast, when non-nil, is the cuBLAS dequantized path's state: the handle and the FP32
	// device copy of every uploaded matrix. It is created by UploadFast on the worker.
	fast *fastState
	// attn is the optional device-KV attention state; nil unless InitDeviceAttention ran.
	attn *deviceAttentionState
	// nccl is the optional communicator shared with TP, DCP and EP, created on this worker's
	// primary context.
	nccl      *nccl.Comm
	ncclRank  int
	ncclRanks int
	// ep is the optional expert-parallel FFN state.
	ep *epState
	// prefill holds the batched device-prefill activation buffers.
	prefill *prefillState

	vBuf   cuda.Buffer
	vCap   int
	outBuf cuda.Buffer
	outCap int
	// outHost mirrors the output buffer for the fused call, whose products occupy different
	// regions: the download happens once, and each target copies its own region out. The
	// single-matrix path downloads straight into the caller's slice instead.
	outHost []float32
}

type gpuMatrix struct {
	buf    cuda.Buffer
	kernel *cuda.Kernel
}

// OpenGPU opens device and starts the worker that owns its context and kernels.
//
// It fails rather than falls back: a missing driver, an empty device index, a missing PTX image
// or a device that cannot be used is an error the caller sees at load time, because a
// --gpu-device that silently ran on the CPU would be a measurement of the wrong thing.
func OpenGPU(device int) (*GPU, error) { return openGPU(device, false) }

// OpenGPUPrimary opens a worker on the device's primary context. NCCL creates and communicates
// on the primary context, so the TP, DCP and EP paths that use it open their workers this way;
// an explicit context would put the communicator in a different address space from the weights.
func OpenGPUPrimary(device int) (*GPU, error) { return openGPU(device, true) }

func openGPU(device int, primary bool) (*GPU, error) {
	if device < 0 {
		return nil, fmt.Errorf("qmat: GPU device %d: device index must not be negative", device)
	}
	g := &GPU{
		device:  device,
		primary: primary,
		jobs:    make(chan gpuJob),
		done:    make(chan error, 1),
	}
	ready := make(chan error, 1)
	go g.run(ready)
	if err := <-ready; err != nil {
		return nil, err
	}
	return g, nil
}

// run is the worker goroutine: open the context and kernels, report readiness, then serve jobs
// until Close closes the channel. It is the only goroutine that calls into internal/cuda.
func (g *GPU) run(ready chan<- error) {
	var ctx *cuda.Context
	var err error
	if g.primary {
		ctx, err = cuda.OpenPrimary(g.device)
	} else {
		ctx, err = cuda.Open(g.device)
	}
	if err != nil {
		ready <- fmt.Errorf("qmat: GPU device %d: %w", g.device, err)
		return
	}
	fail := func(err error) {
		_ = ctx.Close()
		ready <- err
	}
	if len(cuda.RowDotPTX()) == 0 {
		fail(fmt.Errorf("qmat: GPU device %d: this build has no embedded row-dot PTX", g.device))
		return
	}
	module, err := ctx.LoadPTX(cuda.RowDotPTX())
	if err != nil {
		fail(fmt.Errorf("qmat: GPU device %d: load row-dot PTX: %w", g.device, err))
		return
	}
	q4, err := module.Kernel(cuda.Q4_0RowDotKernel)
	if err != nil {
		_ = module.Close()
		fail(fmt.Errorf("qmat: GPU device %d: %w", g.device, err))
		return
	}
	q8, err := module.Kernel(cuda.Q8_0RowDotKernel)
	if err != nil {
		_ = module.Close()
		fail(fmt.Errorf("qmat: GPU device %d: %w", g.device, err))
		return
	}
	st := &gpuState{
		ctx:    ctx,
		module: module,
		q4:     q4,
		q8:     q8,
		mats:   make(map[*Matrix]gpuMatrix),
	}
	ready <- nil
	for job := range g.jobs {
		start := time.Now()
		err := job.fn(st)
		g.deviceNanos.Add(uint64(time.Since(start)))
		job.done <- err
	}
	g.done <- st.close()
}

// Close stops the worker and releases the module, buffers and context. It is idempotent and
// safe to call while a job is running: the job finishes first, and the result still reaches its
// caller.
func (g *GPU) Close() error {
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return nil
	}
	g.closed = true
	close(g.jobs)
	g.mu.Unlock()
	return <-g.done
}

// Device returns the CUDA device index.
func (g *GPU) Device() int { return g.device }

// Stats returns a snapshot of the counters.
func (g *GPU) Stats() GPUStats {
	return GPUStats{
		Device:          g.device,
		Matrices:        int(g.matrices.Load()),
		WeightBytes:     g.weightBytes.Load(),
		FastMatrices:    int(g.fastMatrices.Load()),
		FastWeightBytes: g.fastWeighted.Load(),
		Calls:           g.calls.Load(),
		Launches:        g.launches.Load(),
		Rows:            g.rows.Load(),
		DeviceNanos:     g.deviceNanos.Load(),
	}
}

// Active reports whether any matrix is resident on the device. A model whose checkpoint kept
// nothing encoded is not using the GPU even when a device was opened, and the session decision
// in DecodeStep reads this rather than the mere existence of the backend.
func (g *GPU) Active() bool { return g.matrices.Load() > 0 || g.fastMatrices.Load() > 0 }

// dispatch sends one job to the worker and waits for it.
func (g *GPU) dispatch(fn func(*gpuState) error) error {
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return ErrGPUClosed
	}
	done := make(chan error, 1)
	g.jobs <- gpuJob{fn: fn, done: done}
	g.mu.Unlock()
	return <-done
}

// Upload copies every Q4_0/Q8_0 matrix in mats to device memory. Other formats are skipped:
// they have no row-dot kernel, and the caller's shape rule already keeps them on the CPU.
//
// Matrices already uploaded are skipped, so the call is idempotent. A failure leaves the
// matrices uploaded so far resident; the caller is expected to Close the backend on a failed
// load.
func (g *GPU) Upload(mats []*Matrix) error {
	return g.dispatch(func(st *gpuState) error {
		for _, m := range mats {
			if m == nil {
				continue
			}
			if _, ok := st.mats[m]; ok {
				continue
			}
			kernel := st.q4
			if m.format == gguf.Q8_0 {
				kernel = st.q8
			} else if m.format != gguf.Q4_0 {
				continue
			}
			buf, err := st.ctx.Upload(m.raw)
			if err != nil {
				return fmt.Errorf("qmat: upload %dx%d %s matrix: %w", m.rows, m.cols, m.format, err)
			}
			st.mats[m] = gpuMatrix{buf: buf, kernel: kernel}
			st.weighted += int64(len(m.raw))
		}
		g.matrices.Store(int64(len(st.mats)))
		g.weightBytes.Store(st.weighted)
		return nil
	})
}

// MatVec computes dst = m @ v on the device and reports whether it did.
//
// The shape and length checks match Matrix.MatVec, so a caller that gets an error here would
// have got the same one from the CPU path. handled == false means the matrix was not uploaded
// and the caller must run its CPU arm.
func (g *GPU) MatVec(m *Matrix, dst, v []float32, n, k int) (bool, error) {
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
		gm, ok := st.mats[m]
		if !ok {
			return nil
		}
		handled = true
		if err := st.matvec(g, gm, m, dst[:n], v[:k]); err != nil {
			return err
		}
		g.calls.Add(1)
		return nil
	})
	return handled, err
}

// MatVecMany computes every target's product against v on the device and reports whether it did.
//
// Either every target is resident and the whole dispatch is one activation upload and one sync,
// or nothing runs on the device and the caller falls back to qmat.MatVecMany. A partially
// resident set falling back as a whole is deliberate: the fused call's benefit is the shared
// activation and one barrier, and running some targets on each side would pay both.
func (g *GPU) MatVecMany(v []float32, targets []MatVecTarget) (bool, error) {
	if len(targets) == 0 {
		return false, nil
	}
	if targets[0].Matrix == nil {
		return false, fmt.Errorf("qmat: MatVecMany target 0 has no matrix")
	}
	cols := targets[0].Matrix.cols
	for i, t := range targets {
		if t.Matrix == nil {
			return false, fmt.Errorf("qmat: MatVecMany target %d has no matrix", i)
		}
		if err := t.Matrix.checkShape(t.Matrix.rows, cols); err != nil {
			return false, fmt.Errorf("qmat: MatVecMany target %d: %w", i, err)
		}
		if len(t.Dst) < t.Matrix.rows {
			return false, fmt.Errorf("qmat: MatVecMany target %d destination has %d values, need %d",
				i, len(t.Dst), t.Matrix.rows)
		}
	}
	if len(v) < cols {
		return false, fmt.Errorf("qmat: MatVecMany v has %d values, need %d", len(v), cols)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		gms := make([]gpuMatrix, len(targets))
		total := 0
		for i, t := range targets {
			gm, ok := st.mats[t.Matrix]
			if !ok {
				return nil
			}
			gms[i] = gm
			total += t.Matrix.rows
		}
		handled = true
		if err := st.matvecMany(g, gms, targets, v[:cols], total); err != nil {
			return err
		}
		g.calls.Add(1)
		return nil
	})
	return handled, err
}

// MatMulTransposed computes dst = a @ mᵀ for one activation row on the device and reports whether
// it did. Its GPU arm is the same kernel as MatVec: with one row the two products are identical,
// and the batch path keeps rows > 1 on the CPU.
func (g *GPU) MatMulTransposed(m *Matrix, dst, a []float32, rows, n, k int) (bool, error) {
	if m == nil || rows != 1 {
		return false, nil
	}
	if err := m.checkShape(n, k); err != nil {
		return true, err
	}
	if len(a) < k {
		return true, fmt.Errorf("qmat: a has %d values, need %d", len(a), k)
	}
	if len(dst) < n {
		return true, fmt.Errorf("qmat: dst has %d values, need %d", len(dst), n)
	}
	handled := false
	err := g.dispatch(func(st *gpuState) error {
		gm, ok := st.mats[m]
		if !ok {
			return nil
		}
		handled = true
		if err := st.matvec(g, gm, m, dst[:n], a[:k]); err != nil {
			return err
		}
		g.calls.Add(1)
		return nil
	})
	return handled, err
}

// matvec runs one matrix's row-dot kernel over the activation row in v and copies the result
// back. The buffers are the worker's, so consecutive calls reuse them.
func (st *gpuState) matvec(g *GPU, gm gpuMatrix, m *Matrix, dst, v []float32) error {
	if err := st.ensureV(m.cols); err != nil {
		return err
	}
	if err := st.ensureOut(m.rows); err != nil {
		return err
	}
	if err := st.ctx.CopyTo(st.vBuf, float32Bytes(v)); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	if err := st.launch(g, gm, m, 0); err != nil {
		return err
	}
	if err := st.ctx.Sync(); err != nil {
		return fmt.Errorf("qmat: sync: %w", err)
	}
	return st.ctx.CopyFrom(st.outBuf, float32Bytes(dst[:m.rows]))
}

// matvecMany launches one kernel per target, sharing one activation upload and one sync, and
// writes each product into its own region of the output buffer.
func (st *gpuState) matvecMany(g *GPU, gms []gpuMatrix, targets []MatVecTarget, v []float32, total int) error {
	if err := st.ensureV(len(v)); err != nil {
		return err
	}
	if err := st.ensureOut(total); err != nil {
		return err
	}
	if err := st.ctx.CopyTo(st.vBuf, float32Bytes(v)); err != nil {
		return fmt.Errorf("qmat: upload activation: %w", err)
	}
	offset := 0
	for i, t := range targets {
		if err := st.launch(g, gms[i], t.Matrix, offset); err != nil {
			return err
		}
		offset += t.Matrix.rows
	}
	if err := st.ctx.Sync(); err != nil {
		return fmt.Errorf("qmat: sync: %w", err)
	}
	if len(st.outHost) < total {
		st.outHost = make([]float32, total)
	}
	if err := st.ctx.CopyFrom(st.outBuf, float32Bytes(st.outHost[:total])); err != nil {
		return fmt.Errorf("qmat: download output: %w", err)
	}
	offset = 0
	for _, t := range targets {
		copy(t.Dst[:t.Matrix.rows], st.outHost[offset:offset+t.Matrix.rows])
		offset += t.Matrix.rows
	}
	return nil
}

// launch runs one kernel for m, writing its rows at outOffset in the shared output buffer.
//
// The argument array is rebuilt per call because the kernel parameters are read during the
// launch call; reusing one array across launches would be safe but would tie the code to that
// detail of the driver.
func (st *gpuState) launch(g *GPU, gm gpuMatrix, m *Matrix, outOffset int) error {
	if m.rows > int(^uint32(0)) || m.cols > int(^uint32(0)) {
		return fmt.Errorf("qmat: GPU matrix %dx%d does not fit the kernel's 32-bit dimensions", m.rows, m.cols)
	}
	nrows, ncols := int32(m.rows), int32(m.cols)
	rowsPtr := gm.buf.Ptr()
	vPtr := st.vBuf.Ptr()
	outPtr := cuda.DevicePtr(uint64(st.outBuf.Ptr()) + uint64(outOffset)*4)
	args := []unsafe.Pointer{
		unsafe.Pointer(&rowsPtr),
		unsafe.Pointer(&vPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&nrows),
		unsafe.Pointer(&ncols),
	}
	grid := cuda.Dim3{X: uint32((m.rows + blockRows - 1) / blockRows), Y: 1, Z: 1}
	block := cuda.Dim3{X: blockRows, Y: 1, Z: 1}
	if err := gm.kernel.Launch(grid, block, args); err != nil {
		return err
	}
	g.launches.Add(1)
	g.rows.Add(uint64(m.rows))
	return nil
}

// ensureV makes the activation buffer hold at least cols float32s.
func (st *gpuState) ensureV(cols int) error {
	if st.vCap >= cols {
		return nil
	}
	if st.vBuf.Size() > 0 {
		if err := st.ctx.Free(st.vBuf); err != nil {
			return err
		}
		st.vBuf = cuda.Buffer{}
		st.vCap = 0
	}
	buf, err := st.ctx.Alloc(cols * 4)
	if err != nil {
		return fmt.Errorf("qmat: alloc %d-byte activation buffer: %w", cols*4, err)
	}
	st.vBuf, st.vCap = buf, cols
	return nil
}

// ensureOut makes the output buffer hold at least rows float32s.
func (st *gpuState) ensureOut(rows int) error {
	if st.outCap >= rows*4 {
		return nil
	}
	if st.outBuf.Size() > 0 {
		if err := st.ctx.Free(st.outBuf); err != nil {
			return err
		}
		st.outBuf = cuda.Buffer{}
		st.outCap = 0
	}
	buf, err := st.ctx.Alloc(rows * 4)
	if err != nil {
		return fmt.Errorf("qmat: alloc %d-byte output buffer: %w", rows*4, err)
	}
	st.outBuf, st.outCap = buf, rows*4
	return nil
}

// close frees the device state in the order the driver requires: module, buffers, context.
func (st *gpuState) close() (err error) {
	var errs []error
	if st.fast != nil && st.fast.stream != nil {
		if e := st.fast.stream.Sync(); e != nil {
			errs = append(errs, e)
		}
	}
	if st.prefill != nil {
		st.prefill.free(st.ctx)
		st.prefill = nil
	}
	if st.ep != nil {
		if e := st.ep.close(st.ctx); e != nil {
			errs = append(errs, e)
		}
		st.ep = nil
	}
	if st.nccl != nil {
		if e := st.nccl.Close(); e != nil {
			errs = append(errs, e)
		}
		st.nccl = nil
	}
	if st.attn != nil {
		if e := st.attn.close(st.ctx); e != nil {
			errs = append(errs, e)
		}
		st.attn = nil
	}
	if st.fast != nil {
		if e := st.fast.close(st.ctx); e != nil {
			errs = append(errs, e)
		}
		st.fast = nil
	}
	if st.module != nil {
		if e := st.module.Close(); e != nil {
			errs = append(errs, e)
		}
	}
	for _, gm := range st.mats {
		if e := st.ctx.Free(gm.buf); e != nil {
			errs = append(errs, e)
		}
	}
	st.mats = nil
	if st.vBuf.Size() > 0 {
		if e := st.ctx.Free(st.vBuf); e != nil {
			errs = append(errs, e)
		}
	}
	if st.outBuf.Size() > 0 {
		if e := st.ctx.Free(st.outBuf); e != nil {
			errs = append(errs, e)
		}
	}
	if e := st.ctx.Close(); e != nil {
		errs = append(errs, e)
	}
	return errors.Join(errs...)
}

// float32Bytes views a float32 slice as its little-endian bytes. The slice must be non-empty.
func float32Bytes(v []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}
