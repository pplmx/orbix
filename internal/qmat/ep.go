package qmat

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
)

// EPConfig is the geometry shared by every expert-parallel rank.
type EPConfig struct {
	Hidden  int
	FFN     int
	Experts int // local experts on this rank
}

// EPLayer is one layer's local expert matrices. Each matrix is [FFN,Hidden] for gate/up and
// [Hidden,FFN] for down, already uploaded with UploadFast.
type EPLayer struct {
	Gate   []*Matrix
	Up     []*Matrix
	Down   []*Matrix
	GateUp []*FastGroup // optional [gate rows | up rows] group per local expert
}

type epState struct {
	module    *cuda.Module
	siluK     *cuda.Kernel
	siluRowsK *cuda.Kernel
	cfg       EPConfig
	layers    []EPLayer
	buf       cuda.Buffer // [gate | up] = 2*FFN floats
	rows      int
	gateUp    cuda.Buffer
	gate      cuda.Buffer
	partial   cuda.Buffer
	xBuf      cuda.Buffer
	outPin    cuda.HostBuffer
	xPin      cuda.HostBuffer
}

// InitEP loads the activation kernel and keeps the local expert matrices. Every matrix must be
// uploaded with UploadFast before this call; the GPU worker owns the resulting fast state.
func (g *GPU) InitEP(cfg EPConfig, layers []EPLayer) error {
	return g.dispatch(func(st *gpuState) error {
		if st.ep != nil {
			return fmt.Errorf("qmat: EP is already initialized")
		}
		if cfg.Hidden <= 0 || cfg.FFN <= 0 || cfg.Experts <= 0 {
			return fmt.Errorf("qmat: EP config has a non-positive dimension: %+v", cfg)
		}
		if len(layers) == 0 {
			return fmt.Errorf("qmat: EP has no layers")
		}
		module, err := st.ctx.LoadPTX(cuda.AttentionPTX())
		if err != nil {
			return fmt.Errorf("qmat: EP load attention PTX: %w", err)
		}
		siluK, err := module.Kernel("silu_mul")
		if err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: EP kernel silu_mul: %w", err)
		}
		siluRowsK, err := module.Kernel("silu_mul_rows")
		if err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: EP kernel silu_mul_rows: %w", err)
		}
		buf, err := st.ctx.Alloc(2 * cfg.FFN * 4)
		if err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: EP gate/up buffer: %w", err)
		}
		st.ep = &epState{module: module, siluK: siluK, siluRowsK: siluRowsK, cfg: cfg, layers: layers, buf: buf}
		return nil
	})
}

// ExpertFFN runs one local expert's gate/up -> SiLU -> down on the GPU and downloads the hidden
// result. The caller does the routing and weighted sum.
func (g *GPU) ExpertFFN(layer, expert int, x []float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.ep == nil {
			return fmt.Errorf("qmat: EP is not initialized")
		}
		if layer < 0 || layer >= len(st.ep.layers) {
			return fmt.Errorf("qmat: EP layer %d outside [0,%d)", layer, len(st.ep.layers))
		}
		l := st.ep.layers[layer]
		if expert < 0 || expert >= len(l.Gate) || expert >= len(l.Up) || expert >= len(l.Down) {
			return fmt.Errorf("qmat: EP expert %d outside local range", expert)
		}
		cfg := st.ep.cfg
		if len(x) < cfg.Hidden {
			return fmt.Errorf("qmat: EP input has %d values, need %d", len(x), cfg.Hidden)
		}
		down, ok := st.fast.mats[l.Down[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP down matrix was not uploaded")
		}
		grouped := expert < len(l.GateUp) && l.GateUp[expert] != nil
		var groupBuf cuda.Buffer
		var gate, up cuda.Buffer
		if grouped {
			groupBuf, ok = st.fast.groups[l.GateUp[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP gate/up group was not uploaded")
			}
		} else {
			gate, ok = st.fast.mats[l.Gate[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP gate matrix was not uploaded")
			}
			up, ok = st.fast.mats[l.Up[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP up matrix was not uploaded")
			}
		}
		if err := st.fast.ensureX(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.ensureOut(st.ctx, cfg.Hidden); err != nil {
			return err
		}
		copy(st.fast.xPin.Float32s()[:cfg.Hidden], x[:cfg.Hidden])
		if err := st.ctx.CopyToAsync(st.fast.stream, st.fast.xBuf, st.fast.xPin, cfg.Hidden*4); err != nil {
			return err
		}
		gateOut := st.ep.buf.Ptr()
		if grouped {
			if err := st.fast.handle.SgemvRowMajor(uintptr(groupBuf.Ptr()), uintptr(st.fast.xBuf.Ptr()),
				uintptr(gateOut), 2*cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
		} else {
			upOut := devOff(gateOut, cfg.FFN*4)
			if err := st.fast.handle.SgemvRowMajor(uintptr(gate.Ptr()), uintptr(st.fast.xBuf.Ptr()),
				uintptr(gateOut), cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
			if err := st.fast.handle.SgemvRowMajor(uintptr(up.Ptr()), uintptr(st.fast.xBuf.Ptr()),
				uintptr(upOut), cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
		}
		ffnArg := int32(cfg.FFN)
		gatePtr := gateOut
		if err := st.ep.siluK.LaunchOn(st.fast.stream,
			cuda.Dim3{X: uint32((cfg.FFN + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&gatePtr), unsafe.Pointer(&ffnArg)}); err != nil {
			return err
		}
		if err := st.fast.handle.SgemvRowMajor(uintptr(down.Ptr()), uintptr(gateOut),
			uintptr(st.fast.outBuf.Ptr()), cfg.Hidden, cfg.FFN); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.fast.outPin, st.fast.outBuf, cfg.Hidden*4); err != nil {
			return err
		}
		if err := st.fast.stream.Sync(); err != nil {
			return err
		}
		out = append([]float32(nil), st.fast.outPin.Float32s()[:cfg.Hidden]...)
		g.calls.Add(1)
		if grouped {
			g.launches.Add(4)
		} else {
			g.launches.Add(5)
		}
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// EPExpertWork is one expert's contiguous row range inside ExpertFFNBatchMany. The rows of each
// entry follow the previous entry's rows in the flat activation; every entry keeps its own
// expert's matrices and arithmetic.
type EPExpertWork struct {
	Expert int
	Rows   int
}

// ExpertFFNBatchMany runs each listed expert's consolidated rows through its gate/up, SiLU and
// down stack inside one GPU dispatch: one activation upload, one output download and one stream
// synchronization cover every group on this rank. x is sum(Rows)*hidden row-major and the
// returned slice has the same shape; rows belonging to different entries never combine.
func (g *GPU) ExpertFFNBatchMany(layer int, work []EPExpertWork, x []float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.ep == nil {
			return fmt.Errorf("qmat: EP is not initialized")
		}
		if layer < 0 || layer >= len(st.ep.layers) {
			return fmt.Errorf("qmat: EP layer %d outside [0,%d)", layer, len(st.ep.layers))
		}
		if len(work) == 0 {
			return fmt.Errorf("qmat: EP batch had no expert work")
		}
		cfg := st.ep.cfg
		total := 0
		for i, w := range work {
			if w.Rows <= 0 {
				return fmt.Errorf("qmat: EP batch entry %d has %d rows", i, w.Rows)
			}
			l := st.ep.layers[layer]
			if w.Expert < 0 || w.Expert >= len(l.Gate) || w.Expert >= len(l.Up) || w.Expert >= len(l.Down) {
				return fmt.Errorf("qmat: EP expert %d outside local range", w.Expert)
			}
			total += w.Rows
		}
		if len(x) < total*cfg.Hidden {
			return fmt.Errorf("qmat: EP batch has %d rows and %d input values, want %d",
				total, len(x), total*cfg.Hidden)
		}
		if err := st.ep.ensureRows(st.ctx, cfg, total); err != nil {
			return err
		}
		copy(st.ep.xPin.Float32s()[:total*cfg.Hidden], x[:total*cfg.Hidden])
		if err := st.ctx.CopyToAsync(st.fast.stream, st.ep.xBuf, st.ep.xPin, total*cfg.Hidden*4); err != nil {
			return err
		}
		rowOff := 0
		for _, w := range work {
			if err := st.epFFNRows(layer, w.Expert, rowOff, w.Rows, st.ep.xBuf, st.ep.gateUp, st.ep.gate, st.ep.partial); err != nil {
				return err
			}
			rowOff += w.Rows
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.ep.outPin, st.ep.partial, total*cfg.Hidden*4); err != nil {
			return err
		}
		if err := st.fast.stream.Sync(); err != nil {
			return err
		}
		out = append([]float32(nil), st.ep.outPin.Float32s()[:total*cfg.Hidden]...)
		g.calls.Add(1)
		g.launches.Add(uint64(3*len(work) + 2))
		g.rows.Add(uint64(cfg.Hidden * total))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// epFFNRows runs one expert's rows already resident at rowOff in the batch buffers. The gate/up,
// SiLU and down launches keep the group's rows disjoint from other entries' rows; the stream
// order within one dispatch is the only dependency.
func (st *gpuState) epFFNRows(layer, expert, rowOff, n int, xBuf, gateUp, gate, partial cuda.Buffer) error {
	cfg := st.ep.cfg
	l := st.ep.layers[layer]
	down, ok := st.fast.mats[l.Down[expert]]
	if !ok {
		return fmt.Errorf("qmat: EP down matrix was not uploaded")
	}
	in := devOff(xBuf.Ptr(), rowOff*cfg.Hidden*4)
	gateOut := devOff(gateUp.Ptr(), rowOff*2*cfg.FFN*4)
	gateOutPtr := devOff(gate.Ptr(), rowOff*cfg.FFN*4)
	out := devOff(partial.Ptr(), rowOff*cfg.Hidden*4)
	if expert < len(l.GateUp) && l.GateUp[expert] != nil {
		grp, ok := st.fast.groups[l.GateUp[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP gate/up group was not uploaded")
		}
		if err := gemmRows(st.fast.handle, grp.Ptr(), in, gateOut, n, 2*cfg.FFN, cfg.Hidden); err != nil {
			return err
		}
	} else {
		gateMat, ok := st.fast.mats[l.Gate[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP gate matrix was not uploaded")
		}
		upMat, ok := st.fast.mats[l.Up[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP up matrix was not uploaded")
		}
		// Two separate matrices: lay each row as [gate | up] so silu_mul_rows reads the same
		// interleaved layout the grouped matrix produces.
		for r := range n {
			rowIn := devOff(in, r*cfg.Hidden*4)
			rowGate := devOff(gateOut, r*2*cfg.FFN*4)
			rowUp := devOff(rowGate, cfg.FFN*4)
			if err := gemmRows(st.fast.handle, gateMat.Ptr(), rowIn, rowGate, 1, cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
			if err := gemmRows(st.fast.handle, upMat.Ptr(), rowIn, rowUp, 1, cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
		}
	}
	rowsArg, ffnArg := int32(n), int32(cfg.FFN)
	if err := st.ep.siluRowsK.LaunchOn(st.fast.stream,
		cuda.Dim3{X: uint32((n*cfg.FFN + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
		[]unsafe.Pointer{unsafe.Pointer(&gateOut), unsafe.Pointer(&gateOutPtr),
			unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
		return err
	}
	return gemmRows(st.fast.handle, down.Ptr(), gateOutPtr, out, n, cfg.Hidden, cfg.FFN)
}

func (e *epState) ensureRows(ctx *cuda.Context, cfg EPConfig, rows int) error {
	if e.rows >= rows {
		return nil
	}
	if e.rows > 0 {
		if err := e.freeRows(ctx); err != nil {
			return err
		}
	}
	allocs := []struct {
		dst *cuda.Buffer
		n   int
	}{
		{&e.xBuf, rows * cfg.Hidden},
		{&e.gateUp, rows * 2 * cfg.FFN},
		{&e.gate, rows * cfg.FFN},
		{&e.partial, rows * cfg.Hidden},
	}
	for _, a := range allocs {
		buf, err := ctx.Alloc(a.n * 4)
		if err != nil {
			_ = e.freeRows(ctx)
			return fmt.Errorf("qmat: EP batch buffer %d floats: %w", a.n, err)
		}
		*a.dst = buf
	}
	var err error
	if e.outPin, err = ctx.AllocHost(rows * cfg.Hidden * 4); err != nil {
		_ = e.freeRows(ctx)
		return fmt.Errorf("qmat: EP batch pinned output: %w", err)
	}
	if e.xPin, err = ctx.AllocHost(rows * cfg.Hidden * 4); err != nil {
		_ = e.freeRows(ctx)
		return fmt.Errorf("qmat: EP batch pinned input: %w", err)
	}
	e.rows = rows
	return nil
}

func (e *epState) freeRows(ctx *cuda.Context) error {
	var errs []error
	for _, buf := range []*cuda.Buffer{&e.xBuf, &e.gateUp, &e.gate, &e.partial} {
		if buf.Size() > 0 {
			if err := ctx.Free(*buf); err != nil {
				errs = append(errs, err)
			}
			*buf = cuda.Buffer{}
		}
	}
	for _, pin := range []*cuda.HostBuffer{&e.outPin, &e.xPin} {
		if pin.Size() > 0 {
			if err := ctx.FreeHost(*pin); err != nil {
				errs = append(errs, err)
			}
			*pin = cuda.HostBuffer{}
		}
	}
	e.rows = 0
	return errors.Join(errs...)
}

func (e *epState) close(ctx *cuda.Context) error {
	if e == nil {
		return nil
	}
	var errs []error
	if e.buf.Size() > 0 {
		if err := ctx.Free(e.buf); err != nil {
			errs = append(errs, err)
		}
	}
	if err := e.freeRows(ctx); err != nil {
		errs = append(errs, err)
	}
	if e.module != nil {
		if err := e.module.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
