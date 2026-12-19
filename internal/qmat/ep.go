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

// ExpertFFNBatch runs one local expert on rows inputs and returns one hidden row per input,
// using one GEMM stack and one silu_mul_rows launch for the whole group. The row list may repeat
// an input; the caller supplies x as [len(rows), hidden] already gathered.
func (g *GPU) ExpertFFNBatch(layer, expert int, x []float32, n int) ([][]float32, error) {
	var out [][]float32
	err := g.dispatch(func(st *gpuState) error {
		if st.ep == nil {
			return fmt.Errorf("qmat: EP is not initialized")
		}
		if layer < 0 || layer >= len(st.ep.layers) {
			return fmt.Errorf("qmat: EP layer %d outside [0,%d)", layer, len(st.ep.layers))
		}
		if n <= 0 || len(x) < n*st.ep.cfg.Hidden {
			return fmt.Errorf("qmat: EP batch has %d rows and %d input values, want %d rows of %d",
				n, len(x), n, st.ep.cfg.Hidden)
		}
		l := st.ep.layers[layer]
		if expert < 0 || expert >= len(l.Gate) || expert >= len(l.Up) || expert >= len(l.Down) {
			return fmt.Errorf("qmat: EP expert %d outside local range", expert)
		}
		cfg := st.ep.cfg
		// The grouped profile does not need the standalone gate/up handles; the fallback
		// profile below checks and uses them when no group was uploaded.
		down, ok := st.fast.mats[l.Down[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP down matrix was not uploaded")
		}
		if err := st.ep.ensureRows(st.ctx, cfg, n); err != nil {
			return err
		}
		copy(st.ep.xPin.Float32s()[:n*cfg.Hidden], x[:n*cfg.Hidden])
		if err := st.ctx.CopyToAsync(st.fast.stream, st.ep.xBuf, st.ep.xPin, n*cfg.Hidden*4); err != nil {
			return err
		}
		if expert < len(l.GateUp) && l.GateUp[expert] != nil {
			grp, ok := st.fast.groups[l.GateUp[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP gate/up group was not uploaded")
			}
			if err := gemmRows(st.fast.handle, grp.Ptr(), st.ep.xBuf.Ptr(),
				st.ep.gateUp.Ptr(), n, 2*cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
		} else {
			gate, ok := st.fast.mats[l.Gate[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP gate matrix was not uploaded")
			}
			up, ok := st.fast.mats[l.Up[expert]]
			if !ok {
				return fmt.Errorf("qmat: EP up matrix was not uploaded")
			}
			if err := gemmRows(st.fast.handle, gate.Ptr(), st.ep.xBuf.Ptr(),
				st.ep.gateUp.Ptr(), n, cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
			if err := gemmRows(st.fast.handle, up.Ptr(), st.ep.xBuf.Ptr(),
				devOff(st.ep.gateUp.Ptr(), n*cfg.FFN*4), n, cfg.FFN, cfg.Hidden); err != nil {
				return err
			}
		}
		gateUpPtr, gatePtr := st.ep.gateUp.Ptr(), st.ep.gate.Ptr()
		rowsArg, ffnArg := int32(n), int32(cfg.FFN)
		if err := st.ep.siluRowsK.LaunchOn(st.fast.stream,
			cuda.Dim3{X: uint32((n*cfg.FFN + 127) / 128), Y: 1, Z: 1}, cuda.Dim3{X: 128, Y: 1, Z: 1},
			[]unsafe.Pointer{unsafe.Pointer(&gateUpPtr), unsafe.Pointer(&gatePtr),
				unsafe.Pointer(&rowsArg), unsafe.Pointer(&ffnArg)}); err != nil {
			return err
		}
		if err := gemmRows(st.fast.handle, down.Ptr(), st.ep.gate.Ptr(), st.ep.partial.Ptr(), n, cfg.Hidden, cfg.FFN); err != nil {
			return err
		}
		if err := st.ctx.CopyFromAsync(st.fast.stream, st.ep.outPin, st.ep.partial, n*cfg.Hidden*4); err != nil {
			return err
		}
		if err := st.fast.stream.Sync(); err != nil {
			return err
		}
		host := st.ep.outPin.Float32s()
		out = make([][]float32, n)
		for i := range n {
			out[i] = append([]float32(nil), host[i*cfg.Hidden:(i+1)*cfg.Hidden]...)
		}
		g.calls.Add(1)
		g.launches.Add(5)
		g.rows.Add(uint64(cfg.Hidden * n))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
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
