package qmat

import (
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
	Gate []*Matrix
	Up   []*Matrix
	Down []*Matrix
}

type epState struct {
	module *cuda.Module
	siluK  *cuda.Kernel
	cfg    EPConfig
	layers []EPLayer
	buf    cuda.Buffer // [gate | up] = 2*FFN floats
}

// InitEP loads the activation kernel and keeps the local expert matrices. Every matrix must be
// uploaded with UploadFast before this call; the GPU worker owns the resulting fast state.
func (g *GPU) InitEP(cfg EPConfig, layers []EPLayer) error {
	return g.dispatch(func(st *gpuState) error {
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
		buf, err := st.ctx.Alloc(2 * cfg.FFN * 4)
		if err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: EP gate/up buffer: %w", err)
		}
		st.ep = &epState{module: module, siluK: siluK, cfg: cfg, layers: layers, buf: buf}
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
		gate, ok := st.fast.mats[l.Gate[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP gate matrix was not uploaded")
		}
		up, ok := st.fast.mats[l.Up[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP up matrix was not uploaded")
		}
		down, ok := st.fast.mats[l.Down[expert]]
		if !ok {
			return fmt.Errorf("qmat: EP down matrix was not uploaded")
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
		upOut := devOff(gateOut, cfg.FFN*4)
		if err := st.fast.handle.SgemvRowMajor(uintptr(gate.Ptr()), uintptr(st.fast.xBuf.Ptr()),
			uintptr(gateOut), cfg.FFN, cfg.Hidden); err != nil {
			return err
		}
		if err := st.fast.handle.SgemvRowMajor(uintptr(up.Ptr()), uintptr(st.fast.xBuf.Ptr()),
			uintptr(upOut), cfg.FFN, cfg.Hidden); err != nil {
			return err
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
		g.launches.Add(5)
		g.rows.Add(uint64(cfg.Hidden))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (e *epState) close(ctx *cuda.Context) error {
	if e == nil {
		return nil
	}
	var err error
	if e.buf.Size() > 0 {
		err = ctx.Free(e.buf)
	}
	if e.module != nil {
		if e2 := e.module.Close(); e2 != nil && err == nil {
			err = e2
		}
	}
	return err
}
