package qmat

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/pplmx/orbix/internal/cuda"
	"github.com/pplmx/orbix/internal/nccl"
)

// EPConfig is the geometry shared by every expert-parallel rank.
type EPConfig struct {
	Hidden  int
	FFN     int
	Experts int // local experts on this rank
}

// EPLayer is one layer's local expert matrices. Each matrix is [FFN,Hidden] for gate/up and
// [Hidden,FFN] for down. Down is uploaded with UploadFast; a non-nil GateUp entry is uploaded
// with UploadFastGroup and replaces that expert's Gate and Up matrices, which are only required
// with UploadFast when GateUp is nil.
type EPLayer struct {
	Gate   []*Matrix
	Up     []*Matrix
	Down   []*Matrix
	GateUp []*FastGroup // optional [gate rows | up rows] group per local expert
}

type epState struct {
	module    *cuda.Module
	siluRowsK *cuda.Kernel
	cfg       EPConfig
	layers    []EPLayer
	rows      int
	gateUp    cuda.Buffer
	gate      cuda.Buffer
	partial   cuda.Buffer
	xBuf      cuda.Buffer
	outPin    cuda.HostBuffer
	xPin      cuda.HostBuffer
	// NCCL exchange buffers. metaDev/metaPin carry the per-rank local-expert row counts;
	// rank 0 also keeps xchIn/xchOut and their pinned mirrors for every rank's rows.
	metaCap   int
	metaDev   cuda.Buffer
	metaPin   cuda.HostBuffer
	xchCap    int
	xchIn     cuda.Buffer
	xchOut    cuda.Buffer
	xchInPin  cuda.HostBuffer
	xchOutPin cuda.HostBuffer
}

// InitEP loads the activation kernels and keeps the local expert matrices. The matrices must be
// uploaded as EPLayer requires before this call; the GPU worker owns the resulting fast state.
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
		siluRowsK, err := module.Kernel("silu_mul_rows")
		if err != nil {
			_ = module.Close()
			return fmt.Errorf("qmat: EP kernel silu_mul_rows: %w", err)
		}
		st.ep = &epState{module: module, siluRowsK: siluRowsK, cfg: cfg, layers: layers}
		return nil
	})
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
		launches := 0
		for i, w := range work {
			if w.Rows <= 0 {
				return fmt.Errorf("qmat: EP batch entry %d has %d rows", i, w.Rows)
			}
			launchesFor, err := st.epExpertLaunches(layer, w.Expert, w.Rows)
			if err != nil {
				return err
			}
			launches += launchesFor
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
		g.launches.Add(uint64(launches))
		g.rows.Add(uint64(cfg.Hidden * total))
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// epExpertLaunches validates one local expert against the layer and returns the kernel launch
// count epFFNRows performs for rows of it: three launches for a grouped gate/up expert and two
// per row plus SiLU and down for an ungrouped one.
func (st *gpuState) epExpertLaunches(layer, expert, rows int) (int, error) {
	l := st.ep.layers[layer]
	if expert < 0 || expert >= len(l.Gate) || expert >= len(l.Up) || expert >= len(l.Down) {
		return 0, fmt.Errorf("qmat: EP expert %d outside local range", expert)
	}
	if expert < len(l.GateUp) && l.GateUp[expert] != nil {
		return 3, nil
	}
	return 2*rows + 2, nil
}

// epP2P is one point-to-point operation in an EP NCCL exchange group.
type epP2P struct {
	send  bool
	ptr   cuda.DevicePtr
	count int
	peer  int
}

// epGroup enqueues one group of NCCL Send/Recv operations on the fast stream and restores the
// worker's context afterwards. An empty operation list skips the group: a rank with no rows for
// a phase has no partner in that phase, and the matching sender or receiver skips it as well.
func (st *gpuState) epGroup(ops []epP2P) error {
	if len(ops) == 0 {
		return nil
	}
	if err := st.ctx.MakeCurrent(); err != nil {
		return err
	}
	if err := nccl.GroupStart(); err != nil {
		return err
	}
	stream := st.fast.stream.Handle()
	var errs []error
	for _, op := range ops {
		if op.count <= 0 {
			continue
		}
		var err error
		if op.send {
			err = st.nccl.Send(uintptr(op.ptr), op.count, op.peer, stream)
		} else {
			err = st.nccl.Recv(uintptr(op.ptr), op.count, op.peer, stream)
		}
		if err != nil {
			errs = append(errs, err)
		}
	}
	if err := nccl.GroupEnd(); err != nil {
		errs = append(errs, err)
	}
	if err := st.ctx.MakeCurrent(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// ExpertFFNExchangeNCCL runs one MoE layer's gathered expert work across every expert-parallel
// rank in one dispatch, using NCCL Send/Recv between rank 0 and each owner rank.
//
// Rank 0 holds the batch: work[r] lists rank r's local experts in strictly ascending local
// order and x concatenates every rank's rows in rank order (rank 0 first, then rank 1, ...),
// each rank's rows in its work order. The other ranks ignore work and x. widths is every rank's
// local expert count and must be identical on every rank.
//
// Each phase (metadata, input rows, result rows) is one NCCL group on the fast stream. Rank 0
// sends every peer a header of widths[r] row counts first, so a peer with no rows still learns
// it has no work; payload and result Send/Recv pairs are enqueued only for peers with rows, and
// both sides decide that from the same counts. Rank 0 keeps its own rows local. The returned
// slice on rank 0 holds the outputs in the same row order as x; every other rank returns nil.
func (g *GPU) ExpertFFNExchangeNCCL(layer int, widths []int, work [][]EPExpertWork, x []float32) ([]float32, error) {
	var out []float32
	err := g.dispatch(func(st *gpuState) error {
		if st.ep == nil {
			return fmt.Errorf("qmat: EP is not initialized")
		}
		if st.nccl == nil || st.fast == nil || st.fast.stream == nil {
			return fmt.Errorf("qmat: EP NCCL exchange requires NCCL and the fast stream")
		}
		if layer < 0 || layer >= len(st.ep.layers) {
			return fmt.Errorf("qmat: EP layer %d outside [0,%d)", layer, len(st.ep.layers))
		}
		rank, nranks := st.ncclRank, st.ncclRanks
		cfg := st.ep.cfg
		if nranks < 2 {
			return fmt.Errorf("qmat: EP NCCL exchange needs at least two ranks, got %d", nranks)
		}
		if len(widths) != nranks {
			return fmt.Errorf("qmat: EP exchange has %d rank widths for %d ranks", len(widths), nranks)
		}
		if widths[rank] != cfg.Experts {
			return fmt.Errorf("qmat: EP exchange rank %d has %d local experts, widths say %d", rank, cfg.Experts, widths[rank])
		}
		maxRows := int(^uint(0) >> 1)
		metaFloats := 0
		for i, w := range widths {
			if w <= 0 {
				return fmt.Errorf("qmat: EP exchange rank %d has %d local experts", i, w)
			}
			metaFloats += w
		}
		rankRows := make([]int, nranks)
		totalRows := 0
		counts := make([][]int, nranks)
		if rank == 0 {
			if len(work) != nranks {
				return fmt.Errorf("qmat: EP exchange rank 0 has %d rank work lists for %d ranks", len(work), nranks)
			}
			for r := range nranks {
				cs := make([]int, widths[r])
				prev := -1
				for i, w := range work[r] {
					if w.Rows <= 0 {
						return fmt.Errorf("qmat: EP exchange rank %d entry %d has %d rows", r, i, w.Rows)
					}
					if w.Rows > 1<<30 {
						return fmt.Errorf("qmat: EP exchange rank %d entry %d has %d rows, too many to send", r, i, w.Rows)
					}
					if w.Expert < 0 || w.Expert >= widths[r] {
						return fmt.Errorf("qmat: EP exchange rank %d entry %d expert %d outside [0,%d)", r, i, w.Expert, widths[r])
					}
					if w.Expert <= prev {
						return fmt.Errorf("qmat: EP exchange rank %d entry %d expert %d is out of ascending order after %d", r, i, w.Expert, prev)
					}
					prev = w.Expert
					cs[w.Expert] = w.Rows
					if w.Rows > maxRows-rankRows[r] {
						return fmt.Errorf("qmat: EP exchange rank %d has more rows than an int holds", r)
					}
					rankRows[r] += w.Rows
				}
				counts[r] = cs
				totalRows += rankRows[r]
			}
			if len(x) < totalRows*cfg.Hidden {
				return fmt.Errorf("qmat: EP exchange has %d rows and %d input values, want %d",
					totalRows, len(x), totalRows*cfg.Hidden)
			}
		}
		if err := st.ep.ensureExchange(st.ctx, cfg, metaFloats, totalRows, rank); err != nil {
			return err
		}
		stream := st.fast.stream
		var metaOps []epP2P
		if rank == 0 {
			off := 0
			for r := range nranks {
				for e, n := range counts[r] {
					*(*int32)(unsafe.Add(st.ep.metaPin.Ptr(), (off+e)*4)) = int32(n)
				}
				off += widths[r]
			}
			if err := st.ctx.CopyToAsync(stream, st.ep.metaDev, st.ep.metaPin, metaFloats*4); err != nil {
				return fmt.Errorf("qmat: upload EP exchange headers: %w", err)
			}
			off = 0
			for r := range nranks {
				if r != 0 {
					metaOps = append(metaOps, epP2P{
						send: true, ptr: devOff(st.ep.metaDev.Ptr(), off*4), count: widths[r], peer: r,
					})
				}
				off += widths[r]
			}
		} else {
			metaOps = append(metaOps, epP2P{
				send: false, ptr: st.ep.metaDev.Ptr(), count: widths[rank], peer: 0,
			})
		}
		if err := st.epGroup(metaOps); err != nil {
			return fmt.Errorf("qmat: EP exchange metadata: %w", err)
		}
		localCounts := counts[0]
		if rank != 0 {
			width := widths[rank]
			if err := st.ctx.CopyFromAsync(stream, st.ep.metaPin, st.ep.metaDev, width*4); err != nil {
				return fmt.Errorf("qmat: download EP exchange headers: %w", err)
			}
			if err := stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync EP exchange headers: %w", err)
			}
			localCounts = make([]int, width)
			for e := range localCounts {
				n := int(*(*int32)(unsafe.Add(st.ep.metaPin.Ptr(), e*4)))
				if n < 0 || n > 1<<30 {
					return fmt.Errorf("qmat: EP exchange rank %d expert %d has invalid row count %d", rank, e, n)
				}
				if n > maxRows-rankRows[rank] {
					return fmt.Errorf("qmat: EP exchange rank %d has more rows than an int holds", rank)
				}
				localCounts[e] = n
				rankRows[rank] += n
			}
		}
		localRows := rankRows[rank]
		if err := st.ep.ensureRows(st.ctx, cfg, localRows); err != nil {
			return err
		}
		var payloadOps []epP2P
		if rank == 0 {
			copy(st.ep.xchInPin.Float32s()[:totalRows*cfg.Hidden], x[:totalRows*cfg.Hidden])
			if err := st.ctx.CopyToAsync(stream, st.ep.xchIn, st.ep.xchInPin, totalRows*cfg.Hidden*4); err != nil {
				return fmt.Errorf("qmat: upload EP exchange rows: %w", err)
			}
			off := rankRows[0]
			for r := range nranks {
				if r == 0 {
					continue
				}
				if rankRows[r] > 0 {
					payloadOps = append(payloadOps, epP2P{
						send: true, ptr: devOff(st.ep.xchIn.Ptr(), off*cfg.Hidden*4),
						count: rankRows[r] * cfg.Hidden, peer: r,
					})
				}
				off += rankRows[r]
			}
		} else if localRows > 0 {
			payloadOps = append(payloadOps, epP2P{
				send: false, ptr: st.ep.xBuf.Ptr(), count: localRows * cfg.Hidden, peer: 0,
			})
		}
		if err := st.epGroup(payloadOps); err != nil {
			return fmt.Errorf("qmat: EP exchange input: %w", err)
		}
		inBuf, outBuf := st.ep.xBuf, st.ep.partial
		if rank == 0 {
			// Rank 0's rows start at offset 0 in both buffers; peers' rows follow in rank order.
			inBuf, outBuf = st.ep.xchIn, st.ep.xchOut
		}
		launches := 0
		rowOff := 0
		for expert, n := range localCounts {
			if n == 0 {
				continue
			}
			cost, err := st.epExpertLaunches(layer, expert, n)
			if err != nil {
				return err
			}
			launches += cost
			if err := st.epFFNRows(layer, expert, rowOff, n, inBuf, st.ep.gateUp, st.ep.gate, outBuf); err != nil {
				return fmt.Errorf("qmat: EP exchange layer %d expert %d: %w", layer, expert, err)
			}
			rowOff += n
		}
		var returnOps []epP2P
		if rank == 0 {
			off := rankRows[0]
			for r := range nranks {
				if r == 0 {
					continue
				}
				if rankRows[r] > 0 {
					returnOps = append(returnOps, epP2P{
						send: false, ptr: devOff(st.ep.xchOut.Ptr(), off*cfg.Hidden*4),
						count: rankRows[r] * cfg.Hidden, peer: r,
					})
				}
				off += rankRows[r]
			}
		} else if localRows > 0 {
			returnOps = append(returnOps, epP2P{
				send: true, ptr: st.ep.partial.Ptr(), count: localRows * cfg.Hidden, peer: 0,
			})
		}
		if err := st.epGroup(returnOps); err != nil {
			return fmt.Errorf("qmat: EP exchange output: %w", err)
		}
		if rank == 0 {
			if err := st.ctx.CopyFromAsync(stream, st.ep.xchOutPin, st.ep.xchOut, totalRows*cfg.Hidden*4); err != nil {
				return fmt.Errorf("qmat: download EP exchange results: %w", err)
			}
			if err := stream.Sync(); err != nil {
				return fmt.Errorf("qmat: sync EP exchange results: %w", err)
			}
			out = append([]float32(nil), st.ep.xchOutPin.Float32s()[:totalRows*cfg.Hidden]...)
		} else if err := stream.Sync(); err != nil {
			return fmt.Errorf("qmat: sync EP exchange: %w", err)
		}
		g.calls.Add(1)
		g.launches.Add(uint64(launches))
		g.rows.Add(uint64(cfg.Hidden * localRows))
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

// ensureExchange grows the NCCL metadata buffers on every rank and, on rank 0, the buffers that
// hold every rank's input and result rows. Any growth reallocates the whole set so the device
// and pinned sides never disagree about a capacity.
func (e *epState) ensureExchange(ctx *cuda.Context, cfg EPConfig, metaFloats, rows, rank int) error {
	if e.metaCap >= metaFloats && (rank != 0 || e.xchCap >= rows) {
		return nil
	}
	if err := e.freeExchange(ctx); err != nil {
		return err
	}
	fail := func(err error) error {
		if ferr := e.freeExchange(ctx); ferr != nil {
			return errors.Join(err, ferr)
		}
		return err
	}
	metaDev, err := ctx.Alloc(metaFloats * 4)
	if err != nil {
		return fmt.Errorf("qmat: EP exchange metadata buffer %d floats: %w", metaFloats, err)
	}
	e.metaDev = metaDev
	metaPin, err := ctx.AllocHost(metaFloats * 4)
	if err != nil {
		return fail(fmt.Errorf("qmat: EP exchange metadata pin: %w", err))
	}
	e.metaPin = metaPin
	e.metaCap = metaFloats
	if rank != 0 {
		return nil
	}
	bytes := rows * cfg.Hidden * 4
	if bytes == 0 {
		return nil
	}
	xchIn, err := ctx.Alloc(bytes)
	if err != nil {
		return fail(fmt.Errorf("qmat: EP exchange input buffer %d rows: %w", rows, err))
	}
	e.xchIn = xchIn
	xchOut, err := ctx.Alloc(bytes)
	if err != nil {
		return fail(fmt.Errorf("qmat: EP exchange output buffer %d rows: %w", rows, err))
	}
	e.xchOut = xchOut
	xchInPin, err := ctx.AllocHost(bytes)
	if err != nil {
		return fail(fmt.Errorf("qmat: EP exchange input pin: %w", err))
	}
	e.xchInPin = xchInPin
	xchOutPin, err := ctx.AllocHost(bytes)
	if err != nil {
		return fail(fmt.Errorf("qmat: EP exchange output pin: %w", err))
	}
	e.xchOutPin = xchOutPin
	e.xchCap = rows
	return nil
}

func (e *epState) freeExchange(ctx *cuda.Context) error {
	var errs []error
	for _, buf := range []*cuda.Buffer{&e.metaDev, &e.xchIn, &e.xchOut} {
		if buf.Size() > 0 {
			if err := ctx.Free(*buf); err != nil {
				errs = append(errs, err)
			}
			*buf = cuda.Buffer{}
		}
	}
	for _, pin := range []*cuda.HostBuffer{&e.metaPin, &e.xchInPin, &e.xchOutPin} {
		if pin.Size() > 0 {
			if err := ctx.FreeHost(*pin); err != nil {
				errs = append(errs, err)
			}
			*pin = cuda.HostBuffer{}
		}
	}
	e.metaCap = 0
	e.xchCap = 0
	return errors.Join(errs...)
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
	if err := e.freeRows(ctx); err != nil {
		errs = append(errs, err)
	}
	if err := e.freeExchange(ctx); err != nil {
		errs = append(errs, err)
	}
	if e.module != nil {
		if err := e.module.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
