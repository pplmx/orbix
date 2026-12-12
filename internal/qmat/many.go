package qmat

import (
	"fmt"
	"math"

	"github.com/pplmx/orbix/internal/kernel"
)

// MatVecTarget is one matrix and its destination in a fused MatVec.
type MatVecTarget struct {
	// Dst receives Matrix @ v. It must hold at least Matrix.Rows() values; only that many are
	// written.
	Dst []float32
	// Matrix is the encoded weight matrix. It is not modified.
	Matrix *Matrix
}

// MatVecMany computes every target's product against the same v in one dispatch.
//
// A decode step is a chain of projections with a barrier between each pair, and several of them
// share their input: query, key and value all read the same normalized activation, as do the
// feed-forward gate and up projections. Three separate calls pay three dispatch-and-join
// barriers; this one pays a single barrier over the combined row set. The arithmetic is the same
// work either way, and each output element is still a sum over p in ascending order, so the
// values are bit-identical to calling MatVec once per target.
//
// Constraints, each reported rather than assumed:
//   - every target has a row dot product. A format without one has no fused path here; the
//     caller uses the per-tensor multiply instead, which is the only route for widened weights.
//   - all matrices have the same Cols, because they share v.
//   - each Dst is long enough for its matrix. Nothing here sizes a destination.
//
// The row groups of the whole call are flat: target 0's groups, then target 1's, and so on, with
// the last group of each matrix possibly short. Scheduling by groups rather than by rows keeps
// each group's four accumulators on one goroutine, and one short group per matrix is the most a
// call can leave on the one-row routine.
func MatVecMany(run *kernel.Runner, v []float32, targets []MatVecTarget) error {
	if len(targets) == 0 {
		return nil
	}
	if len(v) == 0 {
		return fmt.Errorf("qmat: MatVecMany has no activation values")
	}
	if targets[0].Matrix == nil {
		return fmt.Errorf("qmat: MatVecMany target 0 has no matrix")
	}
	cols := targets[0].Matrix.cols
	// groups[i+1] is how many row groups targets[:i+1] contribute in total, so target i owns
	// groups [groups[i], groups[i+1]).
	groups := make([]int, len(targets)+1)
	totalWork := 0
	for i, t := range targets {
		if t.Matrix == nil {
			return fmt.Errorf("qmat: MatVecMany target %d has no matrix", i)
		}
		if t.Matrix.codec.DotRow == nil {
			return fmt.Errorf("qmat: MatVecMany target %d is %s, which has no row dot product",
				i, t.Matrix.format)
		}
		if t.Matrix.cols != cols {
			return fmt.Errorf("qmat: MatVecMany target %d has %d columns, target 0 has %d",
				i, t.Matrix.cols, cols)
		}
		rows := t.Matrix.Rows()
		if len(t.Dst) < rows {
			return fmt.Errorf("qmat: MatVecMany target %d destination has %d values, need %d",
				i, len(t.Dst), rows)
		}
		if rows != 0 && cols > math.MaxInt/rows {
			return fmt.Errorf("qmat: MatVecMany target %d is %dx%d, too large to count",
				i, rows, cols)
		}
		work := rows * cols
		if totalWork > math.MaxInt-work {
			return fmt.Errorf("qmat: MatVecMany shapes are too large to count")
		}
		totalWork += work
		groups[i+1] = groups[i] + (rows+dotGroup-1)/dotGroup
	}
	if len(v) < cols {
		return fmt.Errorf("qmat: MatVecMany v has %d values, need %d", len(v), cols)
	}
	v = v[:cols]
	totalGroups := groups[len(targets)]

	runGroup := func(g int) {
		// targets are few (three for qkv, two for gate/up), so a linear scan is cheaper than
		// a search and keeps this closure free of a helper call.
		mi := 0
		for groups[mi+1] <= g {
			mi++
		}
		t := &targets[mi]
		matrix := t.Matrix
		row := (g - groups[mi]) * dotGroup
		rowBytes := matrix.rowBytes()
		remaining := matrix.Rows() - row
		count := min(dotGroup, remaining)
		dst := t.Dst[row : row+count]

		if count == dotGroup && matrix.codec.DotRow4 != nil {
			src := matrix.raw[row*rowBytes:]
			s0, s1, s2, s3 := matrix.codec.DotRow4(
				src,
				src[rowBytes:],
				src[2*rowBytes:],
				src[3*rowBytes:],
				v,
			)
			dst[0], dst[1], dst[2], dst[3] = s0, s1, s2, s3
			return
		}
		for k := range count {
			dst[k] = matrix.codec.DotRow(matrix.raw[(row+k)*rowBytes:], v)
		}
	}

	parts := min(run.Parts(totalWork), totalGroups)
	if parts <= 1 {
		for g := range totalGroups {
			runGroup(g)
		}
		return nil
	}
	chunk := (totalGroups + parts - 1) / parts
	run.Parallel(parts, func(c, slot int) {
		lo := c * chunk
		hi := min(lo+chunk, totalGroups)
		for g := lo; g < hi; g++ {
			runGroup(g)
		}
	})
	return nil
}
