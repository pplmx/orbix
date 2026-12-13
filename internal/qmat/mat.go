package qmat

import (
	"fmt"
	"math"
	"sync"

	"github.com/pplmx/orbix/internal/gguf"
	"github.com/pplmx/orbix/internal/kernel"
	"github.com/pplmx/orbix/internal/quant"
)

// maxBlock bounds the scratch a fused row decode needs. It is qkK, the 256-weight super-block
// of the K-quants, which is the largest block internal/quant defines. New refuses a format with
// a larger block rather than sizing the scratch to it: a silent short decode would read past the
// bytes of every block and produce plausible weights.
const maxBlock = 256

// Matrix is a weight matrix kept in its encoded GGUF block form.
//
// It is laid out like the float32 matrix a kernel takes -- ggml's row-major order, one row per
// output feature -- but each row is a whole number of encoded blocks. New owns the raw slice:
// the caller must not modify or reuse it.
//
// A Matrix is read-only after New and safe for concurrent use by several goroutines, which is
// what lets one forward pass split its rows across workers.
type Matrix struct {
	format gguf.QuantType
	rows   int
	cols   int
	codec  quant.BlockCodec
	raw    []byte
}

// Dequantize expands the matrix into dst row-major. The caller sizes dst to rows*cols; it is the
// load-time expansion sharding and other host-side transforms use.
func (m *Matrix) Dequantize(dst []float32) error { return m.dequantize(dst) }

// NewFloat32 builds an F32 matrix from row-major host weights. It is how tensor-parallel shards
// become ordinary uploadable matrices without a second codec.
func NewFloat32(rows, cols int, data []float32) (*Matrix, error) {
	if len(data) < rows*cols {
		return nil, fmt.Errorf("qmat: F32 matrix %dx%d needs %d values, got %d", rows, cols, rows*cols, len(data))
	}
	raw := make([]byte, rows*cols*4)
	for i, v := range data[:rows*cols] {
		u := math.Float32bits(v)
		raw[i*4] = byte(u)
		raw[i*4+1] = byte(u >> 8)
		raw[i*4+2] = byte(u >> 16)
		raw[i*4+3] = byte(u >> 24)
	}
	return New(rows, cols, gguf.F32, raw)
}

// New returns a matrix of rows x cols weights encoded as format in raw.
//
// cols is the contiguous dimension, so every row must be a whole number of format blocks and
// len(raw) must be exactly the encoded size of rows*cols weights. A matrix whose row does not
// end on a block boundary is refused rather than decoded with a shifted block: a block spans the
// end of one row and the start of the next, and a caller that split it would compute plausible
// but wrong products. Callers that need such a shape widen it instead.
func New(rows, cols int, format gguf.QuantType, raw []byte) (*Matrix, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("qmat: matrix shape %dx%d is not positive", rows, cols)
	}
	codec, ok := quant.BlockCodecFor(format)
	if !ok {
		return nil, fmt.Errorf("qmat: %s has no block decoder in this build", format)
	}
	if codec.Block < 1 || codec.Bytes < 1 {
		return nil, fmt.Errorf("qmat: %s has an invalid block layout (%d weights, %d bytes)",
			format, codec.Block, codec.Bytes)
	}
	if codec.Block > maxBlock {
		return nil, fmt.Errorf("qmat: %s blocks hold %d weights, more than the %d this build can decode at once",
			format, codec.Block, maxBlock)
	}
	if cols%codec.Block != 0 {
		return nil, fmt.Errorf("qmat: a %dx%d matrix of %s has rows of %d weights, which is not a "+
			"multiple of the format's %d-weight block", rows, cols, format, cols, codec.Block)
	}
	// The division is the overflow guard: converting the comparison to a product first can wrap
	// for a shape large enough to be lying, and a wrapped product can equal a real length.
	rowBytes := int64(cols) / int64(codec.Block) * int64(codec.Bytes)
	if rowBytes <= 0 || int64(rows) > int64(len(raw))/rowBytes ||
		int64(rows)*rowBytes != int64(len(raw)) {
		return nil, fmt.Errorf("qmat: %dx%d of %s needs %d bytes, got %d",
			rows, cols, format, int64(rows)*rowBytes, len(raw))
	}
	return &Matrix{format: format, rows: rows, cols: cols, codec: codec, raw: raw}, nil
}

// Rows returns the number of output features, one per encoded row.
func (m *Matrix) Rows() int { return m.rows }

// Cols returns the number of input features, the contiguous dimension.
func (m *Matrix) Cols() int { return m.cols }

// Format returns the tensor's quantization format.
func (m *Matrix) Format() gguf.QuantType { return m.format }

// Elems returns the number of weights the matrix holds.
//
// It is int64 because the encoded slice it was built from can be larger than a 32-bit int
// counts when the block holds several weights.
func (m *Matrix) Elems() int64 { return int64(m.rows) * int64(m.cols) }

// Bytes returns the number of encoded bytes the matrix holds resident.
func (m *Matrix) Bytes() int { return len(m.raw) }

// rowBytes returns the encoded size of one row.
func (m *Matrix) rowBytes() int { return m.cols / m.codec.Block * m.codec.Bytes }

// MatVec computes dst = m @ v, splitting output rows across the runner's workers.
//
// n and k are the caller's shape, and are checked against the matrix rather than used: they
// exist so a caller written against the float32 kernel can pass the same arguments, and a
// mismatch is an error instead of a partial result. Passing the shapes in also means a
// mistaken smaller matrix cannot silently leave the tail of dst unchanged.
//
// Bit-identical to kernel.MatVec over the widened matrix; see the package comment.
func (m *Matrix) MatVec(run *kernel.Runner, dst, v []float32, n, k int) error {
	if err := m.checkShape(n, k); err != nil {
		return err
	}
	if len(v) < k {
		return fmt.Errorf("qmat: v has %d values, need %d", len(v), k)
	}
	if len(dst) < n {
		return fmt.Errorf("qmat: dst has %d values, need %d", len(dst), n)
	}
	dst, v = dst[:n], v[:k]
	if m.codec.DotRow != nil {
		// The scheduling unit is a group of four output rows, not one row: a group shares a
		// worker so its four accumulators stay in one goroutine, and the group is the unit the
		// row routine interleaves.
		m.dotRowGroups(run, dst, v, n)
		return nil
	}
	// The generic arm decodes one block into scratch and adds it in place.
	parts := min(run.Parts(n*k), n)
	scratch := make([]float32, max(parts, 1)*m.codec.Block)
	if parts <= 1 {
		m.matVecRows(dst, v, 0, n, scratch)
		return nil
	}
	chunk := (n + parts - 1) / parts
	run.Parallel(parts, func(c, slot int) {
		lo := c * chunk
		hi := min(lo+chunk, n)
		if lo >= hi {
			return
		}
		m.matVecRows(dst, v, lo, hi, scratch[slot*m.codec.Block:(slot+1)*m.codec.Block])
	})
	return nil
}

// matVecRows computes output rows [lo,hi) for a format without a row dot product, decoding a
// block at a time into scratch and accumulating immediately in ascending order.
//
// Keeping the scratch at one block is what bounds the memory this path adds over the kernel: it
// is 128 bytes for Q4_0, against the row itself at 3.5 KiB widened.
func (m *Matrix) matVecRows(dst, v []float32, lo, hi int, scratch []float32) {
	rowBytes := m.rowBytes()
	block, blockBytes := m.codec.Block, m.codec.Bytes
	for row := lo; row < hi; row++ {
		src := m.raw[row*rowBytes:]
		var sum float32
		for b := range m.cols / block {
			m.codec.Decode(scratch, src[b*blockBytes:])
			base := b * block
			for l := range block {
				sum += scratch[l] * v[base+l]
			}
		}
		dst[row] = sum
	}
}

// dotRows fills dst[lo:hi] with the dot products of encoded rows lo..hi-1 against v.
//
// Whole groups of four go through DotRow4, which keeps four accumulators in flight; the
// remainder goes through DotRow one row at a time. The two produce identical bits, so where the
// group boundaries fall is a performance decision only -- a row is never split across a group.
func (m *Matrix) dotRows(dst, v []float32, lo, hi int) {
	rowBytes := m.rowBytes()
	row := lo
	if dot4 := m.codec.DotRow4; dot4 != nil {
		for ; row+4 <= hi; row += 4 {
			a := m.raw[row*rowBytes:]
			b := m.raw[(row+1)*rowBytes:]
			c := m.raw[(row+2)*rowBytes:]
			d := m.raw[(row+3)*rowBytes:]
			var s0, s1, s2, s3 float32
			s0, s1, s2, s3 = dot4(a, b, c, d, v)
			dst[row], dst[row+1], dst[row+2], dst[row+3] = s0, s1, s2, s3
		}
	}
	dot := m.codec.DotRow
	for ; row < hi; row++ {
		dst[row] = dot(m.raw[row*rowBytes:], v)
	}
}

// dotRowGroups fills dst with the dot products of dst's rows against v, scheduling groups of
// four output rows across the runner's workers.
//
// The group is the unit of both work and interleaving: a whole group runs on one goroutine so its
// four accumulators stay in one place, and the column count is divided by four rather than by
// one, so no worker's share ends in a one-row remainder.
func (m *Matrix) dotRowGroups(run *kernel.Runner, dst, v []float32, n int) {
	groups := (n + dotGroup - 1) / dotGroup
	parts := min(run.Parts(n*m.cols), groups)
	if parts <= 1 {
		m.dotRows(dst, v, 0, n)
		return
	}
	chunk := (groups + parts - 1) / parts
	run.Parallel(parts, func(c, slot int) {
		g := c * chunk
		if g >= groups {
			return
		}
		lo := g * dotGroup
		hi := min((g+chunk)*dotGroup, n)
		m.dotRows(dst, v, lo, hi)
	})
}

// dotGroup is the number of rows dotRows interleaves at once. Four is where the measurement
// stopped improving: from one row to four, Q4_0 goes 1118 -> 840 ns/row and Q8_0 958 -> 800
// (BenchmarkRowDotRows in internal/quant); eight rows measured 1408 ns/row because the
// accumulators and row pointers no longer fit in registers.
const dotGroup = 4

// MatMulTransposed computes dst = a @ mᵀ where m is stored as n x k and a is rows x k,
// splitting output columns across the runner's workers.
//
// n and k are the caller's shape and are checked against the matrix; rows is the number of
// activation rows and is returned in the shape check as well.
//
// Bit-identical to kernel.MatMulTransposed over the widened matrix.
func (m *Matrix) MatMulTransposed(run *kernel.Runner, dst, a []float32, rows, n, k int) error {
	if err := m.checkShape(n, k); err != nil {
		return err
	}
	if rows < 0 {
		return fmt.Errorf("qmat: negative row count %d", rows)
	}
	if len(a) < rows*k {
		return fmt.Errorf("qmat: a has %d values, need %d", len(a), rows*k)
	}
	if len(dst) < rows*n {
		return fmt.Errorf("qmat: dst has %d values, need %d", len(dst), rows*n)
	}
	dst, a = dst[:rows*n], a[:rows*k]
	if rows == 1 && m.codec.DotRow != nil {
		// One sequence decoding: the output columns are weight rows, so group them in fours and
		// hand whole groups to workers. Scheduling by column here would leave each worker with
		// a remainder of one to three columns done one row at a time.
		m.dotRowGroups(run, dst, a, n)
		return nil
	}
	parts := min(run.Parts(rows*n*k), n)
	if parts <= 1 {
		m.matMulCols(dst, a, rows, n, 0, n)
		return nil
	}
	chunk := (n + parts - 1) / parts
	// One pooled region for the call, a slot per worker. Taking a buffer inside every worker
	// put a mutex lock on the projection's critical path -- measured as ~9% of the batch-2
	// profile -- and the slots are padded so two workers' decoded rows cannot share a cache
	// line.
	// One slot per worker; the two-row arm decodes two weight rows per iteration, so its slot
	// holds two rows' worth. The slot length is what matMulColsRow is promised; stride is the
	// distance between slots, padded so neighbours cannot share a cache line.
	slotLen := m.cols
	if rows == 2 {
		slotLen *= 2
	}
	stride := alignedCols(slotLen)
	scratch := getScratch(parts * stride)
	defer putScratch(scratch)
	run.Parallel(parts, func(c, slot int) {
		lo := c * chunk
		hi := min(lo+chunk, n)
		if lo >= hi {
			return
		}
		m.matMulColsRow(dst, a, rows, n, lo, hi, scratch[slot*stride:slot*stride+slotLen])
	})
	return nil
}

// slotAlign is the number of float32s that keeps one worker's decoded row on its own cache
// lines. Two workers writing adjacent slots that share a line would ping-pong that line between
// cores; the batched decode hands one slot to each worker for the whole call.
const slotAlign = 16

// alignedCols rounds n up to whole slotAlign units.
func alignedCols(n int) int { return (n + slotAlign - 1) / slotAlign * slotAlign }

// scratchFree lists, per column count, decoded-row buffers that are not in use.
//
// One pool for the package rather than one per Matrix: a checkpoint has hundreds of matrices,
// and a pool per matrix retains a worker's worth of buffers for every one of them -- 128 rows of
// 896 weights for each attention projection alone is 57 MB, most of the memory this package
// exists to save. Keyed by column count because that is the only dimension a decoded row has.
var scratchFree = struct {
	mu sync.Mutex
	m  map[int][][]float32
}{m: make(map[int][][]float32)}

// scratchCapPerSize bounds what the pool keeps for one column count. A batched decode uses at
// most one buffer per worker; the cap only matters when a process serves models of many widths,
// where the alternative is that every width ever seen stays resident.
const scratchCapPerSize = 512

// getScratch returns a buffer of exactly cols float32s, reusing a returned one when available.
func getScratch(cols int) []float32 {
	scratchFree.mu.Lock()
	free := scratchFree.m[cols]
	if len(free) > 0 {
		buf := free[len(free)-1]
		scratchFree.m[cols] = free[:len(free)-1]
		scratchFree.mu.Unlock()
		return buf
	}
	scratchFree.mu.Unlock()
	return make([]float32, cols)
}

// putScratch returns a buffer obtained from getScratch.
func putScratch(buf []float32) {
	scratchFree.mu.Lock()
	cols := len(buf)
	if free := scratchFree.m[cols]; len(free) < scratchCapPerSize {
		scratchFree.m[cols] = append(free, buf)
	}
	scratchFree.mu.Unlock()
}

// matMulCols computes columns [jlo,jhi) of dst = a @ mᵀ.
//
// Every column is a weight row, so a column range is a range of encoded rows and the split
// never mixes two workers in one dot product. One weight row is decoded once into buf, then
// added to the activation rows' accumulators; that order is the reason the batch cost stays
// flat: the decode is paid once per weight row, not once per activation row.
func (m *Matrix) matMulCols(dst, a []float32, rows, n, jlo, jhi int) {
	size := m.cols
	if rows == 2 {
		size *= 2
	}
	buf := getScratch(size)
	defer putScratch(buf)
	m.matMulColsRow(dst, a, rows, n, jlo, jhi, buf)
}

// matMulColsRow computes columns [jlo,jhi) by decoding each weight row into buf once and adding
// it to every activation row.
//
// The activation rows are interleaved in groups of four, five, three, two, then one with the
// accumulators in local variables, so as many independent addition chains as the shape allows
// are in flight while the weight row is walked. The five-row group exists because a batch of five
// otherwise ran four rows and then one serial row; a batch of six now runs two three-row groups.
// Each output element still sums p in ascending order: a group's `s0..s4` each receive
// `a[r][p]*buf[p]` for p increasing, which is the same sequence the per-row dot product adds. The
// grouping is therefore invisible in the result and only changes how many accumulators the core
// can overlap.
//
// The loop over activation rows cannot be innermost with a slice of accumulators: that form was
// measured against this one and lost (BenchmarkMulVariants), because every weight then does a
// load and store of each accumulator instead of keeping it in a register.
//
// buf must hold Cols floats -- two rows' worth when rows is two, which is the arm that decodes
// two weight rows at once. The decode writes the whole row into it before the dots read it.
func (m *Matrix) matMulColsRow(dst, a []float32, rows, n, jlo, jhi int, buf []float32) {
	if rows == 2 {
		// Two activation rows and two weight rows decoded together put four accumulators in
		// flight; measured ~1.16x over the two-activation-row loop on the ffn shape.
		//
		// The length check is a contract guard, not caller validation: this arm is reached only
		// from MatMulTransposed, which owns the scratch. A short buffer would still slice --
		// capacity covers the next worker's slot -- and would silently share that worker's
		// memory, so the failure has to be made loud rather than left to the race detector.
		if len(buf) < 2*m.cols {
			panic(fmt.Sprintf("qmat: two-row arm needs %d scratch floats, got %d", 2*m.cols, len(buf)))
		}
		m.matMulColsPair2(dst, a, n, jlo, jhi, buf)
		return
	}
	block, blockBytes, rowBytes := m.codec.Block, m.codec.Bytes, m.rowBytes()
	cols := m.cols
	for j := jlo; j < jhi; j++ {
		src := m.raw[j*rowBytes:]
		for b := range cols / block {
			m.codec.Decode(buf[b*block:b*block+block], src[b*blockBytes:])
		}
		// Four-row groups first, but stop early on a remainder of five or six: five is one
		// five-row group instead of four rows plus a serial one, and six is two three-row
		// groups instead of four plus two. Both partitions were measured against the
		// alternatives (BenchmarkMulVariants); four can never be left over because the loop
		// consumes it.
		i := 0
		for ; i+4 <= rows && rows-i != 5 && rows-i != 6; i += 4 {
			a0 := a[i*cols : (i+1)*cols]
			a1 := a[(i+1)*cols : (i+2)*cols]
			a2 := a[(i+2)*cols : (i+3)*cols]
			a3 := a[(i+3)*cols : (i+4)*cols]
			var s0, s1, s2, s3 float32
			for p := range cols {
				w := buf[p]
				s0 += a0[p] * w
				s1 += a1[p] * w
				s2 += a2[p] * w
				s3 += a3[p] * w
			}
			dst[i*n+j] = s0
			dst[(i+1)*n+j] = s1
			dst[(i+2)*n+j] = s2
			dst[(i+3)*n+j] = s3
		}
		rem := rows - i
		if rem == 5 {
			a0 := a[i*cols : (i+1)*cols]
			a1 := a[(i+1)*cols : (i+2)*cols]
			a2 := a[(i+2)*cols : (i+3)*cols]
			a3 := a[(i+3)*cols : (i+4)*cols]
			a4 := a[(i+4)*cols : (i+5)*cols]
			var s0, s1, s2, s3, s4 float32
			for p := range cols {
				w := buf[p]
				s0 += a0[p] * w
				s1 += a1[p] * w
				s2 += a2[p] * w
				s3 += a3[p] * w
				s4 += a4[p] * w
			}
			dst[i*n+j] = s0
			dst[(i+1)*n+j] = s1
			dst[(i+2)*n+j] = s2
			dst[(i+3)*n+j] = s3
			dst[(i+4)*n+j] = s4
			i += 5
			rem = 0
		}
		for ; rem >= 3; rem -= 3 {
			a0 := a[i*cols : (i+1)*cols]
			a1 := a[(i+1)*cols : (i+2)*cols]
			a2 := a[(i+2)*cols : (i+3)*cols]
			var s0, s1, s2 float32
			for p := range cols {
				w := buf[p]
				s0 += a0[p] * w
				s1 += a1[p] * w
				s2 += a2[p] * w
			}
			dst[i*n+j] = s0
			dst[(i+1)*n+j] = s1
			dst[(i+2)*n+j] = s2
			i += 3
		}
		for ; rem >= 2; rem -= 2 {
			a0 := a[i*cols : (i+1)*cols]
			a1 := a[(i+1)*cols : (i+2)*cols]
			var s0, s1 float32
			for p := range cols {
				w := buf[p]
				s0 += a0[p] * w
				s1 += a1[p] * w
			}
			dst[i*n+j] = s0
			dst[(i+1)*n+j] = s1
			i += 2
		}
		if rem == 1 {
			aRow := a[i*cols : (i+1)*cols]
			var sum float32
			for p := range cols {
				sum += aRow[p] * buf[p]
			}
			dst[i*n+j] = sum
		}
	}
}

// matMulColsPair2 computes columns [jlo,jhi) for exactly two activation rows, decoding two
// weight rows per iteration into buf and accumulating four independent sums: (row 0, activation
// 0), (row 1, activation 0), (row 0, activation 1) and (row 1, activation 1).
//
// Every output still sums p in ascending order; what changes is that the two weight rows' decode
// arithmetic and four dots interleave, so the core has more independent work than the two-sum
// form. buf must hold two rows of Cols floats.
func (m *Matrix) matMulColsPair2(dst, a []float32, n, jlo, jhi int, buf []float32) {
	cols := m.cols
	block, blockBytes, rowBytes := m.codec.Block, m.codec.Bytes, m.rowBytes()
	b0 := buf[:cols]
	b1 := buf[cols : 2*cols]
	a0 := a[:cols]
	a1 := a[cols : 2*cols]
	j := jlo
	for ; j+1 < jhi; j += 2 {
		src0 := m.raw[j*rowBytes:]
		src1 := m.raw[(j+1)*rowBytes:]
		for b := range cols / block {
			m.codec.Decode(b0[b*block:b*block+block], src0[b*blockBytes:])
			m.codec.Decode(b1[b*block:b*block+block], src1[b*blockBytes:])
		}
		var s00, s10, s01, s11 float32
		for p := range cols {
			w0, w1 := b0[p], b1[p]
			x0, x1 := a0[p], a1[p]
			s00 += x0 * w0
			s10 += x1 * w0
			s01 += x0 * w1
			s11 += x1 * w1
		}
		dst[j], dst[n+j] = s00, s10
		dst[j+1], dst[n+j+1] = s01, s11
	}
	for ; j < jhi; j++ {
		src := m.raw[j*rowBytes:]
		for b := range cols / block {
			m.codec.Decode(b0[b*block:b*block+block], src[b*blockBytes:])
		}
		var s0, s1 float32
		for p := range cols {
			w := b0[p]
			s0 += a0[p] * w
			s1 += a1[p] * w
		}
		dst[j], dst[n+j] = s0, s1
	}
}

// Row decodes one row -- one output feature's weights -- into dst.
//
// dst must hold at least Cols values and only the first Cols are written. The row is validated
// against the matrix, so an out-of-range token index is an error here rather than a read from
// another row's bytes.
func (m *Matrix) Row(dst []float32, row int) error {
	if row < 0 || row >= m.rows {
		return fmt.Errorf("qmat: row %d outside a matrix of %d rows", row, m.rows)
	}
	if len(dst) < m.cols {
		return fmt.Errorf("qmat: dst has %d values, need %d for one row", len(dst), m.cols)
	}
	block, blockBytes := m.codec.Block, m.codec.Bytes
	src := m.raw[row*m.rowBytes():]
	for b := range m.cols / block {
		m.codec.Decode(dst[b*block:b*block+block], src[b*blockBytes:])
	}
	return nil
}

// FirstNonFinite returns the index and value of the first decoded weight that is NaN or an
// infinity, and reports false when every weight is finite.
//
// The index is counted over weights in row-major order, which is the order the decoder fills
// them in, so it can be compared with the position a widened slice would name. Decoding each
// block into a small scratch buffer is what keeps the load-time check from materialising the
// matrix it is checking.
func (m *Matrix) FirstNonFinite() (index int64, value float32, ok bool) {
	block, blockBytes, rowBytes := m.codec.Block, m.codec.Bytes, m.rowBytes()
	scratch := make([]float32, block)
	for row := range m.rows {
		src := m.raw[row*rowBytes:]
		for b := range m.cols / block {
			m.codec.Decode(scratch, src[b*blockBytes:])
			base := b * block
			for l, w := range scratch {
				if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
					return int64(row*m.cols + base + l), w, true
				}
			}
		}
	}
	return 0, 0, false
}

// checkShape reports the matrix's shape when the caller's differs.
func (m *Matrix) checkShape(n, k int) error {
	if n != m.rows || k != m.cols {
		return fmt.Errorf("qmat: matrix is %dx%d, caller asked for %dx%d", m.rows, m.cols, n, k)
	}
	return nil
}
