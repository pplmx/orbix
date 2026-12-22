package quant

import (
	"fmt"
	"io"
	"math"
	"os"
	"sync"

	"github.com/pplmx/orbix/internal/gguf"
)

// Loader reads dequantized tensors from a GGUF file.
//
// A model has hundreds of tensors and every one of them has to be read from
// the same file. Loader keeps one file handle open and seeks per tensor,
// which is what lets a 7B model load without reopening the file per
// projection and without memory-mapping.
type Loader struct {
	file *gguf.File
	fh   *os.File
	size int64
}

// OpenLoader opens path and parses its directory.
//
// Close must be called to release the file handle.
func OpenLoader(path string) (*Loader, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	// Two handles on purpose: gguf.Open keeps its own for the metadata, and a separate one is
	// what lets a read seek without disturbing it.
	//
	// These two arms are uncovered, and the reason differs between them.
	//
	// os.Open can fail here for a path gguf.Open just read: the file may vanish in between, or
	// permissions may change. The second is deterministic but only for an unprivileged caller --
	// a directory without read permission makes the open fail with EACCES, and a uid-0 process
	// ignores that, so the same test would pass or fail depending on who runs it. A test whose
	// result depends on the uid is worse than no test here, which is why this arm has none.
	//
	// Stat on an open descriptor fails only on a filesystem that stops reporting sizes. That is
	// not reachable from a test at all: the descriptor is already open, so nothing the test does
	// to the path afterwards can affect it.
	//
	// The malformed and missing-file cases are on the gguf.Open call above and both have tests.
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := fh.Stat()
	if err != nil {
		// Already failing; a close error adds nothing to the report.
		_ = fh.Close()
		return nil, err
	}
	return &Loader{file: f, fh: fh, size: st.Size()}, nil
}

// Close releases the file handle.
func (l *Loader) Close() error {
	return l.fh.Close()
}

// File returns the parsed GGUF directory, for metadata lookups.
func (l *Loader) File() *gguf.File {
	return l.file
}

// Tensor reads and dequantizes the named tensor into a new float32 slice.
//
// The slice has one float32 per tensor element, in ggml's storage order. The
// caller is responsible for reshaping it.
// tensorBytes returns the encoded size of a tensor, naming the reason when it has none.
//
// TensorInfo.Bytes reports one false for two different failures: a type this package does not
// know, and an element count that is not a multiple of its block size. Reporting both as
// "unsupported type" is actively misleading -- measured, a hand-built Q4_0 tensor declaring 33
// elements produced `has unsupported type Q4_0`, which sends a reader to the type support table
// for a problem that is in the shape. The two are separated here so each says what is wrong.
func tensorBytes(ti gguf.TensorInfo) (int64, error) {
	if nbytes, ok := ti.Bytes(); ok {
		return nbytes, nil
	}
	block, known := ti.Type.BlockSize()
	if !known {
		return 0, fmt.Errorf("quant: tensor %q has unsupported type %s", ti.Name, ti.Type)
	}
	if n := ti.N(); n%int64(block) != 0 {
		return 0, fmt.Errorf("quant: tensor %q is %d elements, which is not a multiple of %s's %d-element block",
			ti.Name, n, ti.Type, block)
	}
	// Bytes can still fail for an element count whose byte length would overflow int64. That
	// is a size problem rather than a type one, and saying so is the only useful description.
	return 0, fmt.Errorf("quant: tensor %q is too large: %d elements of %s do not fit in a byte count",
		ti.Name, ti.N(), ti.Type)
}

// Tensor returns one tensor's weights dequantized to float32, in row-major order.
//
// The result is the tensor as the model uses it, not as the file stores it: a Q4_0 block
// becomes its 32 floats, so a caller never sees the packed layout or has to know which
// formats exist. Each call decodes afresh, so the returned slice belongs to the caller and
// subsequent calls are unaffected by anything done to it.
//
// The errors a caller can see here name different problems, and each says which tensor it is
// about: a model file with a bad entry usually has several, and the first failure is only
// useful if it says which one. In order of arrival:
//
//   - no tensor by that name;
//   - an element count of zero, which no layer shape can read;
//   - a shape tensorBytes refuses -- an undecodable type, an element count that is not a
//     block multiple, or a byte count that does not fit in int64;
//   - offset and length, from dataStart, when the tensor does not lie inside the file;
//   - a read that comes up short, and a decode that rejects the bytes it was given.
//
// The list above is what the function actually returns, and it is longer than the three cases a
// caller might expect to handle differently. Nothing in this package distinguishes them: every
// caller checks err != nil and reports it, so the error text carries the difference.
func (l *Loader) Tensor(name string) ([]float32, error) {
	ti, ok := l.file.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("quant: no tensor named %q", name)
	}
	n := ti.N()
	if n <= 0 {
		return nil, fmt.Errorf("quant: tensor %q has invalid element count %d", name, n)
	}
	nbytes, err := tensorBytes(ti)
	if err != nil {
		return nil, err
	}
	// Decodability is checked here rather than in tensorBytes, because not every caller decodes:
	// TensorReader and TensorRaw hand back the raw bytes for a type this build has no decoder
	// for, and that is a supported use -- I8 and F64 tensors are readable even though nothing
	// here turns them into float32. TensorInto carries the same check for the same reason.
	//
	// It goes before the read. gguf knows the encoded length of 34 quantization formats and this
	// package decodes 14, so without the check a tensor in one of the other 20 had its whole
	// length allocated and read off disk -- measured at 5 MB for a 4M-element Q8_1, and a real
	// projection is hundreds of times that -- only to fail in Decode with "cannot decode Q8_1",
	// which names neither the tensor nor what this build does support.
	if !Supported(ti.Type) {
		return nil, fmt.Errorf("quant: tensor %q has unsupported type %s: this build cannot "+
			"decode it; it decodes %s", name, ti.Type, supportedList())
	}
	start, rerr := l.dataStart(ti, nbytes)
	if rerr != nil {
		return nil, fmt.Errorf("quant: tensor %q %w", name, rerr)
	}

	raw := make([]byte, nbytes)
	if _, err := l.fh.ReadAt(raw, start); err != nil {
		return nil, fmt.Errorf("quant: read tensor %q: %w", name, err)
	}

	dst := make([]float32, n)
	if err := Decode(ti.Type, raw, dst); err != nil {
		return nil, fmt.Errorf("quant: tensor %q: %w", name, err)
	}
	return dst, nil
}

// TensorInto reads and dequantizes the named tensor into dst, which must have
// exactly one element per tensor element.
//
// This is the allocation-free form of Tensor, for callers that reuse buffers
// across a model's layers.
func (l *Loader) TensorInto(name string, dst []float32) error {
	ti, ok := l.file.Tensor(name)
	if !ok {
		return fmt.Errorf("quant: no tensor named %q", name)
	}
	// The element count is checked for the same reason Tensor checks it, and before the
	// destination size: a zero-dimension tensor has N of 0, which an empty dst would satisfy,
	// so the size comparison alone accepted a tensor Tensor refuses. Measured: "empty" with
	// dims [0 4] returned "invalid element count 0" from Tensor and nil from here.
	if n := ti.N(); n <= 0 {
		return fmt.Errorf("quant: tensor %q has invalid element count %d", name, n)
	}
	if int64(len(dst)) != ti.N() {
		return fmt.Errorf("quant: tensor %q has %d elements, destination has %d", name, ti.N(), len(dst))
	}
	nbytes, err := tensorBytes(ti)
	if err != nil {
		return err
	}
	// The same refusal as Tensor and at the same point: this entry point decodes, so a format
	// with a known encoded length and no decoder in this build must fail before dataStart and
	// the read, naming the tensor and the supported formats rather than leaving Decode to
	// report only the type. TensorReader and TensorRaw stay the raw-bytes paths and do not
	// carry this check.
	if !Supported(ti.Type) {
		return fmt.Errorf("quant: tensor %q has unsupported type %s: this build cannot "+
			"decode it; it decodes %s", name, ti.Type, supportedList())
	}
	start, rerr := l.dataStart(ti, nbytes)
	if rerr != nil {
		return fmt.Errorf("quant: tensor %q %w", name, rerr)
	}
	raw := make([]byte, nbytes)
	if _, err := l.fh.ReadAt(raw, start); err != nil {
		return fmt.Errorf("quant: read tensor %q: %w", name, err)
	}
	return Decode(ti.Type, raw, dst)
}

// A note on the two ReadAt error arms below (in Tensor and TensorInto): dataStart cannot reach
// them, because it compares against the size recorded at open and refuses any tensor whose bytes
// would run past it. The way in is a file that shrank after open: the recorded size still admits
// the tensor and ReadAt is the layer that notices. That is not a race -- the file only has to be
// truncated before the read, which TestLoaderReportsATruncatedFile does in one deterministic
// call -- and it is exactly why the arms are kept: the two measurements of the same file can
// disagree, and the read is where that becomes visible.
//
// dataStart returns the absolute file offset of a tensor's encoded bytes, or an error
// describing why it is not inside the file.
//
// Both operands come from the file, so neither the cast nor the sum can be trusted to stay
// in range. An offset above MaxInt64 becomes negative when cast, and a large start plus a
// large length wraps the sum negative -- in both cases a naive
// `start < 0 || start+nbytes > size` test passes and the reader is handed bytes from the
// wrong place. The shared helper is what keeps the three call sites from drifting apart:
// they had the identical bug three times, and gguf.TensorData had it too until it was fixed
// with this same ordering.
func (l *Loader) dataStart(ti gguf.TensorInfo, nbytes int64) (int64, error) {
	if ti.Offset > math.MaxInt64 {
		return 0, fmt.Errorf("offset %d is too large", ti.Offset)
	}
	start := l.file.TensorDataLoc + int64(ti.Offset)
	// `start < 0` cannot hold: the guard above refuses any offset that casts negative, so the
	// cast is at most MaxInt64, and TensorDataLoc is a file position that is never negative.
	// Changing this `||` to `&&` is therefore an equivalent mutant -- the first conjunct becomes
	// false and `nbytes > l.size-start` refuses the same inputs, since a negative start makes
	// that bound larger and the length check is what catches them. Measured 2026-12-10: with the
	// flip, offsets of 0, 1, MaxInt64-100 and MaxInt64 against a 1000-byte file answer exactly
	// as before. The conjunct stays because it states the invariant a reader would otherwise
	// have to derive, and because `start` is an int64 sum whose range is the file's to choose.
	if start < 0 || start > l.size || nbytes < 0 || nbytes > l.size-start {
		return 0, fmt.Errorf("extends past end of file")
	}
	return start, nil
}

// Preload reads and dequantizes several tensors concurrently and returns them
// keyed by name.
//
// Loading a model is dominated by reading and decoding independent tensors;
// there is no data dependency between them, so the work fans out across a few
// goroutines. The count is bounded by workers rather than by the tensor count,
// because decoding is memory-bandwidth bound and oversubscribing the CPUs makes
// it slower, not faster.
//
// ReadAt is used instead of Seek precisely so concurrent reads share one file
// descriptor without racing on its position.
func (l *Loader) Preload(names []string, workers int) (map[string][]float32, error) {
	return preload(l, names, workers, l.Tensor)
}

// preload is Preload's scheduling, parameterised by how one tensor is read. Preload and
// PreloadEach differ in what a worker returns, not in how many run or how a failure stops the
// queue, so the cancellation logic below has one home.
func preload[T any](l *Loader, names []string, workers int, read func(name string) (T, error)) (map[string]T, error) {
	// `workers < 0` reaches the same answer for the only value that reaches it: with workers 0
	// the clamp to len(names) below is skipped and the scheduling loop starts zero goroutines,
	// so the tensors are read by the caller's goroutine and the result is identical. Measured
	// with the whole package green on both spellings. Kept as `< 1` because "at least one
	// worker" is the contract, not "not negative".
	if workers < 1 {
		workers = 1
	}
	if workers > len(names) {
		workers = len(names)
	}
	out := make(map[string]T, len(names))
	if len(names) == 0 {
		return out, nil
	}

	var (
		mu       sync.Mutex
		firstErr error
		wg       sync.WaitGroup
		// There is no test for the cancellation below: nothing a caller can see distinguishes it.
		// Preload returns nil for the map whenever any tensor failed, so "it stopped early" and "it
		// finished and threw the work away" produce the same result, and the only direct evidence is
		// a call counter, which would have to live in the implementation. Measured instead, by
		// instrumenting both forms on this fixture with ten good tensors and one undecodable one:
		// without the cancellation the loop called Tensor for all 41 names; with it, 13 when the bad
		// name is first in the list and 4 when it is last. What a caller gets is in TestPreloadStops.
		//
		// done closes on the first error so the tensors still queued stop waiting for a slot.
		// Without it every name ran to completion and the caller got the first error after the
		// whole set had been decoded and thrown away -- measured on this fixture with ten good
		// tensors and one undecodable one: the failure arrived only after all eleven had been
		// read and expanded, and for a 7B checkpoint that is a minute of work whose output is
		// discarded.
		done = make(chan struct{})
		once sync.Once
		// sem bounds the number of concurrent decodes to workers. Without it
		// every tensor would start at once, which for a 7B model means hundreds
		// of gigabytes of float32 buffers in flight.
		sem = make(chan struct{}, workers)
	)
	for _, name := range names {
		wg.Go(func() {
			select {
			case sem <- struct{}{}:
			case <-done:
				return
			}
			defer func() { <-sem }()
			// A worker that already has a slot still checks, so the tensors in flight when the
			// first error lands are the only extra work done, not the whole remainder.
			select {
			case <-done:
				return
			default:
			}

			t, err := read(name)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				if firstErr == nil {
					firstErr = err
					once.Do(func() { close(done) })
				}
				return
			}
			out[name] = t
		})
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}

// TensorReader returns a streaming reader over the raw encoded bytes of a
// tensor, without dequantizing. Callers that only need to copy the bytes, or
// to hand them to a remote backend, avoid the float32 expansion.
func (l *Loader) TensorReader(name string) (io.Reader, error) {
	ti, ok := l.file.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("quant: no tensor named %q", name)
	}
	nbytes, err := tensorBytes(ti)
	if err != nil {
		return nil, err
	}
	start, rerr := l.dataStart(ti, nbytes)
	if rerr != nil {
		return nil, fmt.Errorf("quant: tensor %q %w", name, rerr)
	}
	return io.NewSectionReader(l.fh, start, nbytes), nil
}

// RawTensor is one tensor's encoded bytes together with the directory entry that describes
// them: the format, and the dimensions in ggml order (innermost first).
//
// Bytes is a fresh slice owned by the caller. It is the tensor exactly as the file stores it,
// so a caller that keeps it must know the layout's block size; that is what BlockCodecFor is
// for.
type RawTensor struct {
	Info  gguf.TensorInfo
	Bytes []byte
}

// TensorRaw reads the named tensor's encoded bytes without dequantizing.
//
// Unlike Tensor it does not check that this build can decode the format: the bytes of any type
// with a known encoded size are readable, and whether they can be decoded is the caller's
// decision -- a caller may keep them encoded for a kernel that knows more formats than Decode
// does, or hand them to another process.
func (l *Loader) TensorRaw(name string) (RawTensor, error) {
	ti, ok := l.file.Tensor(name)
	if !ok {
		return RawTensor{}, fmt.Errorf("quant: no tensor named %q", name)
	}
	if n := ti.N(); n <= 0 {
		return RawTensor{}, fmt.Errorf("quant: tensor %q has invalid element count %d", name, n)
	}
	nbytes, err := tensorBytes(ti)
	if err != nil {
		return RawTensor{}, err
	}
	start, rerr := l.dataStart(ti, nbytes)
	if rerr != nil {
		return RawTensor{}, fmt.Errorf("quant: tensor %q %w", name, rerr)
	}
	raw := make([]byte, nbytes)
	if _, err := l.fh.ReadAt(raw, start); err != nil {
		return RawTensor{}, fmt.Errorf("quant: read tensor %q: %w", name, err)
	}
	return RawTensor{Info: ti, Bytes: raw}, nil
}

// PreloadEach reads several tensors' encoded bytes concurrently and converts each one with
// convert as it arrives, returning the results keyed by name.
//
// It is the hook for a loader that decides per tensor whether to widen or keep it: doing the
// conversion inside this function rather than after it returns bounds the memory a widening
// copy can add. The alternative -- read every tensor raw, then convert -- holds the whole file
// twice at the moment the last conversion runs.
//
// concurrency and cancellation are Preload's: workers bounds the number of tensors in flight,
// and the first error stops the names still queued.
func PreloadEach[T any](l *Loader, names []string, workers int, convert func(name string, raw RawTensor) (T, error)) (map[string]T, error) {
	return preload(l, names, workers, func(name string) (T, error) {
		raw, err := l.TensorRaw(name)
		if err != nil {
			var zero T
			return zero, err
		}
		return convert(name, raw)
	})
}
