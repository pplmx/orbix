//go:build linux && amd64

package cuda

import "fmt"

// This file is the CUDA graph prototype for the feasibility note in docs/performance.md. It is
// not on the inference path: the engine dispatches one projection per token today, and a graph
// only pays when a whole sequence of dependent kernels can be enqueued without a host
// round-trip. The API is deliberately small -- create a stream, capture launches into a graph,
// instantiate it, launch it, synchronize -- so the measurement answers "what does a graph
// cost" rather than building an execution engine around it.

const (
	// CU_STREAM_NON_BLOCKING: the stream does not implicitly synchronise with the legacy
	// default stream.
	streamNonBlocking = 0x1
	// CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: only the calling thread's work is captured, so a
	// capture on this context cannot pull in unrelated work from another goroutine.
	captureModeThreadLocal = 1
)

// Stream is a non-default CUDA stream owned by a Context.
//
// A stream follows the same ownership rule as its Context: every method must run on the
// goroutine that opened the context, and the stream must be closed before the context.
type Stream struct {
	ctx    *Context
	handle uintptr
}

// NewStream creates a non-blocking stream on the context.
func (c *Context) NewStream() (*Stream, error) {
	if err := c.check("cuStreamCreate"); err != nil {
		return nil, err
	}
	var handle uintptr
	if r := cuStreamCreate(&handle, streamNonBlocking); r != 0 {
		return nil, &DriverError{Op: "cuStreamCreate", Code: r}
	}
	return &Stream{ctx: c, handle: handle}, nil
}

func (s *Stream) check(op string) error {
	if s.handle == 0 {
		return fmt.Errorf("cuda: %s: stream is closed", op)
	}
	return s.ctx.check(op)
}

// Handle is the raw CUstream value, for libraries such as cuBLAS that take the stream directly.
func (s *Stream) Handle() uintptr { return s.handle }

// Sync waits until all work queued on the stream has completed.
func (s *Stream) Sync() error {
	if err := s.check("cuStreamSynchronize"); err != nil {
		return err
	}
	if r := cuStreamSynchronize(s.handle); r != 0 {
		return &DriverError{Op: "cuStreamSynchronize", Code: r}
	}
	return nil
}

// BeginCapture starts recording operations queued on the stream into a graph.
//
// The capture is thread-local. A stream already capturing, or a capture begun on another
// thread, is the driver's error to report; this method only checks ownership.
func (s *Stream) BeginCapture() error {
	if err := s.check("cuStreamBeginCapture"); err != nil {
		return err
	}
	if r := cuStreamBeginCapture(s.handle, captureModeThreadLocal); r != 0 {
		return &DriverError{Op: "cuStreamBeginCapture", Code: r}
	}
	return nil
}

// EndCapture ends the recording and returns the captured graph.
//
// The stream returns to normal execution immediately; the graph is inert until Instantiate.
func (s *Stream) EndCapture() (*Graph, error) {
	if err := s.check("cuStreamEndCapture"); err != nil {
		return nil, err
	}
	var handle uintptr
	if r := cuStreamEndCapture(s.handle, &handle); r != 0 {
		return nil, &DriverError{Op: "cuStreamEndCapture", Code: r}
	}
	return &Graph{ctx: s.ctx, handle: handle}, nil
}

// Close destroys the stream. Captured graphs and their instantiations are independent of it.
func (s *Stream) Close() error {
	if s.handle == 0 {
		return nil
	}
	handle := s.handle
	s.handle = 0
	if err := s.ctx.check("cuStreamDestroy"); err != nil {
		return err
	}
	if r := cuStreamDestroy(handle); r != 0 {
		return &DriverError{Op: "cuStreamDestroy", Code: r}
	}
	return nil
}

// Graph is a captured sequence of operations. It cannot run until it is instantiated.
type Graph struct {
	ctx    *Context
	handle uintptr
}

// Instantiate validates the captured graph and returns an executable form.
//
// Instantiation runs once, outside the measured per-token path; the returned GraphExec is what
// a launch calls.
func (g *Graph) Instantiate() (*GraphExec, error) {
	if g.handle == 0 {
		return nil, fmt.Errorf("cuda: cuGraphInstantiate: graph is closed")
	}
	if err := g.ctx.check("cuGraphInstantiate"); err != nil {
		return nil, err
	}
	var handle uintptr
	if r := cuGraphInstantiate(&handle, g.handle, 0); r != 0 {
		return nil, &DriverError{Op: "cuGraphInstantiateWithFlags", Code: r}
	}
	return &GraphExec{ctx: g.ctx, handle: handle}, nil
}

// Close destroys the captured graph. An instantiated GraphExec owns its own copy and is
// unaffected.
func (g *Graph) Close() error {
	if g.handle == 0 {
		return nil
	}
	handle := g.handle
	g.handle = 0
	if err := g.ctx.check("cuGraphDestroy"); err != nil {
		return err
	}
	if r := cuGraphDestroy(handle); r != 0 {
		return &DriverError{Op: "cuGraphDestroy", Code: r}
	}
	return nil
}

// GraphExec is an instantiated graph, ready to be launched any number of times.
type GraphExec struct {
	ctx    *Context
	handle uintptr
}

// Launch enqueues the whole graph on s. It is asynchronous; call Stream.Sync (or
// Context.Sync) before reading the graph's output. A nil stream means the default stream.
func (e *GraphExec) Launch(s *Stream) error {
	if e.handle == 0 {
		return fmt.Errorf("cuda: cuGraphLaunch: graph exec is closed")
	}
	if err := e.ctx.check("cuGraphLaunch"); err != nil {
		return err
	}
	var stream uintptr
	if s != nil {
		if s.ctx != e.ctx {
			return fmt.Errorf("cuda: cuGraphLaunch: stream belongs to another context")
		}
		if err := s.check("cuGraphLaunch"); err != nil {
			return err
		}
		stream = s.handle
	}
	if r := cuGraphLaunch(e.handle, stream); r != 0 {
		return &DriverError{Op: "cuGraphLaunch", Code: r}
	}
	return nil
}

// Close destroys the instantiated graph. Launches already enqueued still run; launching after
// Close is an error.
func (e *GraphExec) Close() error {
	if e.handle == 0 {
		return nil
	}
	handle := e.handle
	e.handle = 0
	if err := e.ctx.check("cuGraphExecDestroy"); err != nil {
		return err
	}
	if r := cuGraphExecDestroy(handle); r != 0 {
		return &DriverError{Op: "cuGraphExecDestroy", Code: r}
	}
	return nil
}
