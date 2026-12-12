// Package cuda binds the CUDA driver API without CGo and embeds the PTX for the quantized
// row-dot kernels.
//
// The driver shared object is opened at run time through purego, so the build stays
// CGO_ENABLED=0 and a host without a driver degrades to Available reporting false instead of
// failing to build or start. Only linux/amd64 has bindings; every other target compiles the
// stub in driver_stub.go, whose operations return ErrUnsupported. The absent platforms are
// absent on purpose rather than untested: CUDA itself runs on linux/arm64, but the row-dot
// kernels are compiled for compute_80 and there is no arm64 machine here to test the binding
// on, so claiming it is a claim nobody checked.
//
// # Context ownership
//
// The driver makes a context current per OS thread, and the Go scheduler moves goroutines
// between threads. Open therefore pins the calling goroutine to its OS thread with
// runtime.LockOSThread for the lifetime of the Context, and every method -- including Close --
// must be called from that goroutine and one at a time. There is no mutex: serialising the
// calls would make concurrent use look supported while the context's current-thread state and
// the numerical contract still assume a single owner. The methods compare the caller's OS
// thread with the one Open recorded and return an error rather than letting a call from another
// goroutine act on that thread's own current context; Open likewise refuses a second context on
// a goroutine that already has one. The lock is dropped by Close; a Context that is never closed
// keeps its goroutine on that thread until the goroutine exits.
//
// # Numerical contract
//
// kernels/rowdot.cu reproduces internal/quant's BlockCodec.DotRow bit for bit: blocks in
// ascending order, Q4_0's low nibbles before the high ones, each product as (q * d) * v, and
// __fmul_rn/__fadd_rn compiled with -fmad=false so every step rounds where the Go expression
// rounds. This package does not import internal/quant; the comparison lives in the tests and
// the benchmark, which are the only callers today. The contract covers finite block scales,
// which is what a checkpoint stores: __half2float does not preserve a binary16 NaN payload the
// way f16.ToFloat32 does, so a NaN scale would not be bit-identical.
//
// # Scope
//
// The row-dot kernels are the optional device path behind llama.Options.GPUDevice (and
// serve/bench --gpu-device): internal/qmat uploads the selected encoded matrices and owns the
// worker goroutine, while the CPU remains the default for every command. The stream and graph
// types are an evaluation prototype for docs/performance.md -- capturing a token's kernel
// sequence only pays when the whole sequence is device-resident -- and no inference path
// captures graphs today.
package cuda
