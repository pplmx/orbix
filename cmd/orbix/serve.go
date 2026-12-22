package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"time"

	"github.com/pplmx/orbix/internal/engine"
	"github.com/pplmx/orbix/internal/llama"
	"github.com/pplmx/orbix/internal/otel"
	"github.com/pplmx/orbix/internal/server"
)

// otelResource is the set of attributes describing the process, as opposed to the work it does.
//
// service.name is Required by the resource conventions. Nothing from gen_ai.* belongs here: those
// describe one operation and are set on the span. The model is still recorded, under this
// repository's own prefix, because a collector separating two deployments by checkpoint needs it
// at the process level and no semantic convention offers a resource attribute for it.
func otelResource(version, model string) []otel.Attribute {
	return []otel.Attribute{
		otel.StringAttr("service.name", "orbix"),
		otel.StringAttr("service.version", version),
		otel.StringAttr("orbix.model", model),
	}
}

// newHTTPServer builds the server with the timeouts this service needs.
//
// ReadHeaderTimeout is small because headers are small. IdleTimeout needs an explicit value:
// net/http falls back to ReadTimeout, and ReadTimeout cannot be set here because it bounds the
// whole request including the handler's run, which for a generation that streams for minutes
// would cut the response off mid-flight. Zero for both means an idle keep-alive socket is held
// for the life of the process -- measured, 30 idle connections held 30 descriptors.
//
// WriteTimeout is left unset for the same reason as ReadTimeout: a slow generation is a
// legitimate response, not a slow client.
func newHTTPServer(h http.Handler, idle, readHeader time.Duration) *http.Server {
	return &http.Server{
		Handler:           h,
		ReadHeaderTimeout: readHeader,
		IdleTimeout:       idle,
	}
}

// newHTTPServerWithRequests gives every request a base context the caller can cancel.
//
// Shutdown needs it. http.Server.Shutdown stops accepting and waits for handlers to return, but
// nothing cancels their contexts, so a handler waiting for an engine that will not advance again
// has no reason to give up: it blocks until the process exits and the client receives nothing at
// all. Measured against this server, four non-streaming requests in flight at a 3-second grace
// all came back as curl exit 52, "empty reply from server"; the same four at a 60-second grace
// answered 200.
//
// With a cancellable base context, the handlers see Done, take their cancellation branch, and
// write a 503 the client can act on.
func newHTTPServerWithRequests(h http.Handler, idle, readHeader time.Duration,
	base context.Context) *http.Server {
	srv := newHTTPServer(h, idle, readHeader)
	srv.BaseContext = func(net.Listener) context.Context { return base }
	return srv
}

// accessLogger builds the request log for a --log-format value.
//
// Extracted from cmdServe so the three accepted spellings and the refusal are reachable without
// starting a server: cmdServe's body is a twenty-step setup that blocks on a listener, and none of
// it ran under any test, so a --log-format typo would have been caught by the operator rather than
// by the suite. Returning nil for "off" is the contract the server relies on -- it treats a nil
// Logger as silent rather than installing a discard handler.
func accessLogger(format string) (*slog.Logger, error) {
	switch format {
	case "off":
		return nil, nil
	case "text":
		return slog.New(slog.NewTextHandler(os.Stderr, nil)), nil
	case "json":
		return slog.New(slog.NewJSONHandler(os.Stderr, nil)), nil
	default:
		return nil, fmt.Errorf("serve: --log-format must be %s, not %q", logFormatChoices, format)
	}
}

// The log format is a switch whose default arm is an error, so the flag's initial value has to
// be one of the accepted spellings. Both are named here rather than at the two sites, so the
// help text, the default, and the error cannot drift apart.
const (
	defaultLogFormat = "text"
	logFormatChoices = "text, json, or off"
)

// cmdServe implements "orbix serve": the OpenAI-compatible HTTP server.
func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	model := modelFlag(fs)
	addr := fs.String("addr", ":8080", "address to listen on")
	maxTokens := maxTokensFlag(fs, 256)
	maxActive := fs.Int("max-active", 8, "requests advanced per scheduling round")
	maxQueued := fs.Int("max-queued", 0,
		"requests accepted but not yet active before new ones are refused with 503 (0 = 8x --max-active)")
	cache := registerCacheFlags(fs, true)
	prefixCache := fs.Bool("prefix-cache", false, "reuse KV blocks across requests that share a prompt prefix (needs --blocks)")
	quantizedWeights := fs.Bool("quantized-weights", false,
		"keep Q4_0/Q8_0 matrices encoded instead of widening them at load. Measured on "+
			"Qwen2.5-0.5B Q4_0: 5.6x less resident memory and faster single-stream and "+
			"batch-8 decode; a one-sequence decode spins about half the workers, so it "+
			"uses more CPU per token. Only 2-D Q4_0/Q8_0 tensors are kept and load is "+
			"slower; measure your checkpoint")
	gpuDevice := gpuDeviceFlag(fs)
	gpuFast := gpuFastFlag(fs)
	gpuFull := gpuFullFlag(fs)
	gpuDevicesSpec := gpuDevicesFlag(fs)
	parallel := parallelFlag(fs)
	otlpEndpoint := fs.String("otlp-endpoint", "", "OTLP/HTTP collector for traces, e.g. http://localhost:4318; empty disables tracing")
	logFormat := fs.String("log-format", defaultLogFormat, "access log format: "+logFormatChoices)
	shutdownGraceFlag := fs.Duration("shutdown-grace", shutdownGrace,
		"how long a SIGTERM or SIGINT waits for in-flight responses before cutting them; "+
			"a cut stream ends with a finish_reason error chunk and without [DONE]")
	policy := fs.String("policy", "fifo", "admission policy when more requests are ready than --max-active: fifo, shortest, or fair")
	guard := registerGuardFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := rejectStrayArgs(fs); err != nil {
		return err
	}
	if err := resolveModel(fs, model); err != nil {
		return err
	}
	// Resolved after Parse so the flag/file wins over the environment; see resolveAPIKeys.
	apiKeys, err := resolveAPIKeys(guard.apiKeys.keys, *guard.apiKeyFile, os.Getenv)
	if err != nil {
		return err
	}
	// The policy is parsed here rather than after the model is opened: a typo used to cost a
	// full checkpoint load first, and the error then arrived from engine.New instead of naming
	// the flag. ParsePriority does not depend on the model, so there is nothing to gain by
	// checking it late.
	schedPolicy, err := engine.ParsePriority(*policy)
	if err != nil {
		return err
	}
	// Resolved once and used by both the banner and the drain. Reading *shutdownGraceFlag at
	// each site let a mutation of one pass every test: the banner would report the configured
	// value while the drain used the default, and nothing would notice.
	grace := *shutdownGraceFlag
	if err := validateServeFlags(serveFlags{
		model:          *model,
		addr:           *addr,
		maxTokens:      *maxTokens,
		maxActive:      *maxActive,
		maxQueued:      *maxQueued,
		cache:          cache,
		prefixCache:    *prefixCache,
		otlpEndpoint:   *otlpEndpoint,
		logFormat:      *logFormat,
		shutdownGrace:  grace,
		tlsCert:        *guard.tlsCert,
		tlsKey:         *guard.tlsKey,
		rateLimit:      *guard.rateLimit,
		rateBurst:      *guard.rateBurst,
		requestTimeout: *guard.requestTimeout,
		gpuDevice:      *gpuDevice,
		gpuFast:        *gpuFast,
		gpuFull:        *gpuFull,
		gpuDevices:     *gpuDevicesSpec,
		parallel:       *parallel,
	}); err != nil {
		return err
	}
	// The certificate pair is read before the model is opened. This is the one validation that
	// needs the files themselves, and it lives here rather than in validateServeFlags because
	// that function is pure flag checking; the ordering is the contract, not the location.
	var tlsPair *tlsKeypair
	if *guard.tlsCert != "" {
		tlsPair, err = loadServeTLS(*guard.tlsCert, *guard.tlsKey)
		if err != nil {
			return err
		}
	}
	var tlsConfig *tls.Config
	if tlsPair != nil {
		tlsConfig = tlsPair.Config()
	}
	// DefaultRateBurst is resolved once so the banner and the bucket describe the same number.
	burst := 0
	if *guard.rateLimit > 0 {
		burst = server.DefaultRateBurst(*guard.rateLimit)
		if *guard.rateBurst > 0 {
			burst = *guard.rateBurst
		}
	}
	// Timed from the same point `run --stats` times from: the metadata open, not the listen
	// call. A deployment sizing its readiness timeout is asking how long the process sits
	// holding no socket, which is this span plus the listener -- and the listener is
	// microseconds. `run` has always printed this figure and `serve` has never printed it,
	// which is the gap this closes: usage.md tells an operator that `/healthz` answering means
	// the weights are resident, and until now the one number that says how long that takes was
	// reachable only by watching the clock.
	loadStart := time.Now()
	// One open for the metadata, the tokenizer, the template and the config. This used to open
	// the file twice -- once here to check --block-size against the context, once below for the
	// tokenizer -- and engine.New reached into the loader for a third parse.
	//
	// The context length is needed before the pool is built, which is why the model is opened
	// before the engine: a --block-size wider than the window is refused rather than warned
	// about, like the --blocks check above. Both configurations start a server that serves text,
	// so the only signal would be the line claiming a feature the operator asked for, and a
	// warning under it reads as advice rather than as "this did not happen".
	m, err := openModel("serve", *model)
	if err != nil {
		return err
	}
	plan, err := planCache("serve", m.cfg, cache, false, *prefixCache)
	if err != nil {
		return err
	}
	tok, renderer := m.tok, m.renderer

	eng, err := engine.New(*model, engine.Options{
		MaxActive:        *maxActive,
		MaxQueued:        *maxQueued,
		Policy:           schedPolicy,
		Workers:          *cache.workers,
		BlockSize:        plan.blockSize,
		Blocks:           plan.blocks,
		PrefixCache:      *prefixCache,
		QuantizedWeights: *quantizedWeights,
		GPUDevice:        gpuDeviceOption(*gpuDevice),
		GPUFast:          *gpuFast,
		GPUFull:          *gpuFull,
		GPUDevices:       gpuDeviceList(*gpuDevicesSpec),
		Parallel:         *parallel,
	})
	if err != nil {
		return err
	}
	// Nothing below may serve a request after this runs, so it is deferred before the listener
	// exists: the GPU backend's buffers belong to the model, and a forward pass racing its
	// close would read freed device memory.
	defer func() { _ = eng.Close() }()
	// The counters exist only in the process, and a server's useful window is its lifetime, so
	// the shutdown path is where an operator or a soak run reads them. Registered after the
	// Close defer, so LIFO runs it first and the backend is still open.
	defer func() {
		if st, ok := eng.Model().GPUStats(); ok {
			fmt.Printf("gpu:        %d calls, %d kernels, %d rows, %v on device\n",
				st.Calls, st.Launches, st.Rows,
				time.Duration(st.DeviceNanos).Round(time.Millisecond))
		}
	}()
	cfg := eng.Model().Config()

	// Tracing is opt-in and off by default: a collector is one more thing that can be
	// down, and a server whose traces have nowhere to go should not behave differently.
	var traceExporter *otel.Exporter
	if *otlpEndpoint != "" {
		traceExporter, err = otel.NewExporter(otel.ExporterOptions{
			Endpoint: *otlpEndpoint,
			Resource: otelResource(version, cfg.Name),
		})
		if err != nil {
			return err
		}
		defer func() { _ = traceExporter.Close() }()
	}

	// The access log is opt-in at the format level but on by default in text: a server
	// that says nothing about the requests it served makes a failure indistinguishable
	// from a request that never arrived.
	accessLog, err := accessLogger(*logFormat)
	if err != nil {
		return err
	}

	srv, err := server.New(eng, tok, server.Config{
		ModelName:    cfg.Name,
		MaxTokens:    *maxTokens,
		ContextLen:   cfg.ContextLen,
		Temperature:  0,
		ChatRenderer: renderer,
		// The banner below names the fallback whenever the probe found one, so the server does
		// not repeat it per process. A template that renders the probe and then fails a real
		// conversation is still unannounced, and the server warns for that.
		ChatFallbackAnnounced: !renderer.UsesModelTemplate(),
		Trace:                 traceExporter,
		Logger:                accessLog,
		APIKeys:               apiKeys,
		RateLimit:             *guard.rateLimit,
		RateBurst:             burst,
		RequestTimeout:        *guard.requestTimeout,
	})
	if err != nil {
		return err
	}

	ln, err := listenForServe(*addr, tlsConfig)
	if err != nil {
		return err
	}
	// The listener's real address is what to print: :0 means the kernel picked a
	// port, and a caller (or a test) needs the one it got.
	url := serveScheme(tlsConfig) + "://" + ln.Addr().String()

	// Requests get a context of their own so a drain that runs out of grace can cancel them.
	// It is separate from the pump's context, which has to keep the engine advancing until the
	// in-flight responses are done with it.
	// The cause is what a streaming handler reads to tell a shutdown cut from a client hangup
	// or a configured deadline: both look like context.Canceled, and only the cause can name
	// "the server is shutting down".
	reqCtx, cancelRequests := newServeRequestContext()
	defer cancelRequests()
	httpSrv := newHTTPServerWithRequests(srv.Handler(), 120*time.Second, 10*time.Second, reqCtx)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv.StartPump(ctx)
	// Readiness is published only now: the engine exists, the pump that advances sequences is
	// running, and the listener is bound. /readyz answering 200 is therefore the same promise
	// /healthz makes today -- a request will be served -- while staying a separate route so a
	// future async load has somewhere to report "not yet" without failing a liveness probe.
	srv.MarkReady()

	// The reloader owns the files, not the request path: a successful key reload swaps the
	// server's hash snapshot atomically and a successful certificate reload swaps the
	// listener's GetCertificate pointer. A bad file logs and leaves the old value serving.
	reloader := newServeReloader(*guard.apiKeyFile, tlsPair, srv, nil)
	if reloader.needsReload() {
		// The files were read before the model load, which can take minutes. Re-read once now
		// that the process owns a listener, so a Secret rotated during that load is applied
		// before the first request rather than waiting for the next change/SIGHUP.
		reloader.Reload("startup")
		go reloader.Run(ctx)
	}
	// Subscribe before the banner so a SIGHUP sent as soon as the address is visible is
	// handled rather than taking the default action. The poll covers Windows, which has no
	// SIGHUP; on Unix either path works.
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, reloadSignals...)
	defer signal.Stop(sig)

	fmt.Printf("orbix serving %s on %s\n", cfg, url)
	queued := defaultQueued(*maxQueued, *maxActive)
	fmt.Printf("scheduling: %d active, %d queued max, %s policy\n", *maxActive, queued, schedPolicy)
	for _, line := range serveHardeningBanner(srv.APIKeyCount(), *guard.apiKeyFile, *guard.tlsCert,
		*guard.rateLimit, burst, *guard.requestTimeout) {
		fmt.Println(line)
	}
	fmt.Printf("%s", shutdownNote(grace))
	// The weights, before any cache exists. LoadWeights widens every tensor to float32 once,
	// so this figure follows the parameter count and not the file size -- and it is usually
	// the largest number an operator has to plan around. Nothing else prints it: the model
	// summary above gives no count, and `run --stats` reports params only to a caller who asked
	// for stats on a one-shot generation. On Llama 3.2 1B it is 4.6 GiB, which a 553 MiB file
	// gives no hint of.
	weightForm := "4 bytes per parameter, widened from the file at load"
	if eng.Model().W.Quantized() {
		weightForm = "encoded Q4_0/Q8_0 matrices, other tensors widened"
	}
	fmt.Printf("weights:    %s resident (%s)\n",
		humanBytes(weightsResidentBytes(eng.Model().W)), weightForm)
	for _, line := range gpuBannerLines(gpuBannerInfoFor(eng.Model()), *gpuFull) {
		fmt.Println(line)
	}
	// Beside the weights because the two answer one question together: what this process costs,
	// and how long it took to cost it. Printed after the listener is up, since the engine is
	// built before net.Listen -- so the figure is already complete when it is printed, and a
	// reader timing startup from the log does not have to know the socket came later.
	fmt.Printf("load:       %v to read the file and build the engine\n",
		time.Since(loadStart).Round(time.Millisecond))
	// Say what the contiguous cache costs, which nothing else reports. A paged cache prints
	// its pool size below from the pool itself; a contiguous one reserves a whole context per
	// accepted request, so the backlog multiplies whatever one request costs and the model
	// file size says nothing about it. For a small model that is a few MB; for a 4k-context
	// model with a wide KV it is hundreds, and the operator reading this at startup is the one
	// who can still change the flags.
	if *cache.blocks == 0 {
		fmt.Printf("%s\n", contiguousMemoryNote(cfg, *maxActive, queued))
		// The number above is virtual, not resident: the arenas are one make per layer and
		// Linux only backs a page when it is first written, so a server can look healthy
		// while holding a reservation it could never fault in. Saying so is the difference
		// between an operator who changes the flags now and one who finds out when a burst
		// of long requests drives the process into the OOM killer.
		if note := reservationWarning(cfg, *maxActive, queued); note != "" {
			fmt.Printf("%s\n", note)
		}
	}
	// Report which chat format is in use. A fallback is not an error -- the server
	// still answers -- but an operator who sees oddly shaped replies should be able to
	// tell whether the model's own format was applied.
	if traceExporter != nil {
		fmt.Printf("traces:     %s (OTLP/HTTP)\n", redactURLCredentials(*otlpEndpoint))
	}
	if accessLog != nil {
		// stderr is named because it is not where this banner goes. A deployment that captures
		// only stdout -- which several container platforms do by default -- gets the banner and
		// none of the access log, and this line is the only place the operator can learn that
		// from the server itself. Measured: redirecting only stdout produced six banner lines
		// and zero request records.
		fmt.Printf("access log: %s (on stderr, not stdout)\n", *logFormat)
	}
	fmt.Println(chatFormatNote(renderer))
	// The paged cache's lines belong with the contiguous one's, above the address: everything
	// before "POST" describes what was configured, and that line announces the server is
	// ready. Printing the pool after it put two configuration figures -- and, worse, the
	// capacity warning -- below the line a reader takes as "nothing more follows", which is
	// how a warning that only appears at startup gets missed. The contiguous branch above
	// already had this order; only the paged one was split.
	if pool := eng.Pool(); pool != nil {
		fmt.Printf("kv cache:   paged, %d blocks x %d positions, %s shared\n",
			pool.Blocks(), pool.BlockSize(), humanBytes(pool.Bytes()))
		if pool.PrefixIndex() != nil {
			fmt.Println("prefix cache: on (shared prompt prefixes reuse their KV blocks)")
		}
		if note := poolReservationWarning(pool.Bytes()); note != "" {
			fmt.Printf("%s\n", note)
		}
		if note := poolCapacityWarning(pool.Blocks()*pool.BlockSize(), eng.Model().Config().ContextLen); note != "" {
			fmt.Printf("%s\n", note)
		}
	}
	fmt.Printf("POST %s/v1/chat/completions\n", url)

	// A signal ends the server the way a caller would: stop accepting new requests, let the
	// ones in flight finish, then stop the pump and return.
	//
	// The order matters and used to be wrong. cancel() stops the pump, and the pump is what
	// advances every active sequence -- including the ones behind a streaming response. So
	// cancelling first and asking http.Server to drain afterwards left in-flight streams with
	// nothing to produce their next token: each one blocked until the grace period ran out,
	// the client got a truncated response, and the process exited with "context deadline
	// exceeded" for what was an ordinary Ctrl-C. Measured before the fix: a stream that had
	// produced 92 chunks was held for the full 5s and then cut.
	//
	// Now the drain comes first, which is what the grace period is for, and the pump is
	// stopped only once no response is waiting on it.
	//
	// The two cases look like two ways in, but only the signal is reachable on its own. The error
	// case needs Serve to return before the signal arrives, and the ways Serve returns early are
	// shutting the server down -- which only the signal case does before this point -- or the
	// listener breaking under it. The listener is made earlier in this function from *addr and
	// never leaves this function, so nothing can close it from outside. Measured with a
	// standalone httptest-shaped program: closing the listener under Serve returns "use of
	// closed network connection", not ErrServerClosed, so that path would reach the return err
	// below rather than the nil return.
	//
	// The signal case is covered end to end by TestServeStopsOnASignalAndReturns, which starts
	// this command against a fixture, raises SIGTERM and asserts a nil return. It needs no
	// parameter because signal.Notify both subscribes *and* disables the default action, so a
	// process that has subscribed survives its own SIGTERM -- including the test binary, which
	// subscribes first and lets this call subscribe second. What the signal case does -- drain
	// first, stop the pump after -- is separately covered through drainAndStop, which has its
	// own tests and full statement coverage.
	//
	// Statement coverage is not discriminating power: settleHandlers sat inside drainAndStop
	// with every line executed and no test that noticed it being removed. Replacing its body
	// with `_ = httpSrv` left the whole CLI suite green, so it now has
	// TestSettleHandlersLetsACancelledHandlerAnswer of its own.
	//
	// SIGHUP is the one signal in this channel that is not a shutdown: it reloads the key/TLS
	// files and loops. SIGINT and SIGTERM take the drain path below.
	errCh := make(chan error, 1)
	go func() { errCh <- httpSrv.Serve(ln) }()

	for {
		select {
		case err := <-errCh:
			cancel()
			srv.Shutdown()
			if err != nil && !errors.Is(err, http.ErrServerClosed) {
				return err
			}
			return nil
		case received := <-sig:
			if isReloadSignal(received) {
				reloader.Reload("SIGHUP")
				continue
			}
			fmt.Println("\nshutting down")
			return drainAndStop(httpSrv, cancelRequests, func() {
				cancel()
				srv.Shutdown()
			}, grace)
		}
	}
}

// newServeRequestContext returns the base context every request derives from, with a cancel
// function that carries server.ErrShuttingDown as the cause. The cause distinguishes a drain
// cut from a client hangup or a request deadline in a streaming handler's in-band error text.
func newServeRequestContext() (context.Context, func()) {
	ctx, cancel := context.WithCancelCause(context.Background())
	return ctx, func() { cancel(server.ErrShuttingDown) }
}

// shutdownGrace is the default bound on how long an in-flight response may delay a shutdown.
//
// It is a default rather than a constant because five seconds is not long enough for a real
// generation. Measured on this engine: Llama 3.2 1B produces 64 tokens in 5.04 s and 128 in
// 10.4 s; TinyLlama 1.1B needs 5.17 s for 64; Qwen2.5-0.5B needs 3.41 s. So an ordinary reply
// from a modest model already sits at or past the grace, and a rolling restart will cut it. So
// this value is a starting point, not a guarantee that replies finish.
//
// `--shutdown-grace` lets a deployment choose: a few seconds for a service whose clients retry,
// minutes for one that would rather finish than restart fast.
const shutdownGrace = 5 * time.Second

// shutdownSettle bounds how long a cancelled handler gets to write its response after a drain
// has expired. Writing a status is not work that takes time; the bound is here so a handler that
// ignores its cancellation cannot hold the process open.
const shutdownSettle = 2 * time.Second

// shutdownNote reports the effective drain grace as a banner line.
//
// The line exists so an operator can see that --shutdown-grace took effect without waiting for a
// signal. The wiring behind it is checked in two places: this banner for the value the flag
// produced, and TestServeStopsOnASignalAndReturns, which takes the command through the signal
// branch and hands that same value to drainAndStop. What the banner adds is the case the signal
// test cannot show -- a reader learning the grace from a running server rather than from a test.
//
// It names the consequence rather than only the number. "5s" alone does not tell a reader what
// happens at five seconds; "then they are cut" does, and it is the fact a streaming client sees.
func shutdownNote(grace time.Duration) string {
	if grace == 0 {
		// Zero is a special case worth spelling out: "0s grace, then they are cut" reads like a
		// mistake rather than a choice.
		return "shutdown:  configured not to wait; in-flight responses are cut immediately\n"
	}
	return fmt.Sprintf("shutdown:  %s grace for in-flight responses, then they are cut\n", grace)
}

// drainAndStop stops an HTTP server and the engine pump behind it, in that order.
//
// It is a function rather than four inline calls because the order is the whole point and
// was wrong: the pump advances every active sequence, so stopping it before the drain leaves
// each in-flight streaming response with nothing to produce its next token. The response
// then blocks until the grace period expires, the client gets a truncated stream, and the
// process reports "context deadline exceeded" for an ordinary Ctrl-C. Measured before the
// fix: a stream that had emitted 92 chunks was held for the full 5s and then cut; after it,
// the same stream finished intact in 1.9s and the client waited 0.4s.
//
// A response that outlives the grace period is the documented behaviour of a bounded drain,
// not a failure: the signal asked for a shutdown within the grace and got one. Saying so
// beats an "error:" line that reads like a crash, and the exit code stays success because
// nothing failed.
//
// The drain's own return value is otherwise passed through: a listener failure is worth
// reporting.
func drainAndStop(httpSrv *http.Server, cancelRequests, stopPump func(), grace time.Duration) error {
	ctx, done := context.WithTimeout(context.Background(), grace)
	defer done()
	err := httpSrv.Shutdown(ctx)
	// Whatever is still running now has no reason to finish on its own, so it is told to stop
	// and given a moment to write its answer. Shutdown has already given up on waiting, but the
	// connections are still open: a handler that returns within this window still reaches the
	// client, which is the difference between a 503 and a connection that dies silently.
	cancelRequests()
	settleHandlers(httpSrv)
	// The pump stops after the drain, whichever way the drain ended: a stream that outlived
	// the grace period was cut by Shutdown, and leaving the pump running would keep advancing
	// a sequence nobody can read.
	stopPump()
	if err != nil && errors.Is(err, context.DeadlineExceeded) {
		fmt.Printf("shutdown: a response was still in flight when the %s grace expired; it was cut\n", grace)
		return nil
	}
	return err
}

// settleHandlers waits for handlers that were cancelled to write their responses.
//
// A second Shutdown is the wait: the first one returned when its context expired, but it closed
// the listener and the connections are still open, so a handler that returns now still reaches
// its client. Calling Shutdown again blocks until every handler has returned, and the bounded
// context keeps a handler that ignores its cancellation from holding the process open.
//
// The alternative was to let cmdServe return, which exits the process and takes the pending
// writes with it -- measured as curl exit 52, "empty reply from server", for four requests in
// flight at a 3-second grace.
func settleHandlers(httpSrv *http.Server) {
	ctx, done := context.WithTimeout(context.Background(), shutdownSettle)
	defer done()
	// The error is the deadline expiring, which is this function's own bound rather than a
	// failure: a handler that has still not returned by then is one nothing can help.
	_ = httpSrv.Shutdown(ctx)
}

// chatFormatNote is the banner line saying which chat format requests will use.
//
// It is a function rather than two Printf calls in cmdServe for the same reason
// contiguousMemoryNote is: docs/usage.md quotes this line verbatim, twice, and a quote with no
// test behind it drifts. It had already drifted -- the page wrote "chat: neutral transcript"
// with one space where the code emits seven, which is the column the other banner lines line
// up on. Nothing noticed, because nothing read the output.
//
// The parenthesised reason is what makes a fallback actionable: "neutral transcript" alone
// tells an operator their replies are oddly shaped but not why.
func chatFormatNote(renderer *engine.ChatRenderer) string {
	if renderer.UsesModelTemplate() {
		return "chat:       model template"
	}
	return fmt.Sprintf("chat:       neutral transcript (%s)", renderer.FallbackReason())
}

// kvBytesPerRequest is the KV cost of one sequence holding its whole context.
//
// One formula, three call sites: the contiguous-cache banner line, the warning that follows it,
// and bench's own contiguous line. They were three literal copies of the same expression, which
// is the shape where a correction lands in one of them. The arithmetic is written out here rather
// than derived from a constant so it stays readable next to its test: K and V, one float32 each,
// per position, per KV head, per layer.
func kvBytesPerRequest(cfg llama.Config) int64 {
	return int64(cfg.ContextLen) * int64(cfg.KVHeads) * int64(cfg.HeadDim) * 2 * 4 * int64(cfg.Layers)
}

// contiguousMemoryNote describes the KV footprint of the contiguous cache, which is the mode
// where the reservation is not obvious from a flag.
func contiguousMemoryNote(cfg llama.Config, maxActive, queued int) string {
	// A sequence reserves its whole context the moment it is accepted, so the worst case is
	// every slot plus every queued request holding one.
	perRequest := kvBytesPerRequest(cfg)
	total := saturatingProduct(perRequest, reservedSlots(maxActive, queued))
	return fmt.Sprintf("kv cache:   contiguous, about %s per request, %s for %d active + %d queued",
		humanBytes(perRequest), humanBytes(total), maxActive, queued)
}

// reservedSlots is maxActive+queued as an int64, saturated at MaxInt64.
//
// Both operands come from flags: --max-active accepts the whole int range and the default
// --max-queued is eight times it, so their sum can wrap negative before it is ever multiplied
// by the per-request cost. The banner and the warning would then print a negative slot count
// and a negative reservation while the server is configured as large as possible. Saturation
// turns that into the largest figure the report can express, which is what "effectively
// unlimited" means here.
func reservedSlots(maxActive, queued int) int64 {
	if queued > 0 && maxActive > math.MaxInt-queued {
		return math.MaxInt64
	}
	return int64(maxActive) + int64(queued)
}

// saturatingProduct returns a*b, or MaxInt64 when the product would overflow int64.
//
// Only used for display and threshold comparisons where a saturated value is the right
// answer. Both operands are non-negative at every call site.
func saturatingProduct(a, b int64) int64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

// poolReservationWarning says when a block pool reserves more than a machine should hand out
// casually, and returns "" when it does not.
//
// The pool allocates its whole backing store up front -- one slice per layer covering every
// block -- so the reservation is the block count times the per-block cost, whether or not the
// blocks are ever used. A block count that reads as a round number can therefore ask the
// kernel for tens of gigabytes, and the same virtual-not-resident caveat applies as for the
// contiguous cache: resident memory stays low until the blocks are touched.
func poolReservationWarning(reserved int64) string {
	if reserved <= 1<<30 {
		return ""
	}
	return fmt.Sprintf("warning:    the pool reserves all %s up front; a smaller --blocks lowers "+
		"it, and Linux commits pages only as blocks are used, so resident memory will be lower "+
		"until the pool fills.", humanBytes(reserved))
}

// poolCapacityWarning reports a pool whose total capacity is smaller than one request's
// context, which means no request can run to completion.
//
// The pool report above already prints the block count and the positions per block, so the
// shortage is derivable -- but it is not visible, and the failure arrives per request as a
// refusal. Measured with --blocks 1 --block-size 1 against a 128-position model: the server
// started, printed "paged, 1 blocks x 1 positions", accepted the connection, and refused
// every prompt longer than one token. A config that cannot serve anything should say so at
// startup, which is where the operator is still looking.
//
// The status is 400, not 503. It used to say 503, and when that refusal became a 400 for
// requests whose size can never be met, this line kept advertising the old one -- the
// warning was the only place a reader saw a status, and TestPoolCapacityWarning asserted
// "503" because that is what the code produced. Both moved together in that change; the
// wording now names the status the server actually sends.
//
// This mirrors poolReservationWarning in the other direction: that one warns about a pool too
// large to be free, this one about a pool too small to be useful.
func poolCapacityWarning(capacity, contextLen int) string {
	if capacity >= contextLen || contextLen <= 0 {
		return ""
	}
	return fmt.Sprintf("warning:    the pool holds %d positions but one request needs up to %d, "+
		"so requests longer than %d are refused with 400 (they can never fit, so retrying "+
		"does not help); raise --blocks or --block-size",
		capacity, contextLen, capacity)
}

// weightsResidentBytes is what the loaded weights occupy.
//
// The name says "resident" rather than "size" because those differ here: a 553 MiB Llama 3.2
// file holds 4.6 GiB once every tensor has been widened to float32, and the file size predicts
// neither this figure nor the peak the process reaches. Params counts every float32 the model
// holds -- including all of a mixture-of-experts model's experts, not just the ones a token
// routes to -- so multiplying by the width of a float32 is the whole calculation on the default
// path. A quantized load keeps some matrices encoded, and Weights.ResidentBytes subtracts the
// widening saved for each of them.
//
// A function rather than an inline expression so the arithmetic has a name a test can call.
// It was inline for one round, and the banner line it fed had no test at all.
func weightsResidentBytes(w *llama.Weights) int64 {
	return w.ResidentBytes()
}

// humanBytes renders a byte count the way an operator reads it: whole kibibytes below a
// mebibyte, one decimal place above that. The one-decimal rule applies at every scale above a
// mebibyte, gibibytes included -- there is no point at which the fraction is dropped again.
func humanBytes(n int64) string {
	// The divisors are powers of 1024 and the labels say so: MiB, not MB. bench.go already
	// labels the same arithmetic with MiB, and calling a binary megabyte a megabyte makes two
	// reports of the same pool disagree by the 4.9% between them.
	const (
		mib = 1 << 20
		gib = 1 << 30
	)
	switch {
	case n >= gib:
		return fmt.Sprintf("%.1f GiB", float64(n)/gib)
	case n >= mib:
		return fmt.Sprintf("%.1f MiB", float64(n)/mib)
	default:
		return fmt.Sprintf("%d KiB", n/(1<<10))
	}
}

// reservationWarning says when the contiguous reservation is large enough that the operator
// should choose a paged cache instead, and returns "" when it is not worth mentioning.
//
// The threshold is deliberately a round number rather than a fraction of the machine: the
// process cannot know how much memory it may use, and the point is to start the
// conversation, not to make the decision. A gibibyte is where the reservation stops being
// noise on a shared host.
func reservationWarning(cfg llama.Config, maxActive, queued int) string {
	const warnAbove = 1 << 30
	perRequest := kvBytesPerRequest(cfg)
	if saturatingProduct(perRequest, reservedSlots(maxActive, queued)) < warnAbove {
		return ""
	}
	return fmt.Sprintf(
		"warning:    this reservation is virtual, and Linux only commits a page when it is " +
			"written, so resident memory will look smaller than the figure above until long " +
			"requests touch the whole context. Use --blocks and --block-size to share one " +
			"pool instead of reserving a context per request.")
}

// defaultQueued is how many requests may wait when --max-queued is unset.
//
// Eight times the active slots rather than a fixed number because the useful backlog scales with the
// service: a server admitting 4 at a time wants a different depth from one admitting 64, and a
// constant would either starve the small one's retries or let the large one accept work it will not
// reach for minutes. The multiplication is the whole rule, so it is stated once and tested rather
// than living in the middle of the startup banner where nothing could reach it.
func defaultQueued(maxQueued, maxActive int) int {
	if maxQueued > 0 {
		return maxQueued
	}
	// Same overflow as engine.Options.MaxQueued: 8*maxActive wraps for a huge --max-active,
	// and the banner and the engine have to agree on the queue the server actually uses.
	if maxActive > math.MaxInt/8 {
		return math.MaxInt
	}
	return 8 * maxActive
}

// serveFlags is what cmdServe assembled from its flags, before anything is loaded.
//
// It exists so the checks and the assembly are separate: a reader following what serve does with
// a request no longer steps over a hundred lines of flag validation, and the checks have one exit
// point instead of eight.
type serveFlags struct {
	model          string
	addr           string
	maxTokens      int
	maxActive      int
	maxQueued      int
	cache          cacheFlags
	prefixCache    bool
	otlpEndpoint   string
	logFormat      string
	shutdownGrace  time.Duration
	tlsCert        string
	tlsKey         string
	rateLimit      float64
	rateBurst      int
	requestTimeout time.Duration
	gpuDevice      int
	gpuFast        bool
	gpuFull        bool
	gpuDevices     string
	parallel       string
}

// validateServeFlags checks every flag that can be wrong before anything is loaded.
//
// Every check is deliberately ahead of openModel. A typo in --addr or --otlp-endpoint used to
// cost a full checkpoint load first -- measured at 3.2 seconds on a 2 GB Qwen2 file -- and the
// error then arrived from net.Listen rather than naming the flag. Each comment below records
// what the check was measured doing before it existed.
func validateServeFlags(v serveFlags) error {
	if err := v.cache.validate("serve", false); err != nil {
		return err
	}
	// The hardening flags are checked by the same function here and in their own tests, so a
	// rule added there cannot be used by one command and forgotten by serve.
	if err := validateGuardFlags(v.tlsCert, v.tlsKey, v.rateLimit, v.rateBurst, v.requestTimeout); err != nil {
		return err
	}
	// -1 is the CPU path, and every non-negative value is a device index the loader will open
	// or report. Anything below -1 is a typo that would otherwise become "off" silently, and an
	// operator who typed -2 believes they selected something.
	if v.gpuDevice < -1 {
		return fmt.Errorf("serve: --gpu-device must be -1 (CPU) or a non-negative device index, got %d", v.gpuDevice)
	}
	devices, err := parseGPUDevices(v.gpuDevices)
	if err != nil {
		return fmt.Errorf("serve: %w", err)
	}
	if v.parallel != "" && v.parallel != "pp" && v.parallel != "tp" && v.parallel != "ep" && v.parallel != "dcp" {
		return fmt.Errorf("serve: --parallel %q is not supported; use pp, tp, ep or dcp", v.parallel)
	}
	if len(devices) > 0 {
		if v.parallel != "pp" && v.parallel != "tp" && v.parallel != "ep" && v.parallel != "dcp" {
			return fmt.Errorf("serve: --gpu-devices requires --parallel pp, tp, ep or dcp")
		}
		if v.parallel == "ep" {
			if !v.gpuFast {
				return fmt.Errorf("serve: --parallel ep requires --gpu-fast")
			}
		} else if !v.gpuFast || !v.gpuFull {
			return fmt.Errorf("serve: --gpu-devices requires --gpu-fast and --gpu-full")
		}
		if v.gpuDevice >= 0 {
			return fmt.Errorf("serve: --gpu-devices is exclusive with --gpu-device")
		}
	} else if v.parallel != "" {
		return fmt.Errorf("serve: --parallel requires --gpu-devices")
	}
	if v.gpuFull && !v.gpuFast {
		return fmt.Errorf("serve: --gpu-full requires --gpu-fast (the whole-layer device path needs the fast backend)")
	}
	if len(devices) == 0 {
		if v.gpuFull && v.gpuDevice < 0 {
			return fmt.Errorf("serve: --gpu-full requires --gpu-device (device KV/attention runs on a CUDA device)")
		}
		if v.gpuFast && v.gpuDevice < 0 {
			return fmt.Errorf("serve: --gpu-fast requires --gpu-device (the fast path runs on a CUDA device)")
		}
	}
	if v.maxActive < 1 {
		return fmt.Errorf("serve: --max-active must be at least 1")
	}
	// Prefix reuse lives in the paged cache: a contiguous arena has no block index to
	// attach a previous request's KV to. Accepting the flag without --blocks silently ran a
	// contiguous server with no reuse, and the startup log said "kv cache: contiguous" with
	// no mention of the flag at all -- so an operator who passed it believed reuse was on.
	// A malformed endpoint does not fail the exporter: it is built, every send fails, and the
	// spans are dropped into the counter. That is the right behaviour for a collector that is
	// down -- the server must keep serving -- but not for a typo, which would silently disable
	// the tracing the operator just asked for. Checked here with the other flags, before the
	// model is opened, so a bad value is reported without loading 8 GB first.
	if v.otlpEndpoint != "" {
		shown := redactURLCredentials(v.otlpEndpoint)
		u, uerr := url.Parse(v.otlpEndpoint)
		if uerr != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
			return fmt.Errorf("serve: --otlp-endpoint %q is not an http(s) URL with a host", shown)
		}
		// A port outside 1..65535 would pass url.Parse and then fail at every send as "invalid
		// port", dropping every span into the counter while the operator believes tracing is on.
		// Same rule healthcheck --addr applies, from the same helper.
		if err := checkFlagURLPort("--otlp-endpoint", v.otlpEndpoint, u); err != nil {
			return fmt.Errorf("serve: %w", err)
		}
		// The exporter posts to endpoint+"/v1/traces" by string concatenation, so a query or
		// fragment does not survive it: "http://host:4318?x=1" becomes a path "/" with query
		// "x=1/v1/traces", and "http://host:4318#frag" puts the appended "/v1/traces" in the
		// fragment, so the request path is "/" and every span misses the collector's trace
		// endpoint. Only the dropped counter would show it. Refused here rather than silently
		// stripped, because the operator who wrote the query expected it to reach the collector.
		if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
			return fmt.Errorf("serve: --otlp-endpoint %q must not carry a query or fragment: "+
				"the exporter appends /v1/traces to the value, so either would be sent as part "+
				"of the path", shown)
		}
	}
	// A negative grace cannot be a bounded drain: context.WithTimeout with a negative duration
	// is already expired, so every shutdown would cut every response while claiming to drain.
	// Zero is allowed and means "do not wait", which is a real choice for a process whose
	// requests are already being retried elsewhere.
	if v.shutdownGrace < 0 {
		return fmt.Errorf("serve: --shutdown-grace must not be negative (0 means do not wait)")
	}
	// The listen address is checked here, with the other flags, for the reason --otlp-endpoint
	// is: net.Listen runs after engine.New, so a typo in --addr used to cost a full model load
	// before it was reported. Measured on the 2 GB Qwen2 file, `--addr not-an-addr` spent 3.2
	// seconds loading before failing.
	//
	// Only the syntax is checked, not availability: whether the port is free is a fact that can
	// change between this check and the listen, and binding early to find out would hold the
	// socket through the load. A malformed value is a different thing -- it cannot become valid
	// by waiting.
	//
	// The same ordering has a second consequence worth stating, because docs/usage.md promises
	// it: because nothing listens until the engine exists, a successful connection to /healthz
	// means the weights are resident. A readiness probe can rely on that. Measured on the
	// 553 MiB Llama 3.2 checkpoint: 6.3 s from process start to the first 200. It also means a
	// model that fails to load exits before any socket exists, rather than serving an unhealthy
	// instance -- measured, a missing file and a bad magic both exit 1 with the port still
	// closed.
	// ResolveTCPAddr alone is not enough: it accepts a service name, so "127.0.0.1:http"
	// resolves to port 80 and passes, then fails at net.Listen after the load. A port this
	// server binds is a number, and requiring one is what makes the check cover the whole
	// flag rather than the part Go's parser happens to reject.
	// An empty value is not caught by ResolveTCPAddr: it resolves "" to ":0", and net.Listen
	// then binds every interface on a kernel-chosen port. The server starts, prints that port,
	// and is reachable where the operator did not ask -- a typo in a shell wrapper that expanded
	// an unset variable. A missing port is a different failure; this one has no address at all.
	if v.addr == "" {
		return fmt.Errorf("serve: --addr must not be empty; give a listen address such as " +
			"127.0.0.1:8080, or :8080 for every interface (the default)")
	}
	if _, err := net.ResolveTCPAddr("tcp", v.addr); err != nil {
		return fmt.Errorf("serve: --addr %q is not a host:port to listen on: %w", v.addr, err)
	}
	if _, port, err := net.SplitHostPort(v.addr); err == nil {
		if _, perr := strconv.Atoi(port); perr != nil {
			return fmt.Errorf("serve: --addr %q has a port that is not a number (%q); "+
				"a service name would be resolved before the listen, which is not what this "+
				"flag says", v.addr, port)
		}
	}
	// A negative backlog is not a smaller backlog: the reporting below treats anything <= 0
	// as "unset" and falls back to 8x --max-active, so -1 silently became 64 here. A typo
	// that produces a valid-looking server is worse than one that stops at the flag.
	if v.maxQueued < 0 {
		return fmt.Errorf("serve: --max-queued must not be negative (0 means 8x --max-active)")
	}
	// The budget reaches server.Config, which replaces anything <= 0 with 256. So a negative
	// value here is not "generate nothing" -- it is a server that hands every request which
	// omits max_tokens the 256-token default, and reports the reply as ordinary. Measured
	// against the 256-position fixture: `serve --max-tokens -5` started, answered a request
	// with no max_tokens field, and returned 253 tokens with finish_reason "length".
	//
	// Zero is refused for the same reason, and this is where serve's meaning of zero differs
	// from run's. run accepts 0 because it generates once into its own output, where "prefill
	// only" is observable. This flag is not a per-request budget: it is the default for
	// requests that omit max_tokens, and server.Config reads anything below 1 as 256. Accepting
	// 0 would therefore configure a 256-token default under a flag that says 0, which is the
	// silent substitution this check exists to prevent.
	//
	// A request that sends max_tokens: 0 is unaffected and is served: the field is a pointer on
	// the wire, so an explicit zero is distinguishable from an absent one, and that request
	// comes back empty with finish_reason "length". The message below said the server could not
	// express a zero-token request, which was wrong about the protocol -- measured, an explicit
	// zero has always been served -- and the reason for refusing the flag is the default, not
	// expressibility.
	if v.maxTokens < 1 {
		return fmt.Errorf("serve: --max-tokens must be at least 1; it sets the default for " +
			"requests that omit max_tokens, and 0 there would quietly become the 256-token " +
			"default rather than a zero-token reply")
	}
	if v.prefixCache && (*v.cache.blocks) == 0 {
		return fmt.Errorf("serve: --prefix-cache needs a paged cache; add --blocks (and " +
			"optionally --block-size), or drop --prefix-cache")
	}
	// --log-format was the one flag checked after the model was loaded, because the check lived
	// in accessLogger, which runs after openModel. Measured 2026-12-10 on the 284 MB synthetic
	// checkpoint: `--log-format bogus` took 303 ms to fail, against 4-5 ms for --addr,
	// --max-active and --otlp-endpoint, and the comment at the top of this function says every
	// check is deliberately ahead of openModel.
	//
	// accessLogger keeps its own default arm; this is the same decision made early, so the two
	// cannot disagree about which spellings are accepted.
	switch v.logFormat {
	case "off", "text", "json":
	default:
		return fmt.Errorf("serve: --log-format must be %s, not %q", logFormatChoices, v.logFormat)
	}
	return nil
}
