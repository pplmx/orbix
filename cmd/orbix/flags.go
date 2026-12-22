package main

import (
	"flag"
	"fmt"
	"math"
	"net/url"
	"os"
	"strconv"
	"strings"
)

// The subcommands share a small set of flags, and before this file each one spelled
// them out: --model in four places, --max-tokens in four, the cache flags in three. The
// copies drifted -- one command explained --max-tokens as "tokens to generate" and
// another as "maximum tokens" -- so a reader comparing two commands' help output could
// not tell whether the difference was meaningful. Registering each flag once is what
// keeps the meaning in one place.

// modelFlag registers --model and returns the pointer to resolve it through.
func modelFlag(fs *flag.FlagSet) *string {
	return fs.String("model", "", "path to a GGUF model file (required, or set ORBIX_MODEL)")
}

// resolveModel fills in a model path from the environment when the flag was not given.
//
// The environment is read here rather than through a configuration library because there
// is exactly one variable and no configuration file: a library for merging flag, file,
// and environment sources would earn its place the moment a second source exists.
func resolveModel(fs *flag.FlagSet, model *string) error {
	if *model != "" {
		return nil
	}
	if v := os.Getenv("ORBIX_MODEL"); v != "" {
		*model = v
		return nil
	}
	return fmt.Errorf("%s: --model is required (or set ORBIX_MODEL)", fs.Name())
}

// rejectStrayArgs refuses positional arguments a command does not take.
//
// Go's flag package stops parsing at the first non-flag word, so `bench --model m extra
// --max-tokens 1` silently ignored every flag after "extra" and ran with the defaults. The
// commands below accept only flags; the argument and any flag stranded behind it are both
// named, because "unexpected argument" alone leaves the caller editing the wrong token.
func rejectStrayArgs(fs *flag.FlagSet) error {
	if fs.NArg() == 0 {
		return nil
	}
	args := fs.Args()
	for _, a := range args[1:] {
		if strings.HasPrefix(a, "-") {
			return fmt.Errorf("%s: unexpected argument %q; %s landed after it and was read "+
				"as an argument rather than a flag -- flags must come before it",
				fs.Name(), args[0], a)
		}
	}
	return fmt.Errorf("%s: unexpected argument %q", fs.Name(), args[0])
}

// checkFlagURLPort rejects an explicit port outside 1..65535 on a URL-shaped flag.
//
// url.Parse accepts any digits in the port position, including 0 and 99999, and the transport
// only rejects them at dial time as "invalid port" -- a failure that does not name the flag the
// operator typed and, for a server, happens after the model is loaded. An absent port is fine:
// http and https supply their own default. Shared by healthcheck's --addr and serve's
// --otlp-endpoint so the two cannot disagree about which endpoints are usable.
func checkFlagURLPort(flagName, value string, u *url.URL) error {
	port := u.Port()
	if port == "" {
		return nil
	}
	n, err := strconv.Atoi(port)
	if err != nil || n < 1 || n > 65535 {
		return fmt.Errorf("%s %q has port %q, which is not between 1 and 65535", flagName,
			redactURLCredentials(value), port)
	}
	return nil
}

// redactURLCredentials hides the password in a URL-shaped flag value before any error, banner
// or success line echoes it.
//
// --otlp-endpoint and healthcheck --addr accept userinfo, and net/http sends it as Basic
// authorization; the password is needed for the request and must not appear in logs that are
// often collected and read by more people than the operator. url.Redacted is the standard
// library's spelling of the masked form. A value url.Parse refuses is masked by hand because
// its raw text would otherwise echo the password unchanged; in the part after "://", userinfo
// ends at the first '/', '?' or '#', and only an '@' before that delimiter can be a password.
//
// Two shapes bypassed the url.Redacted branch and echoed a password verbatim: a value with no
// scheme such as "user:secret@host:8080", which url.Parse accepts as scheme "user" with an
// opaque remainder and no User field, and a comma- or space-separated list of URLs, for which
// url.Parse fails and only the first '@' was considered. Both are masked by scanning each
// authority-shaped token instead.
func redactURLCredentials(raw string) string {
	if u, err := url.Parse(raw); err == nil {
		if u.User != nil {
			return u.Redacted()
		}
		if u.Opaque == "" {
			return raw
		}
		return maskURLPasswords(raw)
	}
	return maskURLPasswords(raw)
}

// maskURLPasswords masks a password in each URL-shaped token, including a list of URLs.
//
// A comma or whitespace splits two entries only when what follows looks like another entry: a
// scheme or a userinfo colon before an '@'. A separator inside a password ("user:pass word@host"
// or "user:pa,ss@host") is therefore kept in the same token and masked with it. Separators that
// do split are copied through unchanged so the error still shows the value the operator typed.
func maskURLPasswords(raw string) string {
	var b strings.Builder
	start := 0
	for i := 0; i < len(raw); i++ {
		if !isURLListSeparator(raw[i]) {
			continue
		}
		j := i
		for j < len(raw) && isURLListSeparator(raw[j]) {
			j++
		}
		if !startsURLToken(raw, j) {
			i = j - 1
			continue
		}
		b.WriteString(maskURLPassword(raw[start:i]))
		b.WriteString(raw[i:j])
		start = j
		i = j - 1
	}
	b.WriteString(maskURLPassword(raw[start:]))
	return b.String()
}

func isURLListSeparator(c byte) bool {
	return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r'
}

// startsURLToken reports whether the token at start looks like a new list entry rather than a
// continuation of a password that contains a separator.
func startsURLToken(raw string, start int) bool {
	if start >= len(raw) {
		return false
	}
	end := len(raw)
	if i := strings.IndexAny(raw[start:], ", \t\n\r "); i >= 0 {
		end = start + i
	}
	token := raw[start:end]
	if strings.Contains(token, "://") {
		return true
	}
	at := strings.IndexByte(token, '@')
	if at < 0 {
		return false
	}
	return strings.IndexByte(token[:at], ':') >= 0
}

// maskURLPassword masks one token's userinfo password, if it has one.
func maskURLPassword(token string) string {
	authorityStart := 0
	if i := strings.Index(token, "://"); i >= 0 {
		authorityStart = i + 3
	}
	end := len(token)
	if i := strings.IndexAny(token[authorityStart:], "/?#"); i >= 0 {
		end = authorityStart + i
	}
	authority := token[authorityStart:end]
	if at := strings.LastIndexByte(authority, '@'); at >= 0 {
		colon := strings.IndexByte(authority[:at], ':')
		if colon < 0 {
			return token
		}
		return token[:authorityStart] + authority[:colon+1] + "xxxxx" + authority[at:] + token[end:]
	}
	// No '@' before the first authority delimiter. A password containing '/', '?' or '#'
	// makes url.Parse refuse the whole value, so the '@' lands after the delimiter and the
	// branch above never sees it. The text before that delimiter then holds a colon: a
	// non-numeric one is a password ("user:p#ss@host"), while a numeric one is a host:port
	// ("collector:4318/path@x") whose '@' belongs to the path or query.
	if end == len(token) {
		return token
	}
	rest := token[authorityStart:]
	at := strings.LastIndexByte(rest, '@')
	if at < 0 {
		return token
	}
	colon := strings.IndexByte(rest[:at], ':')
	if colon < 0 || colon >= end-authorityStart {
		return token
	}
	portPart := rest[colon+1:]
	if i := strings.IndexAny(portPart, "/?#@"); i >= 0 {
		portPart = portPart[:i]
	}
	if portPart != "" && strings.Trim(portPart, "0123456789") == "" {
		return token
	}
	return token[:authorityStart] + rest[:colon+1] + "xxxxx" + rest[at:]
}

// maxTokensFlag registers --max-tokens with the one wording every command shares.
//
// The commands do not all accept the same values, and the wording says which is which rather
// than leaving them to be discovered to disagree: run accepts 0, which prefills and generates
// nothing; bench refuses it, because a measurement of zero generated tokens is not a
// measurement; serve and chat refuse it too, and for a different reason in each -- serve's is a
// default for requests that omit the field, and server.Config reads anything below 1 as 256, so
// 0 there would configure 256 under a flag that says 0; a REPL turn that generates nothing is an
// empty reply. The wording names the two that accept a value the others refuse; the refusals
// carry their own explanations in the error, which is where a reader can act on them.
//
// Neither of the refusals is about what a request can carry. A request body's own
// `max_tokens: 0` is a pointer on the wire and is served as a zero-token reply, which is a
// separate rule from this flag.
func maxTokensFlag(fs *flag.FlagSet, def int) *int {
	return fs.Int("max-tokens", def,
		"cap on generated tokens, not counting the prompt; run accepts 0 (prefill only) and "+
			"bench, serve and chat need 1 or more")
}

// cacheFlags are the paged-cache settings several commands share.
type cacheFlags struct {
	blockSize *int
	blocks    *int
	workers   *int
}

// workersFlag registers --workers with the one wording every command shares.
//
// It is separate from registerCacheFlags because `run` wants it without the cache flags: a
// one-shot generation has no paged cache to size, but the worker count decides its speed.
//
// The flag buys little on the fixture, and the reason is worth keeping because it is what the
// help text now says: parts() returns min(workers, work/16384), and the fixture's vocabulary
// projection is 363 x 256 = 92928 multiply-adds, so the split stops at five whatever the flag
// says. Measured on an idle 128-core host with `orbix run --model .cache/stress.gguf --workers N
// --max-tokens 64 --stats`, three runs each: one worker 701.2, 698.1, 699.6; eight 904.4, 930.3,
// 910.2; thirty-two 929.3, 925.9, 963.6; a hundred and twenty-eight 901.7, 902.8, 934.3. The last
// three land within noise of each other, which is that bound.
//
// It must not name another flag: this text is shared by run and chat, and run has no --max-active
// at all, so a wording like "queued behind --max-active" describes a flag that command does not
// accept. "Waiting for a slot" is true of every command that registers this.

func workersFlag(fs *flag.FlagSet) *int {
	return fs.Int("workers", 0,
		"kernel goroutines per batched pass; 0 means one per CPU. Past a point the flag stops "+
			"helping: a pass can only be split as far as its smallest dimension allows, so a "+
			"small model does not use a large number, and a request that is waiting for a slot "+
			"does not run faster for it either")
}

// gpuDeviceFlag registers --gpu-device and returns the flag's -1 sentinel.
//
// The sentinel is the CLI's, not the API's: llama.Options takes a *int because 0 is a valid
// device index and the Go zero value has to mean "CPU". gpuDeviceOption performs the mapping in
// one place so a command cannot miss the -1 case and open device 0 by accident.
func gpuDeviceFlag(fs *flag.FlagSet) *int {
	return fs.Int("gpu-device", -1,
		"CUDA device for single-row Q4_0/Q8_0 projections; -1 keeps the CPU path. Implies "+
			"--quantized-weights, because the device path consumes encoded matrices. Load fails "+
			"if the driver, device or PTX is unusable; there is no silent CPU fallback. "+
			"linux/amd64 only; on its own only single-stream decode uses it. Measured on "+
			"Qwen2.5-0.5B Q4_0: about 15% faster when the output projection alone qualifies")
}

// matrixCount names a matrix count for a banner line, where "1 matrices" reads as a defect.
func matrixCount(n int) string {
	if n == 1 {
		return "1 matrix"
	}
	return fmt.Sprintf("%d matrices", n)
}

// gpuFastFlag registers --gpu-fast, the non-bit-exact cuBLAS path. It is separate from
// --gpu-device because the exact row-dot path and the fast path answer different questions:
// one is bit-identical and one is faster but tolerance-compared. The command validators require
// --gpu-device or --gpu-devices with a parallel mode when the flag is set.
func gpuFastFlag(fs *flag.FlagSet) *bool {
	return fs.Bool("gpu-fast", false,
		"run projections through cuBLAS on FP32 device weights; requires --gpu-device (or "+
			"--gpu-devices with --parallel). Not bit-exact: compared with a tolerance, unlike the "+
			"exact row-dot path. Without --gpu-full or a parallel mode, attention, prefill and "+
			"batches stay on the CPU; measure the checkpoint before choosing it")
}

// gpuDevicesFlag registers the parallel device list. The empty default is the single-device
// path; a comma-separated list requires --parallel and the mode's fast/full prerequisites.
func gpuDevicesFlag(fs *flag.FlagSet) *string {
	return fs.String("gpu-devices", "",
		"comma-separated CUDA devices for a parallel strategy, e.g. 4,5,6,7; requires "+
			"--parallel and the strategy's prerequisite flags, and is exclusive with --gpu-device")
}

// parallelFlag registers the multi-device strategy name. PP, TP, EP and DCP are wired into the
// engine; the retired PCP prototype is not accepted by the CLI.
func parallelFlag(fs *flag.FlagSet) *string {
	return fs.String("parallel", "",
		"multi-device strategy: pp (pipeline), tp (q-head/FFN shards), ep (expert shards) "+
			"or dcp (decode context parallel KV heads); empty means the single-device "+
			"--gpu-device and --gpu-full path")
}

// parseGPUDevices turns "4,5,6,7" into a slice, refusing negatives, duplicates and empty
// fields before any model is loaded.
func parseGPUDevices(spec string) ([]int, error) {
	if spec == "" {
		return nil, nil
	}
	fields := strings.Split(spec, ",")
	out := make([]int, 0, len(fields))
	seen := make(map[int]bool, len(fields))
	for _, field := range fields {
		field = strings.TrimSpace(field)
		if field == "" {
			return nil, fmt.Errorf("--gpu-devices %q has an empty entry", spec)
		}
		n, err := strconv.Atoi(field)
		if err != nil || n < 0 {
			return nil, fmt.Errorf("--gpu-devices %q: %q is not a non-negative device index", spec, field)
		}
		if seen[n] {
			return nil, fmt.Errorf("--gpu-devices %q repeats device %d", spec, n)
		}
		seen[n] = true
		out = append(out, n)
	}
	if len(out) < 2 {
		return nil, fmt.Errorf("--gpu-devices %q needs at least two stages", spec)
	}
	return out, nil
}

// gpuFullFlag registers --gpu-full, the whole-layer device path used by single-device, PP, TP,
// DCP and EP. It is a separate opt-in from --gpu-fast because it is not bit-exact and because a
// dense mixture-of-experts model is refused outside EP. The command validators require both
// --gpu-fast and a device source; EP keeps its attention/KV on rank 0 and its expert FFN on the
// owner ranks.
func gpuFullFlag(fs *flag.FlagSet) *bool {
	return fs.Bool("gpu-full", false,
		"keep device KV/attention on the GPU for up to eight live sequences: the dense "+
			"whole-layer path also runs RMSNorm/residual, qkv/o, FFN and final norm/lm_head "+
			"on the device, while EP runs attention/KV on rank 0 and its expert FFN on the "+
			"owner ranks; requires --gpu-fast and --gpu-device (or --gpu-devices with "+
			"--parallel). Non-bit-exact; refuses dense mixture-of-experts outside EP; "+
			"sampling on the host")
}

// gpuDeviceOption maps --gpu-device's -1 sentinel onto the options pointer: nil is the CPU.
func gpuDeviceOption(device int) *int {
	if device < 0 {
		return nil
	}
	return &device
}

// samplingFlags holds the three knobs that decide how a token is drawn.
type samplingFlags struct {
	temp float64
	topK int
	topP float64
}

// registerSamplingFlags registers --temp, --top-k and --top-p.
//
// run and chat each registered these three by hand, with wording that had to stay identical and a
// validation block that had to stay equivalent. They were identical when this was written, which
// is the state that makes the duplication invisible: nothing fails until one of them is edited.
// The validation was the part worth sharing, because it is not a range check -- NaN and Inf pass
// every comparison, and a NaN temperature reached the sampler, made the sum NaN, failed every
// "r < acc" and returned the last candidate, the least likely token in the set.
func registerSamplingFlags(fs *flag.FlagSet, s *samplingFlags) {
	// *Var rather than the returning form, so the fields stay plain values: validate's tests build
	// a struct literal, and a caller reading the result after Parse needs no dereference.
	fs.Float64Var(&s.temp, "temp", 0, "sampling temperature; 0 means greedy")
	fs.IntVar(&s.topK, "top-k", 40, "top-k sampling cutoff, 0 disables it. Only applies with --temp > 0")
	fs.Float64Var(&s.topP, "top-p", 0, "nucleus sampling cutoff in (0,1], 0 disables it. Only applies with --temp > 0")
}

// validate refuses sampling values with no reading, naming the command that received them.
//
// The command name is the only thing that differs between callers, so it is a parameter rather
// than a reason to restate the four checks.
func (s samplingFlags) validate(cmd string) error {
	// Sampling is switched on by "temp > 0" and top-k applies at "topK > 0", so a negative value
	// is the same as zero: the run goes greedy without saying so.
	if math.IsNaN(s.temp) || math.IsInf(s.temp, 0) || s.temp < 0 {
		return fmt.Errorf("%s: --temp must be a finite, non-negative number (0 means greedy)", cmd)
	}
	// The sampler holds a float32, and a finite value above that type's range narrows to
	// +Inf, which the sampler treats as "no usable temperature" and decodes greedily. The
	// request path refuses the same value; a flag that reads as accepted-but-sampled would be
	// the silent replacement this validation exists to prevent.
	if math.IsInf(float64(float32(s.temp)), 0) {
		return fmt.Errorf("%s: --temp must fit in float32 (at most %v), got %v (0 means greedy)",
			cmd, float32(math.MaxFloat32), s.temp)
	}
	if s.topK < 0 {
		return fmt.Errorf("%s: --top-k must not be negative (0 disables it)", cmd)
	}
	// A probability outside [0, 1] is refused rather than clamped. Zero and one both mean "no
	// limit" to the sampler and the flag documents 0 as the value that disables the cutoff, so
	// what is refused is a value with no reading at all: clamping -0.1 up to 0 would silently
	// turn a typo into "off", and lowering 1.5 would apply a cutoff nobody asked for.
	if math.IsNaN(s.topP) || s.topP < 0 || s.topP > 1 {
		return fmt.Errorf("%s: --top-p must be between 0 and 1 (0 disables it)", cmd)
	}
	return nil
}

// registerCacheFlags registers the paged-cache flags, and the worker flag when asked.
func registerCacheFlags(fs *flag.FlagSet, workers bool) cacheFlags {
	var c cacheFlags
	c.blockSize = fs.Int("block-size", 0, "KV cache block size in positions; 0 keeps the contiguous cache")
	c.blocks = fs.Int("blocks", 0, "KV cache blocks shared by all requests; implies a paged cache")
	if workers {
		c.workers = workersFlag(fs)
	}
	return c
}

// validate rejects negative cache settings, which would otherwise reach the pool
// constructor as a confusing error far from the flag that caused it.
//
// autoBlocks says the caller sizes a pool itself when --blocks is unset, which chat does from
// the model's own context because a REPL wants paging plus prefix reuse by default. For it a
// block size alone is meaningful; for serve and bench it is not, because the engine keeps its
// contiguous cache and the number never reaches anything.
func (c cacheFlags) validate(prefix string, autoBlocks bool) error {
	// Named separately rather than as one "the cache flags" sentence: a caller who typed
	// `--blocks -1` and is told that "--blocks and --block-size must not be negative" has to
	// re-read their own command line to work out which of the two they got wrong.
	if *c.blocks < 0 {
		return fmt.Errorf("%s: --blocks must not be negative", prefix)
	}
	if *c.blockSize < 0 {
		return fmt.Errorf("%s: --block-size must not be negative", prefix)
	}
	// --block-size only sets how the pool's blocks are divided; without --blocks there is no
	// pool to divide. Accepting it alone leaves the contiguous cache in place, which on a
	// 128k-context model reserves 8 GB per accepted request -- and the operator who passed a
	// block size reads the resulting "kv cache: contiguous" line as the size they asked for.
	//
	// Checked here rather than in each command so a command that registers these flags cannot
	// forget it: chat did, and silently ignored a block size nobody could see was unused.
	if !autoBlocks && *c.blockSize > 0 && *c.blocks == 0 {
		return fmt.Errorf("%s: --block-size needs --blocks; without a pool there are no "+
			"blocks to size, and each request still reserves a whole context", prefix)
	}
	if c.workers != nil && *c.workers < 0 {
		return fmt.Errorf("%s: --workers must not be negative", prefix)
	}
	return nil
}

// gpuDeviceList parses the already-validated --gpu-devices string. Commands validate it first so
// this helper can stay total.
func gpuDeviceList(spec string) []int {
	devices, _ := parseGPUDevices(spec)
	return devices
}
