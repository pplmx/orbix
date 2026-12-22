package main

import (
	"crypto/tls"
	"flag"
	"fmt"
	"math"
	"net"
	"os"
	"strings"
	"sync/atomic"
	"time"
)

// The hardening flags and the TLS listener live here rather than in serve.go because they are
// the one part of serve that can be exercised without a model: a test builds the flag set, parses
// arguments, and checks the rules, where cmdServe's body would have loaded a checkpoint first.
// The flags are registered from a single function so the help text, the defaults and the fields
// cmdServe reads cannot drift apart.

// serveGuardFlags are the hardening settings after parsing but before validation.
type serveGuardFlags struct {
	// apiKeys is a pointer because flag.Value mutates the value it was registered with, and the
	// Set calls happen after this struct is returned: a value field would be copied while still
	// empty, so --api-key would parse and then silently do nothing. The other fields are
	// pointers for the same kind of reason -- they point at the flag package's storage rather
	// than at this struct.
	apiKeys        *apiKeyFlag
	apiKeyFile     *string
	tlsCert        *string
	tlsKey         *string
	rateLimit      *float64
	rateBurst      *int
	requestTimeout *time.Duration
}

// registerGuardFlags registers every opt-in hardening flag.
//
// The help text states the unit and what zero means for each flag, because the flag package
// omits a default for a zero value: a reader who sees "--rate-limit float" and no "(default 0)"
// has to be told in the text that 0 is "off" rather than "no requests allowed".
func registerGuardFlags(fs *flag.FlagSet) serveGuardFlags {
	g := serveGuardFlags{apiKeys: new(apiKeyFlag)}
	fs.Var(g.apiKeys, "api-key",
		"API key required in the Authorization header as \"Bearer <key>\"; repeatable or "+
			"comma-separated. ORBIX_API_KEY is read when neither --api-key nor --api-key-file "+
			"is given. Default: no keys, which disables authentication; /healthz and /readyz "+
			"stay exempt, /metrics requires the key. Mutually exclusive with --api-key-file")
	g.apiKeyFile = fs.String("api-key-file", "",
		"file containing API keys, one per line or comma-separated; reloaded on SIGHUP and "+
			"every 30s. A failed reload keeps the previous keys. Mutually exclusive with --api-key")
	g.tlsCert = fs.String("tls-cert", "",
		"PEM certificate chain for serving HTTPS (TLS 1.2 or later); must be given together "+
			"with --tls-key. Default: empty, which serves plain HTTP. The pair is reloaded on "+
			"SIGHUP and every 30s; a failed reload keeps the previous certificate")
	g.tlsKey = fs.String("tls-key", "",
		"PEM private key matching --tls-cert; both flags or neither")
	g.rateLimit = fs.Float64("rate-limit", 0,
		"per-caller request rate in requests per second, enforced by a token bucket. 0 "+
			"(the default) disables limiting. The caller is the accepted API key when authentication "+
			"is on, and the client IP otherwise")
	g.rateBurst = fs.Int("rate-burst", 0,
		"token-bucket burst size in requests. 0 (the default) means one second of --rate-limit, "+
			"at least 1. Needs --rate-limit")
	g.requestTimeout = fs.Duration("request-timeout", 0,
		"deadline for one request, e.g. 30s or 500ms. Exceeding it answers 504 and cancels the "+
			"engine work; a stream that already started ends in band with finish_reason error and "+
			"without [DONE]. 0 (the default) disables the deadline")
	return g
}

// apiKeyFlag collects --api-key values, repeated or comma-separated.
type apiKeyFlag struct {
	keys []string
}

// String is what the flag package prints as the flag's default and what its error text names.
// It joins with commas so `-h` shows the same spelling the flag accepts.
func (f *apiKeyFlag) String() string { return strings.Join(f.keys, ",") }

// Set appends the keys in one flag occurrence.
//
// Splitting here rather than after parsing means `--api-key a,b` and `--api-key a --api-key b`
// are the same configuration, and a value with an empty member is refused at the point that
// names the flag rather than later as a server nobody can authenticate to.
func (f *apiKeyFlag) Set(value string) error {
	keys, err := splitAPIKeys(value)
	if err != nil {
		return fmt.Errorf("--api-key: %w", err)
	}
	f.keys = append(f.keys, keys...)
	return nil
}

// splitAPIKeys parses one comma-separated list of keys.
func splitAPIKeys(raw string) ([]string, error) {
	var keys []string
	for part := range strings.SplitSeq(raw, ",") {
		key := strings.TrimSpace(part)
		if key == "" {
			return nil, fmt.Errorf("an API key must not be empty")
		}
		keys = append(keys, key)
	}
	return keys, nil
}

// resolveAPIKeys chooses one of the three documented key sources.
//
// --api-key and --api-key-file are mutually exclusive: one is a command-line value and the
// other is a file a reloader owns, and merging them would make "remove the old key" ambiguous
// until both sources were edited. A flag value is the argument; the file is the reloadable
// source; ORBIX_API_KEY is read only when neither is set. The environment is read here rather
// than through a configuration library because it is one variable; see AGENTS.md's dependency
// table for why there is no library.
func resolveAPIKeys(flagged []string, keyFile string, getenv func(string) string) ([]string, error) {
	if keyFile != "" && len(flagged) > 0 {
		return nil, fmt.Errorf("serve: --api-key and --api-key-file are mutually exclusive; " +
			"use one source for the key set")
	}
	if keyFile != "" {
		return readAPIKeyFile(keyFile)
	}
	if len(flagged) > 0 {
		return flagged, nil
	}
	raw := strings.TrimSpace(getenv("ORBIX_API_KEY"))
	if raw == "" {
		return nil, nil
	}
	keys, err := splitAPIKeys(raw)
	if err != nil {
		return nil, fmt.Errorf("ORBIX_API_KEY: %w", err)
	}
	return keys, nil
}

// readAPIKeyFile reads and parses one key file. The whole file is replaced on rotation, so the
// parser never merges two versions: newline and comma are both separators, blank fields are
// skipped, and an empty result is an error rather than a server with authentication silently
// disabled.
func readAPIKeyFile(path string) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("serve: --api-key-file %q: %w", path, err)
	}
	keys, err := splitAPIKeyFile(data)
	if err != nil {
		return nil, fmt.Errorf("serve: --api-key-file %q: %w", path, err)
	}
	return keys, nil
}

// splitAPIKeyFile parses the file form of the key list.
//
// Blank lines and a trailing separator are ordinary in a file an operator edits by hand, so
// they are skipped. A zero-length file or one containing only separators is still refused: it
// would otherwise turn authentication off while the command line still named a key file.
func splitAPIKeyFile(data []byte) ([]string, error) {
	var keys []string
	for _, field := range strings.FieldsFunc(string(data), func(r rune) bool {
		return r == ',' || r == '\n' || r == '\r'
	}) {
		key := strings.TrimSpace(field)
		if key != "" {
			keys = append(keys, key)
		}
	}
	if len(keys) == 0 {
		return nil, fmt.Errorf("contains no API key")
	}
	return keys, nil
}

// validateGuardFlags refuses every hardening flag that cannot mean what it says.
//
// It is a free function rather than part of validateServeFlags so the TLS pair rule, the rate
// arithmetic and the deadline range have one testable home. All of it runs before the model is
// opened, for the same reason the other flag checks do: a typo should not cost a checkpoint load
// first.
func validateGuardFlags(cert, key string, rateLimit float64, rateBurst int, timeout time.Duration) error {
	// One flag alone cannot serve TLS, and treating it as "half configured" would silently
	// leave the port plaintext while the operator believed an encrypted listener had started --
	// the one failure a certificate flag must never have.
	if (cert == "") != (key == "") {
		return fmt.Errorf("serve: --tls-cert and --tls-key must be given together (cert %q, key "+
			"%q); leave both empty to serve plain HTTP", cert, key)
	}
	// NaN and Inf pass every range comparison, and a NaN rate would make every refill NaN and
	// every request refuse while looking like an ordinary bucket.
	if math.IsNaN(rateLimit) || math.IsInf(rateLimit, 0) || rateLimit < 0 {
		return fmt.Errorf("serve: --rate-limit must be a finite, non-negative number of requests " +
			"per second (0 disables limiting)")
	}
	if rateBurst < 0 {
		return fmt.Errorf("serve: --rate-burst must not be negative (0 means one second of " +
			"--rate-limit, at least 1)")
	}
	// A burst with no rate is not a smaller limiter: the field reaches a bucket whose rate is
	// zero, so the arithmetic of "how long until a token" divides by zero, and the flag has no
	// reading. Refused for the same reason --prefix-cache without --blocks is.
	if rateBurst > 0 && rateLimit == 0 {
		return fmt.Errorf("serve: --rate-burst needs --rate-limit; a burst without a rate bounds " +
			"nothing")
	}
	if timeout < 0 {
		return fmt.Errorf("serve: --request-timeout must not be negative (0 disables the deadline)")
	}
	return nil
}

// tlsKeypair is the current certificate pair behind one atomic pointer.
//
// The listener's tls.Config asks it for a certificate on every new handshake. A reload parses
// the new pair before storing it, so a bad PEM leaves the old certificate in place and only
// connections that start after a successful store see the new one; an established connection
// keeps the certificate it negotiated.
type tlsKeypair struct {
	certFile string
	keyFile  string
	cert     atomic.Pointer[tls.Certificate]
}

// loadServeTLS reads and validates the certificate pair.
//
// LoadX509KeyPair is called before the model is opened so a bad path, a mismatched pair or a
// PEM file of the wrong kind is reported in milliseconds rather than after a multi-gigabyte
// load. The pair is also the initial value the reloader replaces. NextProtos is left unset on
// purpose: TLS is the requirement here, and announcing HTTP/2 without configuring it would
// only change which protocol a client tries.
func loadServeTLS(certFile, keyFile string) (*tlsKeypair, error) {
	cert, err := tls.LoadX509KeyPair(certFile, keyFile)
	if err != nil {
		return nil, fmt.Errorf("serve: --tls-cert %q and --tls-key %q are not a usable keypair: %w",
			certFile, keyFile, err)
	}
	holder := &tlsKeypair{certFile: certFile, keyFile: keyFile}
	holder.cert.Store(&cert)
	return holder, nil
}

// Config returns the listener's configuration. Certificates is deliberately left empty:
// crypto/tls calls GetCertificate only when it is empty or the ClientHello carries SNI, and a
// client connecting to an IP address sends no SNI. Putting the initial pair in Certificates
// would therefore pin that pair for such clients and make a reload invisible to them.
func (p *tlsKeypair) Config() *tls.Config {
	return &tls.Config{
		GetCertificate: p.GetCertificate,
		MinVersion:     tls.VersionTLS12,
	}
}

// GetCertificate is the tls.Config callback; every new handshake reads the current pointer.
func (p *tlsKeypair) GetCertificate(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	cert := p.cert.Load()
	if cert == nil {
		return nil, fmt.Errorf("serve: no TLS certificate is loaded")
	}
	return cert, nil
}

// Reload parses the pair again and publishes it atomically. A failure leaves the previous
// certificate serving.
func (p *tlsKeypair) Reload() error {
	cert, err := tls.LoadX509KeyPair(p.certFile, p.keyFile)
	if err != nil {
		return fmt.Errorf("serve: --tls-cert %q and --tls-key %q are not a usable keypair: %w",
			p.certFile, p.keyFile, err)
	}
	p.cert.Store(&cert)
	return nil
}

// listenForServe opens the listening socket and wraps it in TLS when configured.
//
// tls.NewListener rather than http.Server.ServeTLS because the listener is already needed here
// for its address before the server starts: the banner prints the port the kernel chose, and a
// :0 address is only known after the bind. A nil config returns the plain listener, so the
// default path is the code path that existed before TLS did.
func listenForServe(addr string, tlsConfig *tls.Config) (net.Listener, error) {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	if tlsConfig == nil {
		return ln, nil
	}
	return tls.NewListener(ln, tlsConfig), nil
}

// serveScheme is the URL scheme the banner and the POST line use.
func serveScheme(tlsConfig *tls.Config) string {
	if tlsConfig != nil {
		return "https"
	}
	return "http"
}

// serveHardeningBanner reports the hardening that is on, one line each.
//
// The startup banner is the only place an operator sees what a running process actually
// configured: the flags are long, and a line here says whether auth is required and how many
// keys, whether TLS is on, the effective bucket (including the derived burst), and the deadline.
// Key values are never printed -- only their count -- and the line names the two probe paths
// that stay open, because that is what a deployment's probes rely on.
func serveHardeningBanner(apiKeys int, keyFile, tlsCert string, rateLimit float64, rateBurst int, timeout time.Duration) []string {
	var lines []string
	if tlsCert != "" {
		lines = append(lines, fmt.Sprintf(
			"tls:        on (%s), TLS 1.2 or later; the pair reloads on SIGHUP and every 30s",
			tlsCert))
	}
	if apiKeys > 0 {
		lines = append(lines, fmt.Sprintf(
			"auth:       %d API key(s) required in Authorization: Bearer; /healthz and /readyz "+
				"exempt, /metrics is not", apiKeys))
	}
	var reloadSources []string
	if keyFile != "" {
		reloadSources = append(reloadSources, "API keys")
	}
	if tlsCert != "" {
		reloadSources = append(reloadSources, "TLS certificate")
	}
	if len(reloadSources) > 0 {
		lines = append(lines, fmt.Sprintf("reload:     SIGHUP + every 30s for %s; a failed "+
			"reload keeps the previous value", strings.Join(reloadSources, " and ")))
	}
	if rateLimit > 0 {
		bucket := "per client IP"
		if apiKeys > 0 {
			bucket = "per API key"
		}
		lines = append(lines, fmt.Sprintf("rate limit: %g req/s, burst %d, %s",
			rateLimit, rateBurst, bucket))
	}
	if timeout > 0 {
		lines = append(lines, fmt.Sprintf(
			"timeout:    %s per request, then 504 (a stream that started ends with finish_reason error and no [DONE])",
			timeout))
	}
	return lines
}
