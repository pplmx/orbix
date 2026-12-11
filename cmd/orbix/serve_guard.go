package main

import (
	"crypto/tls"
	"flag"
	"fmt"
	"math"
	"net"
	"strings"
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
			"comma-separated. ORBIX_API_KEY is read when no --api-key is given. Default: no "+
			"keys, which disables authentication; /healthz and /readyz stay exempt, /metrics "+
			"requires the key")
	g.tlsCert = fs.String("tls-cert", "",
		"PEM certificate chain for serving HTTPS (TLS 1.2 or later); must be given together "+
			"with --tls-key. Default: empty, which serves plain HTTP. The pair is loaded once at "+
			"startup, so rotating a certificate needs a restart")
	g.tlsKey = fs.String("tls-key", "",
		"PEM private key matching --tls-cert; both flags or neither")
	g.rateLimit = fs.Float64("rate-limit", 0,
		"per-caller request rate in requests per second, enforced by a token bucket. 0 "+
			"(the default) disables limiting. The caller is the accepted API key when --api-key "+
			"is set, and the client IP otherwise")
	g.rateBurst = fs.Int("rate-burst", 0,
		"token-bucket burst size in requests. 0 (the default) means one second of --rate-limit, "+
			"at least 1. Needs --rate-limit")
	g.requestTimeout = fs.Duration("request-timeout", 0,
		"deadline for one request, e.g. 30s or 500ms. Exceeding it answers 504 and cancels the "+
			"engine work; a stream that already started ends in band without [DONE]. 0 (the "+
			"default) disables the deadline")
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

// resolveAPIKeys chooses between the flag values and ORBIX_API_KEY.
//
// The flags win outright rather than being merged: a command line is the more specific source,
// and merging would make it impossible to remove a key the environment still carries. The
// environment is read here rather than through a configuration library because it is one
// variable; see AGENTS.md's dependency table for why there is no library.
func resolveAPIKeys(flagged []string, getenv func(string) string) ([]string, error) {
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

// loadServeTLS reads and validates the certificate pair.
//
// LoadX509KeyPair is called before the model is opened so a bad path, a mismatched pair or a
// PEM file of the wrong kind is reported in milliseconds rather than after a multi-gigabyte
// load. The returned config holds the loaded certificate; nothing re-reads the files, so a
// rotation is a restart. NextProtos is left unset on purpose: TLS is the requirement here, and
// announcing HTTP/2 without configuring it would only change which protocol a client tries.
func loadServeTLS(certFile, keyFile string) (*tls.Config, error) {
	cert, err := tls.LoadX509KeyPair(certFile, keyFile)
	if err != nil {
		return nil, fmt.Errorf("serve: --tls-cert %q and --tls-key %q are not a usable keypair: %w",
			certFile, keyFile, err)
	}
	return &tls.Config{
		Certificates: []tls.Certificate{cert},
		MinVersion:   tls.VersionTLS12,
	}, nil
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
func serveHardeningBanner(apiKeys int, tlsCert string, rateLimit float64, rateBurst int, timeout time.Duration) []string {
	var lines []string
	if tlsCert != "" {
		lines = append(lines, fmt.Sprintf(
			"tls:        on (%s), TLS 1.2 or later; a certificate rotation needs a restart", tlsCert))
	}
	if apiKeys > 0 {
		lines = append(lines, fmt.Sprintf(
			"auth:       %d API key(s) required in Authorization: Bearer; /healthz and /readyz "+
				"exempt, /metrics is not", apiKeys))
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
			"timeout:    %s per request, then 504 (a stream that started ends without [DONE])",
			timeout))
	}
	return lines
}
