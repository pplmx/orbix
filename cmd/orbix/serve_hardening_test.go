package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"errors"
	"flag"
	"io"
	"math"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// parseGuardFlags registers the hardening flags on a fresh flag set and parses args, so the flag
// spellings and defaults are tested without going through cmdServe and loading a checkpoint.
func parseGuardFlags(t *testing.T, args ...string) serveGuardFlags {
	t.Helper()
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	g := registerGuardFlags(fs)
	if err := fs.Parse(args); err != nil {
		t.Fatalf("parse %v: %v", args, err)
	}
	return g
}

// TestGuardFlagParsing pins the three ways a key may be spelled and the defaults of the rest.
//
// The key flag is a custom flag.Value, and the failure this test exists for is silent: a value
// collector copied by value parses every --api-key and then hands cmdServe an empty list, so the
// flag appears accepted while authentication stays off. Asserting on the parsed field rather than
// on the error is the only way to see that.
func TestGuardFlagParsing(t *testing.T) {
	g := parseGuardFlags(t, "--api-key", "first",
		"--api-key", "second,third",
		"--tls-cert", "/tmp/cert.pem", "--tls-key", "/tmp/key.pem",
		"--rate-limit", "2.5", "--rate-burst", "7", "--request-timeout", "1500ms")
	keys, err := resolveAPIKeys(g.apiKeys.keys, *g.apiKeyFile, func(string) string { return "" })
	if err != nil {
		t.Fatalf("resolveAPIKeys: %v", err)
	}
	want := []string{"first", "second", "third"}
	if len(keys) != len(want) {
		t.Fatalf("--api-key parsed %v, want %v", keys, want)
	}
	for i := range want {
		if keys[i] != want[i] {
			t.Errorf("key %d = %q, want %q", i, keys[i], want[i])
		}
	}
	if *g.tlsCert != "/tmp/cert.pem" || *g.tlsKey != "/tmp/key.pem" {
		t.Errorf("TLS flags = %q/%q", *g.tlsCert, *g.tlsKey)
	}
	if *g.rateLimit != 2.5 {
		t.Errorf("--rate-limit = %v, want 2.5", *g.rateLimit)
	}
	if *g.rateBurst != 7 {
		t.Errorf("--rate-burst = %d, want 7", *g.rateBurst)
	}
	if *g.requestTimeout != 1500*time.Millisecond {
		t.Errorf("--request-timeout = %v, want 1.5s", *g.requestTimeout)
	}

	// Defaults: everything off. A server with no hardening flags must be the server that
	// existed before them, so every zero here is a contract rather than an unset field.
	d := parseGuardFlags(t)
	if len(d.apiKeys.keys) != 0 || *d.apiKeyFile != "" || *d.tlsCert != "" || *d.tlsKey != "" ||
		*d.rateLimit != 0 || *d.rateBurst != 0 || *d.requestTimeout != 0 {
		t.Errorf("defaults are %+v, want every hardening feature off", d)
	}
}

// TestResolveAPIKeys covers the flag-over-environment rule and the env spelling.
func TestResolveAPIKeys(t *testing.T) {
	env := func(v string) func(string) string {
		return func(name string) string {
			if name == "ORBIX_API_KEY" {
				return v
			}
			return ""
		}
	}
	cases := []struct {
		name    string
		flagged []string
		file    string
		env     string
		want    []string
		wantErr bool
	}{
		{"flags win over the environment", []string{"flag-key"}, "", "env-key", []string{"flag-key"}, false},
		{"environment when no flag was given", nil, "", "env-one,env-two", []string{"env-one", "env-two"}, false},
		{"spaces around environment keys", nil, "", " a , b ", []string{"a", "b"}, false},
		{"empty environment means no auth", nil, "", "  ", nil, false},
		{"an empty member is refused", nil, "", "a,,b", nil, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := resolveAPIKeys(c.flagged, c.file, env(c.env))
			if c.wantErr {
				if err == nil {
					t.Fatalf("resolveAPIKeys(%v, %q) = %v, want an error", c.flagged, c.env, got)
				}
				if !strings.Contains(err.Error(), "ORBIX_API_KEY") {
					t.Errorf("error %q does not name the source", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("resolveAPIKeys: %v", err)
			}
			if len(got) != len(c.want) {
				t.Fatalf("resolveAPIKeys(%v, %q) = %v, want %v", c.flagged, c.env, got, c.want)
			}
			for i := range c.want {
				if got[i] != c.want[i] {
					t.Errorf("key %d = %q, want %q", i, got[i], c.want[i])
				}
			}
		})
	}
}

// TestAPIKeyFlagRejectsAnEmptyKey covers the message and the flag name, because an empty bearer
// token would otherwise enable authentication and then reject every request.
func TestAPIKeyFlagRejectsAnEmptyKey(t *testing.T) {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	registerGuardFlags(fs)
	err := fs.Parse([]string{"--api-key", "good,,bad"})
	if err == nil {
		t.Fatal("--api-key accepted an empty key")
	}
	for _, want := range []string{"--api-key", "must not be empty"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// TestValidateGuardFlags covers every hardening flag that cannot mean what it says.
func TestValidateGuardFlags(t *testing.T) {
	cases := []struct {
		name    string
		cert    string
		key     string
		rate    float64
		burst   int
		timeout time.Duration
		want    string
	}{
		{name: "cert without key", cert: "cert.pem", want: "--tls-key"},
		{name: "key without cert", key: "key.pem", want: "--tls-cert"},
		{name: "negative rate", rate: -1, want: "--rate-limit"},
		{name: "NaN rate", rate: math.NaN(), want: "--rate-limit"},
		{name: "infinite rate", rate: math.Inf(1), want: "--rate-limit"},
		{name: "negative burst", rate: 1, burst: -1, want: "--rate-burst"},
		{name: "burst without rate", burst: 4, want: "--rate-limit"},
		{name: "negative timeout", timeout: -time.Second, want: "--request-timeout"},
		{name: "everything off", want: ""},
		{name: "TLS pair", cert: "cert.pem", key: "key.pem", want: ""},
		{name: "rate with derived burst", rate: 5, want: ""},
		{name: "rate with explicit burst", rate: 5, burst: 5, want: ""},
		{name: "deadline", timeout: 3 * time.Second, want: ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := validateGuardFlags(c.cert, c.key, c.rate, c.burst, c.timeout)
			if c.want == "" {
				if err != nil {
					t.Fatalf("validateGuardFlags rejected a valid combination: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("validateGuardFlags accepted %+v", c)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q does not mention %s", err, c.want)
			}
		})
	}
}

// writeSelfSignedCert writes a certificate and key for 127.0.0.1 to a temp dir and returns their
// paths plus a pool that trusts the certificate. The key is ECDSA so the test spends milliseconds
// on key generation rather than seconds.
func writeSelfSignedCert(t *testing.T) (certFile, keyFile string, pool *x509.CertPool) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	template := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "orbix-test"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("create certificate: %v", err)
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatalf("marshal key: %v", err)
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
	dir := t.TempDir()
	certFile = filepath.Join(dir, "cert.pem")
	keyFile = filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatalf("write certificate: %v", err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatalf("write key: %v", err)
	}
	pool = x509.NewCertPool()
	if !pool.AppendCertsFromPEM(certPEM) {
		t.Fatal("the certificate pool rejected the PEM this test just wrote")
	}
	return certFile, keyFile, pool
}

// TestLoadServeTLS covers the pair loader's rejection and its loaded settings.
func TestLoadServeTLS(t *testing.T) {
	certFile, keyFile, _ := writeSelfSignedCert(t)
	holder, err := loadServeTLS(certFile, keyFile)
	if err != nil {
		t.Fatalf("loadServeTLS: %v", err)
	}
	cfg := holder.Config()
	if cfg.MinVersion != tls.VersionTLS12 {
		t.Errorf("MinVersion = %x, want TLS 1.2", cfg.MinVersion)
	}
	if cfg.GetCertificate == nil {
		t.Fatal("Config has no GetCertificate callback")
	}
	if _, err := holder.GetCertificate(nil); err != nil {
		t.Errorf("GetCertificate: %v", err)
	}

	// Both failure modes a path can produce: a missing file and a mismatched pair. The message
	// names both flags so an operator knows which pair to check.
	_, err = loadServeTLS(filepath.Join(t.TempDir(), "absent.pem"), keyFile)
	if err == nil {
		t.Fatal("loadServeTLS accepted a missing certificate")
	}
	for _, want := range []string{"--tls-cert", "--tls-key"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %s", err, want)
		}
	}
	otherCert, _, _ := writeSelfSignedCert(t)
	if _, err := loadServeTLS(otherCert, keyFile); err == nil {
		t.Fatal("loadServeTLS accepted a certificate and key from different pairs")
	}
}

// TestTLSListenerServesHTTPSAndRejectsPlaintext proves the listener, not just the config.
//
// This is cmdServe's listener setup without the model: the same loadServeTLS and listenForServe
// calls with a trivial handler. A TLS config that loads but is not attached to the socket would
// pass a config-only test and fail here, and the plaintext half is the assertion that the port
// did not silently stay unencrypted.
func TestTLSListenerServesHTTPSAndRejectsPlaintext(t *testing.T) {
	certFile, keyFile, pool := writeSelfSignedCert(t)
	holder, err := loadServeTLS(certFile, keyFile)
	if err != nil {
		t.Fatalf("loadServeTLS: %v", err)
	}
	tlsConfig := holder.Config()
	ln, err := listenForServe("127.0.0.1:0", tlsConfig)
	if err != nil {
		t.Fatalf("listenForServe: %v", err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })

	addr := ln.Addr().String()
	if scheme := serveScheme(tlsConfig); scheme != "https" {
		t.Errorf("serveScheme = %q, want https", scheme)
	}
	client := &http.Client{
		Timeout:   5 * time.Second,
		Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool}},
	}
	resp, err := client.Get("https://" + addr + "/healthz")
	if err != nil {
		t.Fatalf("HTTPS GET: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("HTTPS status = %d, want 200", resp.StatusCode)
	}

	// A plaintext request to the TLS port has to fail. The handshake is the only thing that can
	// refuse it. Go's HTTP server may answer the client with its own 400 after detecting the
	// plaintext request ("client sent an HTTP request to an HTTPS server") instead of leaving the
	// client with a bare connection error, so both shapes count as refused; what must not happen
	// is the handler being reached.
	plain := &http.Client{Timeout: 5 * time.Second}
	resp, err = plain.Get("http://" + addr + "/healthz")
	if err == nil {
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("a plaintext request to a TLS listener answered %d, want 400 or an error",
				resp.StatusCode)
		}
		body, _ := io.ReadAll(resp.Body)
		if string(body) == "ok" {
			t.Fatalf("the handler ran for a plaintext request: %q", body)
		}
	}
}

// TestServeTLSFlagsLoadBeforeTheModel pins the ordering: an unusable certificate pair is
// reported in flag-checking time, not after a checkpoint load. The model path is deliberately
// one that does not exist, so the assertion fails if the TLS check runs after openModel's error.
func TestServeTLSFlagsLoadBeforeTheModel(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want []string
	}{
		{
			name: "cert without key",
			args: []string{"--model", "no-such-model.gguf", "--tls-cert", "cert.pem"},
			want: []string{"--tls-key"},
		},
		{
			name: "key without cert",
			args: []string{"--model", "no-such-model.gguf", "--tls-key", "key.pem"},
			want: []string{"--tls-cert"},
		},
		{
			name: "neither file exists",
			args: []string{"--model", "no-such-model.gguf",
				"--tls-cert", "no-such-cert.pem", "--tls-key", "no-such-key.pem"},
			want: []string{"--tls-cert", "--tls-key"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := cmdServe(c.args)
			if err == nil {
				t.Fatalf("cmdServe accepted %v", c.args)
			}
			if strings.Contains(err.Error(), "no-such-model") {
				t.Fatalf("the model was opened before the TLS pair was checked: %v", err)
			}
			for _, want := range c.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not mention %s", err, want)
				}
			}
		})
	}
}

// TestServeHelpStatesHardeningDefaultsAndUnits pins the help text the flags are documented by.
//
// The flag package prints no "(default ...)" for a zero value, so "0 disables" cannot be left to
// the default rendering: a reader would otherwise see `-rate-limit float` and have to guess
// whether zero means "no requests" or "off". These fragments are asserted rather than whole
// lines because the help text is allowed to be reworded as long as it keeps saying what zero
// means and what unit a value is in.
func TestServeHelpStatesHardeningDefaultsAndUnits(t *testing.T) {
	out := captureStderr(t, func() {
		if err := cmdServe([]string{"-h"}); err != nil && !errors.Is(err, flag.ErrHelp) {
			t.Errorf("serve -h returned %v", err)
		}
	})
	for _, want := range []string{
		"-api-key",
		"ORBIX_API_KEY",
		"Bearer",
		"-tls-cert",
		"-tls-key",
		"TLS 1.2 or later",
		"-rate-limit",
		"requests per second",
		"0 (the default) disables limiting",
		"-rate-burst",
		"one second of --rate-limit",
		"-request-timeout",
		"0 (the default) disables the deadline",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("serve -h does not mention %q:\n%s", want, out)
		}
	}
}

// TestServeAPIKeyEndToEnd wires the flag through cmdServe and checks the surfaces a deployment
// probes. The in-process unit tests cover the middleware; this covers the flag, the server.Config
// field and the banner together, which is where the flag silently did nothing before.
func TestServeAPIKeyEndToEnd(t *testing.T) {
	outFile, _, url := startServeCapturingStreams(t, "--api-key", "e2e-key")

	// The banner reports that auth is on, and a count, never a key.
	banner, err := os.ReadFile(outFile.Name())
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}
	if !strings.Contains(string(banner), "auth:       1 API key(s)") {
		t.Errorf("the banner does not report the configured key:\n%s", banner)
	}
	if strings.Contains(string(banner), "e2e-key") {
		t.Errorf("the banner printed the key:\n%s", banner)
	}

	cases := []struct {
		name string
		path string
		auth string
		want int
	}{
		{"health without a key", "/healthz", "", http.StatusOK},
		{"readiness without a key", "/readyz", "", http.StatusOK},
		{"models without a key", "/v1/models", "", http.StatusUnauthorized},
		{"models with the key", "/v1/models", "Bearer e2e-key", http.StatusOK},
		{"metrics without a key", "/metrics", "", http.StatusUnauthorized},
		{"metrics with the key", "/metrics", "Bearer e2e-key", http.StatusOK},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			resp := getWithAuth(t, url, c.path, c.auth)
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != c.want {
				t.Fatalf("GET %s = %d, want %d", c.path, resp.StatusCode, c.want)
			}
			if c.want == http.StatusUnauthorized {
				body := decodeResponse[errorBody](t, resp)
				if body.Error.Code != "invalid_api_key" {
					t.Errorf("code = %q, want invalid_api_key", body.Error.Code)
				}
			}
		})
	}
}

// TestServeAPIKeyFromEnvironmentEndToEnd covers the documented second source. It is separate
// from the flag case because resolveAPIKeys' precedence rule is the only thing that decides
// which one a process reads, and an environment variable that silently did nothing would leave
// a deployment open with a green test suite.
func TestServeAPIKeyFromEnvironmentEndToEnd(t *testing.T) {
	t.Setenv("ORBIX_API_KEY", "env-key,env-key-two")
	outFile, _, url := startServeCapturingStreams(t, "--blocks", "8", "--block-size", "16")

	banner, err := os.ReadFile(outFile.Name())
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}
	if !strings.Contains(string(banner), "auth:       2 API key(s)") {
		t.Errorf("the banner does not count the environment keys:\n%s", banner)
	}

	unauthorized := getWithAuth(t, url, "/v1/models", "")
	_ = unauthorized.Body.Close()
	if unauthorized.StatusCode != http.StatusUnauthorized {
		t.Fatalf("no key = %d, want 401", unauthorized.StatusCode)
	}
	for _, key := range []string{"env-key", "env-key-two"} {
		resp := getWithAuth(t, url, "/v1/models", "Bearer "+key)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("key %q = %d, want 200", key, resp.StatusCode)
		}
	}
}

// TestServeRateLimitEndToEnd checks the flag wiring and the probe exemption together: a kubelet
// polling more often than the burst must not see 429, because a readiness 429 turns into
// NotReady and a liveness 429 turns into a restart.
func TestServeRateLimitEndToEnd(t *testing.T) {
	outFile, _, url := startServeCapturingStreams(t,
		"--rate-limit", "1", "--rate-burst", "1")

	banner, err := os.ReadFile(outFile.Name())
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}
	if !strings.Contains(string(banner), "rate limit: 1 req/s, burst 1, per client IP") {
		t.Errorf("the banner does not report the effective bucket:\n%s", banner)
	}
	for i := range 5 {
		for _, path := range []string{"/healthz", "/readyz"} {
			resp := getWithAuth(t, url, path, "")
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("%s probe %d = %d, want 200: probes are exempt from the limiter",
					path, i+1, resp.StatusCode)
			}
		}
	}
	// The bucket is untouched, so the first ordinary request still succeeds. This is what makes
	// the exemption not just a status-code patch: a probe cannot spend a client's token.
	resp := getWithAuth(t, url, "/v1/models", "")
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("/v1/models after the probes = %d, want 200", resp.StatusCode)
	}
}

// TestServeTLSAndReadyzEndToEnd starts the command with a real certificate and checks the URL it
// advertises, HTTPS on it, and that the port refuses plaintext. /readyz is checked here too
// because readiness is marked after the pump starts, which is a different code path from the
// unit test's MarkReady call.
func TestServeTLSAndReadyzEndToEnd(t *testing.T) {
	certFile, keyFile, pool := writeSelfSignedCert(t)
	outFile, _, url := startServeCapturingStreams(t, "--tls-cert", certFile, "--tls-key", keyFile)
	if !strings.HasPrefix(url, "https://") {
		t.Fatalf("the banner advertises %q, want https", url)
	}
	// The address line is printed before the hardening lines, so the start helper can return
	// with the banner still incomplete. Wait for the line this test inspects rather than
	// reading once and racing the command's writes.
	var (
		banner []byte
		err    error
	)
	deadline := time.Now().Add(5 * time.Second)
	for {
		banner, err = os.ReadFile(outFile.Name())
		if err != nil {
			t.Fatalf("read banner: %v", err)
		}
		if strings.Contains(string(banner), "tls:        on") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the banner has no TLS line after 5s:\n%s", banner)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !strings.Contains(string(banner), "reload:") {
		t.Errorf("the banner does not report the reload path:\n%s", banner)
	}
	if strings.Contains(string(banner), "rotation needs a restart") {
		t.Errorf("the banner still says a rotation needs a restart:\n%s", banner)
	}

	client := &http.Client{
		Timeout:   10 * time.Second,
		Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool}},
	}
	resp, err := client.Get(url + "/healthz")
	if err != nil {
		t.Fatalf("HTTPS GET: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz over HTTPS = %d, want 200", resp.StatusCode)
	}
	resp, err = client.Get(url + "/readyz")
	if err != nil {
		t.Fatalf("HTTPS GET /readyz: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/readyz after startup = %d, want 200", resp.StatusCode)
	}

	plainURL := "http://" + strings.TrimPrefix(url, "https://")
	plain := &http.Client{Timeout: 10 * time.Second}
	plainResp, plainErr := plain.Get(plainURL + "/healthz")
	if plainErr == nil {
		defer func() { _ = plainResp.Body.Close() }()
		if plainResp.StatusCode != http.StatusBadRequest {
			t.Fatalf("a plaintext request = %d, want 400 or an error", plainResp.StatusCode)
		}
		body, _ := io.ReadAll(plainResp.Body)
		if strings.Contains(string(body), `"status"`) {
			t.Fatalf("a plaintext request was served by the API: %q", body)
		}
	}
}

// TestServeRequestTimeoutEndToEnd covers the flag reaching server.Config. A one-nanosecond
// deadline is deterministic: the request is past it before the handler submits any work.
func TestServeRequestTimeoutEndToEnd(t *testing.T) {
	outFile, _, url := startServeCapturingStreams(t, "--request-timeout", "1ns")

	banner, err := os.ReadFile(outFile.Name())
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}
	if !strings.Contains(string(banner), "timeout:    1ns per request") {
		t.Errorf("the banner does not report the deadline:\n%s", banner)
	}

	resp := postJSON(t, url, "/v1/completions", `{"prompt": "hi", "max_tokens": 16}`)
	if resp.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("POST /v1/completions = %d, want 504", resp.StatusCode)
	}
	body := decodeResponse[errorBody](t, resp)
	if body.Error.Code != "request_timeout" {
		t.Errorf("code = %q, want request_timeout", body.Error.Code)
	}
	if !strings.Contains(body.Error.Message, "1ns") {
		t.Errorf("message %q does not name the configured deadline", body.Error.Message)
	}
}

// getWithAuth issues a GET to a running server with an optional Authorization header.
func getWithAuth(t *testing.T, base, path, auth string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, base+path, nil)
	if err != nil {
		t.Fatalf("build GET %s: %v", path, err)
	}
	if auth != "" {
		req.Header.Set("Authorization", auth)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("GET %s: %v", path, err)
	}
	return resp
}

// postJSON posts a JSON body to a running server.
func postJSON(t *testing.T, base, path, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(base+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	return resp
}

// errorBody is the API's error envelope, redeclared here because these tests live in package main
// and the server's type is internal to its package.
type errorBody struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
}

// decodeResponse decodes one JSON value from a response body and closes it.
func decodeResponse[T any](t *testing.T, resp *http.Response) T {
	t.Helper()
	defer func() { _ = resp.Body.Close() }()
	var out T
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	return out
}
