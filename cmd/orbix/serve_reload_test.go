package main

import (
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// writeKeyFile writes one key file, which is also the API the reloader sees.
func writeKeyFile(t *testing.T, path, body string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// waitForStatus polls a route until the key reports want, or the deadline expires. A reload is
// asynchronous by design (SIGHUP or the poll tick), so a test cannot read once and call it done.
func waitForStatus(t *testing.T, base, path, auth string, want int, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var last int
	for time.Now().Before(deadline) {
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
		last = resp.StatusCode
		_ = resp.Body.Close()
		if last == want {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("%s with %q settled at %d, want %d within %v", path, auth, last, want, timeout)
}

// waitForLog polls a captured stderr file for text. A reload is asynchronous (SIGHUP is
// delivered to the command's signal loop, not to this goroutine), so a fixed sleep either makes
// the test slow or flakes on a loaded host.
func waitForLog(t *testing.T, path, want string, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var last string
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		last = string(data)
		if strings.Contains(last, want) {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("%s did not contain %q within %v; last contents:\n%s", path, want, timeout, last)
}

// TestFileStampDetectsASymlinkSwap covers the Kubernetes Secret layout: the leaf file is a
// symlink through ..data, and a Secret update swaps that directory rather than rewriting the
// leaf. The resolved target is part of the stamp for exactly this case.
func TestFileStampDetectsASymlinkSwap(t *testing.T) {
	dir := t.TempDir()
	one := filepath.Join(dir, "one")
	two := filepath.Join(dir, "two")
	for _, d := range []string{one, two} {
		if err := os.Mkdir(d, 0o700); err != nil {
			t.Fatalf("mkdir %s: %v", d, err)
		}
	}
	writeKeyFile(t, filepath.Join(one, "key"), "same-size-a")
	writeKeyFile(t, filepath.Join(two, "key"), "same-size-b")
	link := filepath.Join(dir, "api-key")
	if err := os.Symlink(filepath.Join(one, "key"), link); err != nil {
		t.Fatalf("symlink: %v", err)
	}
	before := stampFile(link)
	if err := os.Remove(link); err != nil {
		t.Fatalf("remove symlink: %v", err)
	}
	if err := os.Symlink(filepath.Join(two, "key"), link); err != nil {
		t.Fatalf("symlink swap: %v", err)
	}
	after := stampFile(link)
	if before.equal(after) {
		t.Fatalf("the stamp did not change across a symlink target swap: %+v", before)
	}
}

func TestGuardFlagParsingAPIKeyFile(t *testing.T) {
	g := parseGuardFlags(t, "--api-key-file", "/tmp/keys")
	if got := *g.apiKeyFile; got != "/tmp/keys" {
		t.Errorf("--api-key-file = %q, want /tmp/keys", got)
	}
	if len(g.apiKeys.keys) != 0 {
		t.Errorf("--api-key collected %v while --api-key-file was used", g.apiKeys.keys)
	}
}

func TestResolveAPIKeyFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "keys")
	writeKeyFile(t, path, " key-one \nkey-two,key-three\n\n")
	keys, err := readAPIKeyFile(path)
	if err != nil {
		t.Fatalf("readAPIKeyFile: %v", err)
	}
	want := []string{"key-one", "key-two", "key-three"}
	if len(keys) != len(want) {
		t.Fatalf("keys = %v, want %v", keys, want)
	}
	for i := range want {
		if keys[i] != want[i] {
			t.Errorf("key %d = %q, want %q", i, keys[i], want[i])
		}
	}

	// The file wins over the environment, and the two flags are mutually exclusive. The errors
	// name both flags so the operator does not have to guess which source was refused.
	got, err := resolveAPIKeys(nil, path, func(string) string { return "env-key" })
	if err != nil {
		t.Fatalf("resolveAPIKeys file: %v", err)
	}
	if len(got) != 3 || got[0] != "key-one" {
		t.Errorf("file did not win over the environment: %v", got)
	}
	if _, err := resolveAPIKeys([]string{"flag-key"}, path, func(string) string { return "" }); err == nil {
		t.Fatal("resolveAPIKeys accepted --api-key and --api-key-file together")
	} else {
		for _, want := range []string{"--api-key", "--api-key-file", "mutually exclusive"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("mutual-exclusion error %q does not mention %q", err, want)
			}
		}
	}

	empty := filepath.Join(dir, "empty")
	writeKeyFile(t, empty, " \n,,\n")
	if _, err := readAPIKeyFile(empty); err == nil {
		t.Fatal("readAPIKeyFile accepted an empty file")
	} else if !strings.Contains(err.Error(), empty) || !strings.Contains(err.Error(), "no API key") {
		t.Errorf("empty-file error %q does not name the path and the reason", err)
	}
	missing := filepath.Join(dir, "missing")
	if _, err := readAPIKeyFile(missing); err == nil {
		t.Fatal("readAPIKeyFile accepted a missing file")
	} else if !strings.Contains(err.Error(), missing) {
		t.Errorf("missing-file error %q does not name the path", err)
	}
}

// TestServeAPIKeyFileEndToEnd drives the real command: the file is read at startup, a SIGHUP
// swaps it, and an empty replacement is refused while the old keys keep working.
func TestServeAPIKeyFileEndToEnd(t *testing.T) {
	// signal.Notify disables the default action for the window before cmdServe installs its own.
	// Without this subscription a SIGHUP that arrived a moment early would terminate the test
	// binary instead of testing the reloader.
	guard := make(chan os.Signal, 1)
	signal.Notify(guard, syscall.SIGHUP)
	defer signal.Stop(guard)

	keyFile := filepath.Join(t.TempDir(), "keys")
	writeKeyFile(t, keyFile, "old-key\n")
	outFile, errFile, url := startServeCapturingStreams(t, "--api-key-file", keyFile)

	if got := getWithAuth(t, url, "/v1/models", "Bearer old-key").StatusCode; got != http.StatusOK {
		t.Fatalf("old key at startup = %d, want 200", got)
	}
	if got := getWithAuth(t, url, "/v1/models", "Bearer new-key").StatusCode; got != http.StatusUnauthorized {
		t.Fatalf("new key before reload = %d, want 401", got)
	}

	writeKeyFile(t, keyFile, "new-key\n")
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP: %v", err)
	}
	waitForStatus(t, url, "/v1/models", "Bearer new-key", http.StatusOK, 5*time.Second)
	waitForStatus(t, url, "/v1/models", "Bearer old-key", http.StatusUnauthorized, 5*time.Second)

	// A bad replacement is a log line, not a shutdown: the old set must keep serving and the
	// command must still be able to shut down through the same signal loop.
	writeKeyFile(t, keyFile, "")
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP: %v", err)
	}
	waitForLog(t, errFile.Name(), "keeping previous API keys", 5*time.Second)
	if got := getWithAuth(t, url, "/v1/models", "Bearer new-key").StatusCode; got != http.StatusOK {
		t.Fatalf("key after a bad reload = %d, want 200; the old set should be retained", got)
	}
	banner, err := os.ReadFile(outFile.Name())
	if err != nil {
		t.Fatalf("read banner: %v", err)
	}
	if !strings.Contains(string(banner), "auth:       1 API key(s)") {
		t.Errorf("banner does not report the startup key count:\n%s", banner)
	}

	// A file that disappears is the same failure class as one that is empty: the process keeps
	// serving with the old set and stays alive for a later SIGHUP/poll.
	if err := os.Remove(keyFile); err != nil {
		t.Fatalf("remove key file: %v", err)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP after remove: %v", err)
	}
	time.Sleep(100 * time.Millisecond)
	if got := getWithAuth(t, url, "/v1/models", "Bearer new-key").StatusCode; got != http.StatusOK {
		t.Fatalf("key after the file disappeared = %d, want 200", got)
	}
}

// TestServeAPIKeyFilePolling covers the other path into the reloader: no signal, just the
// periodic stat. The interval is shortened for the test; production uses 30s.
func TestServeAPIKeyFilePolling(t *testing.T) {
	saved := reloadPollIntervalNanos.Load()
	reloadPollIntervalNanos.Store(int64(50 * time.Millisecond))
	t.Cleanup(func() { reloadPollIntervalNanos.Store(saved) })

	keyFile := filepath.Join(t.TempDir(), "keys")
	writeKeyFile(t, keyFile, "before-key\n")
	_, _, url := startServeCapturingStreams(t, "--api-key-file", keyFile)
	if got := getWithAuth(t, url, "/v1/models", "Bearer before-key").StatusCode; got != http.StatusOK {
		t.Fatalf("startup key = %d, want 200", got)
	}
	writeKeyFile(t, keyFile, "after-key\n")
	waitForStatus(t, url, "/v1/models", "Bearer after-key", http.StatusOK, 5*time.Second)
	waitForStatus(t, url, "/v1/models", "Bearer before-key", http.StatusUnauthorized, 5*time.Second)
}

// tlsClient returns a client that trusts exactly one pool and does not reuse connections, so a
// request forces a handshake and observes the certificate currently loaded.
func tlsClient(pool *x509.CertPool) *http.Client {
	return &http.Client{
		Timeout: 5 * time.Second,
		Transport: &http.Transport{
			TLSClientConfig:   &tls.Config{RootCAs: pool},
			DisableKeepAlives: true,
		},
	}
}

func tlsFingerprint(t *testing.T, client *http.Client, url string) [sha256.Size]byte {
	t.Helper()
	resp, err := client.Get(url + "/healthz")
	if err != nil {
		t.Fatalf("HTTPS GET: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.TLS == nil || len(resp.TLS.PeerCertificates) == 0 {
		t.Fatal("the HTTPS response carries no peer certificate")
	}
	return sha256.Sum256(resp.TLS.PeerCertificates[0].Raw)
}

// TestTLSKeypairReloadSwitchesHandshakes proves a reload changes the certificate for new
// connections while the same listener keeps serving, and that a bad PEM leaves the last good
// certificate in place.
func TestTLSKeypairReloadSwitchesHandshakes(t *testing.T) {
	certFile, keyFile, poolOne := writeSelfSignedCert(t)
	holder, err := loadServeTLS(certFile, keyFile)
	if err != nil {
		t.Fatalf("loadServeTLS: %v", err)
	}
	ln, err := listenForServe("127.0.0.1:0", holder.Config())
	if err != nil {
		t.Fatalf("listenForServe: %v", err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })
	base := "https://" + ln.Addr().String()

	first := tlsFingerprint(t, tlsClient(poolOne), base)

	// Generate a second pair and write it over the first paths, which is what a mounted Secret
	// update looks like to the process. The files are separate PEMs, so both are replaced.
	certTwo, keyTwo, poolTwo := writeSelfSignedCert(t)
	certPEM, err := os.ReadFile(certTwo)
	if err != nil {
		t.Fatalf("read second cert: %v", err)
	}
	keyPEM, err := os.ReadFile(keyTwo)
	if err != nil {
		t.Fatalf("read second key: %v", err)
	}
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatalf("replace cert: %v", err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatalf("replace key: %v", err)
	}
	if err := holder.Reload(); err != nil {
		t.Fatalf("Reload: %v", err)
	}
	second := tlsFingerprint(t, tlsClient(poolTwo), base)
	if first == second {
		t.Fatal("the certificate did not change after Reload")
	}

	// A bad PEM must not replace the good certificate. The client that trusts the second pair
	// still succeeds, and the load returns an error the reloader logs.
	if err := os.WriteFile(certFile, []byte("not a certificate\n"), 0o600); err != nil {
		t.Fatalf("write bad cert: %v", err)
	}
	if err := holder.Reload(); err == nil {
		t.Fatal("Reload accepted a bad PEM")
	}
	afterBad := tlsFingerprint(t, tlsClient(poolTwo), base)
	if afterBad != second {
		t.Fatal("a bad reload changed the serving certificate")
	}
}

// TestServeTLSPollingReloads is the TLS half of the poll test: no signal, only the periodic
// stat. It uses the same shortened interval as the key poll test.
func TestServeTLSPollingReloads(t *testing.T) {
	saved := reloadPollIntervalNanos.Load()
	reloadPollIntervalNanos.Store(int64(50 * time.Millisecond))
	t.Cleanup(func() { reloadPollIntervalNanos.Store(saved) })

	certFile, keyFile, poolOne := writeSelfSignedCert(t)
	_, _, url := startServeCapturingStreams(t, "--tls-cert", certFile, "--tls-key", keyFile)
	first := tlsFingerprint(t, tlsClient(poolOne), url)

	certTwo, keyTwo, poolTwo := writeSelfSignedCert(t)
	certPEM, err := os.ReadFile(certTwo)
	if err != nil {
		t.Fatalf("read second cert: %v", err)
	}
	keyPEM, err := os.ReadFile(keyTwo)
	if err != nil {
		t.Fatalf("read second key: %v", err)
	}
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatalf("replace cert: %v", err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatalf("replace key: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		if time.Now().After(deadline) {
			t.Fatal("the certificate did not change within 5s of the poll")
		}
		resp, err := tlsClient(poolTwo).Get(url + "/healthz")
		if err == nil {
			_ = resp.Body.Close()
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	second := tlsFingerprint(t, tlsClient(poolTwo), url)
	if first == second {
		t.Fatal("the certificate did not change after polling")
	}
}

// TestServeTLSReloadsOnSIGHUP wires the holder into the command: the listener is not rebuilt,
// but a SIGHUP replaces the certificate new connections see.
func TestServeTLSReloadsOnSIGHUP(t *testing.T) {
	guard := make(chan os.Signal, 1)
	signal.Notify(guard, syscall.SIGHUP)
	defer signal.Stop(guard)

	certFile, keyFile, poolOne := writeSelfSignedCert(t)
	_, errFile, url := startServeCapturingStreams(t, "--tls-cert", certFile, "--tls-key", keyFile)
	first := tlsFingerprint(t, tlsClient(poolOne), url)

	certTwo, keyTwo, poolTwo := writeSelfSignedCert(t)
	certPEM, err := os.ReadFile(certTwo)
	if err != nil {
		t.Fatalf("read second cert: %v", err)
	}
	keyPEM, err := os.ReadFile(keyTwo)
	if err != nil {
		t.Fatalf("read second key: %v", err)
	}
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatalf("replace cert: %v", err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatalf("replace key: %v", err)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		if time.Now().After(deadline) {
			t.Fatal("the certificate did not change within 5s of SIGHUP")
		}
		resp, err := tlsClient(poolTwo).Get(url + "/healthz")
		if err == nil {
			_ = resp.Body.Close()
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	second := tlsFingerprint(t, tlsClient(poolTwo), url)
	if first == second {
		t.Fatal("the certificate did not change after SIGHUP")
	}

	// A malformed pair after a good rotation is logged, keeps the last good certificate, and
	// does not take the command down.
	if err := os.WriteFile(certFile, []byte("not a certificate\n"), 0o600); err != nil {
		t.Fatalf("write bad cert: %v", err)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP with a bad pair: %v", err)
	}
	waitForLog(t, errFile.Name(), "keeping previous TLS certificate", 5*time.Second)
	if got := tlsFingerprint(t, tlsClient(poolTwo), url); got != second {
		t.Fatal("a bad TLS reload changed the serving certificate")
	}
}

// TestServeAPIKeyFileFlagsRejectCombinations checks the command-level refusal, not only the
// helper: a process that names both sources must stop before opening a model.
func TestServeAPIKeyFileFlagsRejectCombinations(t *testing.T) {
	dir := t.TempDir()
	keyFile := filepath.Join(dir, "keys")
	writeKeyFile(t, keyFile, "file-key\n")
	err := cmdServe([]string{"--model", filepath.Join(dir, "absent.gguf"),
		"--api-key", "flag-key", "--api-key-file", keyFile})
	if err == nil {
		t.Fatal("cmdServe accepted both --api-key and --api-key-file")
	}
	for _, want := range []string{"--api-key", "--api-key-file", "mutually exclusive"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	if strings.Contains(err.Error(), "absent.gguf") {
		t.Fatalf("the model was opened before the key sources were checked: %v", err)
	}
}

// TestServeAPIKeyFileEmptyAtStartup covers the startup rule: an empty file is a configuration
// error, not a server with authentication silently off.
func TestServeAPIKeyFileEmptyAtStartup(t *testing.T) {
	dir := t.TempDir()
	keyFile := filepath.Join(dir, "keys")
	writeKeyFile(t, keyFile, "\n")
	err := cmdServe([]string{"--model", filepath.Join(dir, "absent.gguf"), "--api-key-file", keyFile})
	if err == nil {
		t.Fatal("cmdServe accepted an empty --api-key-file")
	}
	for _, want := range []string{"--api-key-file", keyFile, "no API key"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
}

// TestServeHelpMentionsKeyFileAndReload pins the help and banner wording that says how a
// rotation happens. It also rejects the old "needs a restart" claim, which is now false.
func TestServeHelpMentionsKeyFileAndReload(t *testing.T) {
	out := captureStderr(t, func() {
		_ = cmdServe([]string{"-h"})
	})
	for _, want := range []string{"-api-key-file", "SIGHUP", "every 30s"} {
		if !strings.Contains(out, want) {
			t.Errorf("serve -h does not mention %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "rotation needs a restart") {
		t.Errorf("serve -h still says a rotation needs a restart:\n%s", out)
	}
}
