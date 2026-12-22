package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// cmdHealthcheck implements "orbix healthcheck": probe a running server's /healthz.
//
// It exists for the container case. The runtime image is a distroless Debian base (the CUDA
// binding makes the binary dynamically linked to libc), so there is no curl, no wget and no
// shell to write a probe in. A `HEALTHCHECK` line and a Kubernetes httpGet probe both need an
// http client that is already inside the image, and this command is that client.
//
// The check is deliberately the same request a load balancer would make, rather than a "is the
// process alive" test: /healthz is answered from the HTTP layer after the engine exists, so a
// 200 means the weights are resident. A probe that only proved the process had not exited would
// call a still-loading server healthy, which is the failure mode a start-period is meant to
// cover and a process-existence probe cannot.
func cmdHealthcheck(args []string) error {
	fs := flag.NewFlagSet("healthcheck", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	addr := fs.String("addr", "http://127.0.0.1:8080", "base URL of the server to probe")
	timeout := fs.Duration("timeout", 3*time.Second, "how long the whole probe may take")
	quiet := fs.Bool("quiet", false, "print nothing on success; the exit status is the answer")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("healthcheck: unexpected argument %q", fs.Arg(0))
	}
	if *timeout <= 0 {
		return fmt.Errorf("healthcheck: --timeout must be positive, got %v", *timeout)
	}

	// The value may already end with the path this command probes. Accepting both spellings is
	// what a reader expects from a flag documented as "the server to probe": passing
	// http://host:8080/healthz -- the URL they would type into curl -- used to produce
	// /healthz/healthz and a 404 that names the concatenation rather than the mistake.
	base := trimTrailingSlash(*addr)
	probeURL := base
	if !strings.HasSuffix(base, "/healthz") {
		probeURL = base + "/healthz"
	}
	// A base URL needs a scheme, and the flag is named --addr like serve's, whose value is a bare
	// host:port. Passing that form here reaches client.Get as "127.0.0.1:8080/healthz" and fails
	// with `parse "127.0.0.1:8080/healthz": first path segment in URL cannot contain colon`, which
	// says what the parser saw and not what to type. The check below turns it into the fix.
	if !strings.Contains(*addr, "://") {
		return fmt.Errorf("healthcheck: --addr is a base URL such as http://127.0.0.1:8080, got %q; "+
			"the bare host:port that serve accepts is not a URL", redactURLCredentials(*addr))
	}
	// The scheme has to be http(s) and there has to be a host, the same rule serve applies to
	// --otlp-endpoint: with only the "://" check above, http:// reaches the client as "http:/healthz"
	// and fails with "no Host in request URL", ftp:// answers "unsupported protocol scheme",
	// and ftp://host or http://host:99999 fail deep in the transport rather than naming the
	// flag. Checked before any request, so a typo costs no timeout.
	u, uerr := url.Parse(base)
	if uerr != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("healthcheck: --addr is a base URL such as http://127.0.0.1:8080, got %q: "+
			"it must be an http(s) URL with a host", redactURLCredentials(*addr))
	}
	// The port range is the same rule serve applies to --otlp-endpoint, kept in one helper:
	// url.Parse accepts any digits in the port position and the transport only rejects them at
	// dial time as "invalid port", so the refusal must name --addr and the allowed range here.
	if err := checkFlagURLPort("--addr", *addr, u); err != nil {
		return fmt.Errorf("healthcheck: %w", err)
	}
	// The probe URL is built by appending "/healthz" to the base string, so a query or fragment
	// would not survive: "http://host:8080?x=1" becomes a path "/" with query "x=1/healthz",
	// and "http://host:8080#frag" puts "/healthz" in the fragment so the request goes to "/".
	// A probe that silently measured a different URL than the one the operator named is worse
	// than no probe, so the shape is refused here, the same rule serve applies to
	// --otlp-endpoint. A bare trailing "?" is url.ForceQuery and is caught too.
	if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return fmt.Errorf("healthcheck: --addr %q must not carry a query or fragment: "+
			"the probe appends /healthz to the value, so either would be sent as part of the path",
			redactURLCredentials(*addr))
	}
	client := &http.Client{Timeout: *timeout}
	// The request keeps the credentials; every message below shows the masked form.
	shownProbe := redactURLCredentials(probeURL)

	resp, err := client.Get(probeURL)
	if err != nil {
		return fmt.Errorf("healthcheck: %s: %w", shownProbe, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("healthcheck: %s answered %d, want 200", shownProbe, resp.StatusCode)
	}
	// The body names the model. Decoding it is what separates "something is listening on this
	// port" from "this server is serving a model" -- a proxy or a stale process on the same
	// port would pass the status check alone.
	var body struct {
		Status string `json:"status"`
		Model  string `json:"model"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return fmt.Errorf("healthcheck: %s: decode body: %w", shownProbe, err)
	}
	if body.Status != "ok" {
		return fmt.Errorf("healthcheck: %s reported status %q, want \"ok\"", shownProbe, body.Status)
	}
	if !*quiet {
		fmt.Printf("ok: %s serving %s\n", shownProbe, body.Model)
	}
	return nil
}

// trimTrailingSlash removes trailing slashes from a base URL so "/healthz" is appended to a
// path that ends once, not twice. `http://host:8080/` and `http://host:8080` are the same server
// and are meant to work the same way.
func trimTrailingSlash(s string) string {
	for len(s) > 0 && s[len(s)-1] == '/' {
		s = s[:len(s)-1]
	}
	return s
}
