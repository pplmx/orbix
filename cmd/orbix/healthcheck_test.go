package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestHealthcheckReportsSuccessAndFailure covers the probe command.
//
// It exists because the container runtime is a distroless Debian base with no curl, no wget
// and no shell. Both a Docker HEALTHCHECK and a Kubernetes
// exec probe need an http client inside the image, and this command is it. A probe that was
// wrong in the permissive direction -- reporting success against a server that is not serving --
// would let a container be marked ready before its weights were resident.
func TestHealthcheckReportsSuccessAndFailure(t *testing.T) {
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			t.Errorf("probed %q, want /healthz", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","model":"tiny"}`))
	}))
	defer ok.Close()

	out := captureStdout(t, func() {
		if err := cmdHealthcheck([]string{"--addr", ok.URL}); err != nil {
			t.Errorf("healthcheck against a healthy server: %v", err)
		}
	})
	if !strings.Contains(out, "tiny") {
		t.Errorf("the report does not name the model: %q", out)
	}

	// --quiet prints nothing: the exit status is the answer, which is what a probe reads.
	quiet := captureStdout(t, func() {
		if err := cmdHealthcheck([]string{"--addr", ok.URL, "--quiet"}); err != nil {
			t.Errorf("healthcheck --quiet: %v", err)
		}
	})
	if quiet != "" {
		t.Errorf("--quiet printed %q", quiet)
	}

	// A trailing slash is the same server and must not become "//healthz".
	for _, suffix := range []string{"/", "//", "///"} {
		slashed := captureStdout(t, func() {
			if err := cmdHealthcheck([]string{"--addr", ok.URL + suffix, "--quiet"}); err != nil {
				t.Errorf("healthcheck with %q appended to the address: %v", suffix, err)
			}
		})
		if slashed != "" {
			t.Errorf("--quiet with %q appended printed %q", suffix, slashed)
		}
	}

	// The probe's own path, which is the URL a reader copies out of curl. Appending it a second
	// time produced /healthz/healthz and a 404 -- measured before this was accepted, and the
	// message named the concatenation rather than saying the flag may already carry the path.
	for _, addr := range []string{ok.URL + "/healthz", ok.URL + "/healthz/"} {
		if err := cmdHealthcheck([]string{"--addr", addr, "--quiet"}); err != nil {
			t.Errorf("healthcheck with the probe path already in --addr (%q): %v", addr, err)
		}
	}
}

// TestHealthcheckQuietStillFails covers the one pairing the container's health probe depends on.
//
// --quiet means "print nothing on success", not "print nothing and report success". The Dockerfile
// runs `healthcheck --quiet` as its HEALTHCHECK, so a --quiet that swallowed the error would make
// every container report healthy while its server was down -- the one signal an orchestrator acts
// on, inverted. The success cases above check the silence; nothing checked that the failure
// survives it.
//
// Measured against the built binary before writing this: a dead port exits 1 with and without
// --quiet, a live one exits 0 with and without it. Don't read $? after a pipe to head -- it reports
// head's status, and that mistake made this gap look like a defect for a few minutes.
func TestHealthcheckQuietStillFails(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	addr := dead.URL
	dead.Close() // nothing is listening now, which is the case that must fail

	for _, args := range [][]string{
		{"--addr", addr},
		{"--addr", addr, "--quiet"},
	} {
		var err error
		_ = captureStdout(t, func() { err = cmdHealthcheck(args) })
		if err == nil {
			t.Errorf("healthcheck %v against a dead server returned no error; --quiet must not "+
				"turn a failure into a success", args)
			continue
		}
		if !strings.Contains(err.Error(), "healthcheck") {
			t.Errorf("healthcheck %v: error %q does not name the command", args, err)
		}
	}
}

// TestTrimTrailingSlash removes every trailing slash, not just one.
//
// The loop it replaced this shape of was untested: trimming a single slash instead left every
// test green, because the healthy-server case above appends exactly one and the handler checks
// only the path. A caller passing "http://host:8080//" -- from a template that appends a slash
// to a value that already ended with one -- would then probe "//healthz", which a mux serving
// only "/healthz" answers with 404.
func TestTrimTrailingSlash(t *testing.T) {
	cases := []struct{ in, want string }{
		{"http://host:8080", "http://host:8080"},
		{"http://host:8080/", "http://host:8080"},
		{"http://host:8080///", "http://host:8080"},
		{"http://host/prefix//", "http://host/prefix"},
		// Everything is a slash: the answer is the empty string, and the caller builds
		// "/healthz", which http.Get rejects as a missing scheme rather than probing.
		{"///", ""},
		{"", ""},
	}
	for _, c := range cases {
		if got := trimTrailingSlash(c.in); got != c.want {
			t.Errorf("trimTrailingSlash(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

// TestHealthcheckFailsOnADegradedServer covers the cases a status-code-only check would pass.
//
// A 200 from a proxy, a stale process, or a server answering an empty body are all "something
// is listening" and none of them is "this model is ready". Each is asserted separately so a
// future rewrite cannot keep the status check and quietly drop the body check.
func TestHealthcheckFailsOnADegradedServer(t *testing.T) {
	cases := []struct {
		name    string
		handler http.HandlerFunc
		// want is the data the message has to carry. Asserting only that an error came back
		// cannot tell "the server answered 404" from "the body did not parse", and both are
		// in the container's log as the reason a rollout was held.
		want []string
	}{
		{"wrong status", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}, []string{"503", "200"}},
		// A body that would pass, behind a status that does not: the status is checked first,
		// so the 404 is the answer rather than a successful parse.
		{"404 with a healthy body", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"status":"ok","model":"tiny"}`))
		}, []string{"404", "200"}},
		{"status not ok", func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"status":"loading","model":"tiny"}`))
		}, []string{`"loading"`, `"ok"`}},
		{"body is not json", func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`<html>hello</html>`))
		}, []string{"decode body"}},
		{"empty body", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}, []string{"decode body"}},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv := httptest.NewServer(c.handler)
			defer srv.Close()
			_ = captureStdout(t, func() {
				err := cmdHealthcheck([]string{"--addr", srv.URL, "--quiet"})
				if err == nil {
					t.Fatal("healthcheck reported success against a server that is not healthy")
				}
				for _, want := range c.want {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not mention %q", err, want)
					}
				}
			})
		})
	}
}

// TestHealthcheckRefusesBadArguments covers the two ways the command itself can be wrong.
func TestHealthcheckRefusesBadArguments(t *testing.T) {
	// Both sides of the bound, and the message rather than the fact of an error. Asserting only
	// `err != nil` was vacuous here: with no --addr the command probed the default port, nothing
	// listened, and the connection failed -- so the test passed after the timeout check was
	// deleted outright. Measured before fixing: removing the whole `--timeout <= 0` branch left
	// this test green.
	for _, timeout := range []string{"0s", "-1s"} {
		_ = captureStdout(t, func() {
			err := cmdHealthcheck([]string{"--addr", "http://127.0.0.1:1", "--timeout", timeout})
			if err == nil {
				t.Fatalf("--timeout %s was accepted", timeout)
			}
			if !strings.Contains(err.Error(), "must be positive") {
				t.Errorf("--timeout %s failed with %q, which is not the refusal that should "+
					"have caught it", timeout, err)
			}
		})
	}
	_ = captureStdout(t, func() {
		if err := cmdHealthcheck([]string{"stray"}); err == nil {
			t.Error("a stray positional argument was accepted")
		}
	})
	// The flag is named --addr, which serve takes as a bare host:port. Copying that value here
	// used to reach http.Get and fail with `parse "127.0.0.1:8080/healthz": first path segment
	// in URL cannot contain colon` -- true, and no help at all. The refusal now names the fix.
	_ = captureStdout(t, func() {
		err := cmdHealthcheck([]string{"--addr", "127.0.0.1:8080"})
		if err == nil {
			t.Fatal("a bare host:port was accepted as a base URL")
		}
		for _, want := range []string{"http://", "base URL", "127.0.0.1:8080"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not mention %q", err, want)
			}
		}
	})
}

// TestHealthcheckRefusesAnUnusableBaseURL covers values that contain "://" but are not an
// address the probe can use: the scheme has to be http(s), a host has to be present, and a port
// has to be in range. Before this check http:// reached the client as "http:/healthz" ("no Host
// in request URL"), ftp:// answered "unsupported protocol scheme", and http://host:99999 dialled
// only to fail as "invalid port" -- transport errors that never name the flag the operator typed.
func TestHealthcheckRefusesAnUnusableBaseURL(t *testing.T) {
	for _, addr := range []string{"http://", "://bad", "ftp://127.0.0.1:8080"} {
		_ = captureStdout(t, func() {
			err := cmdHealthcheck([]string{"--addr", addr, "--timeout", "20ms"})
			if err == nil {
				t.Fatalf("--addr %q was accepted", addr)
			}
			for _, want := range []string{"--addr", "http(s) URL", addr} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("--addr %q failed with %q, which does not mention %q", addr, err, want)
				}
			}
		})
	}
	for _, addr := range []string{"http://127.0.0.1:99999", "http://127.0.0.1:0"} {
		_ = captureStdout(t, func() {
			err := cmdHealthcheck([]string{"--addr", addr, "--timeout", "20ms"})
			if err == nil {
				t.Fatalf("--addr %q was accepted", addr)
			}
			for _, want := range []string{"--addr", "65535", addr} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("--addr %q failed with %q, which does not mention %q", addr, err, want)
				}
			}
		})
	}
}

// TestHealthcheckKeepsURLPasswordOutOfItsOutput covers a credential in --addr.
//
// The password is still sent (net/http turns URL userinfo into Basic authorization), but every
// line the probe prints or returns must show it masked: these lines end up in container logs and
// CI output read well beyond the operator who typed the password. A non-200 response exercises
// the message path that otherwise has no reason to mention the URL's userinfo at all.
func TestHealthcheckKeepsURLPasswordOutOfItsOutput(t *testing.T) {
	const password = "hunter2-secret"
	var gotUser, gotPass string
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotUser, gotPass, _ = r.BasicAuth()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","model":"tiny"}`))
	}))
	defer ok.Close()
	base, host, _ := strings.Cut(ok.URL, "://")
	addr := base + "://user:" + password + "@" + host

	var err error
	out := captureStdout(t, func() { err = cmdHealthcheck([]string{"--addr", addr}) })
	if err != nil {
		t.Fatalf("healthcheck with userinfo: %v", err)
	}
	if gotUser != "user" || gotPass != password {
		t.Errorf("the probe sent basic auth %q/%q, want user/%q", gotUser, gotPass, password)
	}
	if strings.Contains(out, password) {
		t.Errorf("success output contains the password: %q", out)
	}
	if !strings.Contains(out, "user:xxxxx@") {
		t.Errorf("success output does not show the masked userinfo: %q", out)
	}

	// A wrong status is the failure path whose message names the probed URL.
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer bad.Close()
	base, host, _ = strings.Cut(bad.URL, "://")
	badAddr := base + "://user:" + password + "@" + host
	_ = captureStdout(t, func() { err = cmdHealthcheck([]string{"--addr", badAddr}) })
	if err == nil {
		t.Fatal("healthcheck accepted a 503")
	}
	if strings.Contains(err.Error(), password) {
		t.Errorf("failure message contains the password: %v", err)
	}
	if !strings.Contains(err.Error(), "user:xxxxx@") {
		t.Errorf("failure message does not show the masked userinfo: %v", err)
	}
}

// TestHealthcheckMasksASchemeLessUserinfoAndAList covers two shapes redactURLCredentials used
// to return verbatim or only partly masked.
//
// url.Parse accepts "user:secret@host:8080" as scheme "user" with an opaque remainder and no
// User field, so the helper returned it unchanged and the --addr error echoed the password.
// A comma-separated list fails url.Parse, and the hand fallback only looked at the first '@',
// so the second entry's password survived in the message. Both refuse before any request.
func TestHealthcheckMasksASchemeLessUserinfoAndAList(t *testing.T) {
	for _, addr := range []string{
		"user:hunter2@host:8080",
		"http://u:pw1@h:1,http://u:pw2@h:2",
		"http://user:hunter2#mid@host:8080",
	} {
		err := cmdHealthcheck([]string{"--addr", addr, "--timeout", "20ms"})
		if err == nil {
			t.Fatalf("--addr %q was accepted", addr)
		}
		msg := err.Error()
		for _, secret := range []string{"hunter2", "pw1", "pw2"} {
			if strings.Contains(msg, secret) {
				t.Errorf("--addr %q error leaks %q: %s", addr, secret, msg)
			}
		}
		if !strings.Contains(msg, "xxxxx@") {
			t.Errorf("--addr %q error does not show a masked userinfo: %s", addr, msg)
		}
	}
}

// TestHealthcheckRefusesAQueryOrFragment covers values that are valid URLs but cannot name the
// endpoint the probe builds. --addr is a base URL and the probe appends "/healthz" by string
// concatenation: a query turns into "x=1/healthz" appended to the query, and a fragment swallows
// the appended path so the request lands on "/". Before this check the probe quietly measured a
// different URL (against a live test server: "/" with query "x=1/healthz", or "/" for a
// fragment).
func TestHealthcheckRefusesAQueryOrFragment(t *testing.T) {
	for _, addr := range []string{
		"http://127.0.0.1:1?x=1",
		"http://127.0.0.1:1?",
		"http://127.0.0.1:1#frag",
		"http://127.0.0.1:1/healthz?x=1",
	} {
		_ = captureStdout(t, func() {
			err := cmdHealthcheck([]string{"--addr", addr, "--timeout", "20ms"})
			if err == nil {
				t.Fatalf("--addr %q was accepted", addr)
			}
			for _, want := range []string{"--addr", "query or fragment", "/healthz", addr} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("--addr %q failed with %q, which does not mention %q", addr, err, want)
				}
			}
		})
	}
	// The password is still masked in this new refusal, the same as the other --addr errors.
	_ = captureStdout(t, func() {
		err := cmdHealthcheck([]string{"--addr", "http://user:hunter2@127.0.0.1:1?x=1", "--timeout", "20ms"})
		if err == nil {
			t.Fatal("a --addr with userinfo and a query was accepted")
		}
		if strings.Contains(err.Error(), "hunter2") {
			t.Errorf("the refusal leaks the password: %v", err)
		}
		if !strings.Contains(err.Error(), "user:xxxxx@") {
			t.Errorf("the refusal does not show the masked userinfo: %v", err)
		}
	})
}
