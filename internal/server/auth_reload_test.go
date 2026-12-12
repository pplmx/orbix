package server

import (
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/pplmx/orbix/internal/gguftest"
)

// authStatus sends one /v1/models request with key and returns its status. The request is
// deliberately the cheap route: this test is about the key snapshot, not about inference.
func authStatus(t *testing.T, h http.Handler, key string) int {
	t.Helper()
	auth := ""
	if key != "" {
		auth = "Bearer " + key
	}
	resp := guardRequest(t, h, http.MethodGet, "/v1/models", "", auth, "")
	defer func() { _ = resp.Body.Close() }()
	return resp.StatusCode
}

// TestSetAPIKeysSwitchesAtomically covers the replacement itself: old key out, new key in, and
// an invalid replacement leaves the previous set working.
func TestSetAPIKeysSwitchesAtomically(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{APIKeys: []string{"old-key"}})
	h := srv.Handler()

	if got := authStatus(t, h, "old-key"); got != http.StatusOK {
		t.Fatalf("old key before reload = %d, want 200", got)
	}
	if got := authStatus(t, h, "new-key"); got != http.StatusUnauthorized {
		t.Fatalf("new key before reload = %d, want 401", got)
	}

	if err := srv.SetAPIKeys([]string{"new-key", "second-key"}); err != nil {
		t.Fatalf("SetAPIKeys: %v", err)
	}
	if got := authStatus(t, h, "old-key"); got != http.StatusUnauthorized {
		t.Fatalf("old key after reload = %d, want 401", got)
	}
	for _, key := range []string{"new-key", "second-key"} {
		if got := authStatus(t, h, key); got != http.StatusOK {
			t.Errorf("%s after reload = %d, want 200", key, got)
		}
	}

	// A rejected replacement must not clear or partially replace the good set. The error is
	// asserted by field name because the reloader logs it and an operator has to know which
	// configuration was refused.
	if err := srv.SetAPIKeys([]string{"third-key", ""}); err == nil {
		t.Fatal("SetAPIKeys accepted an empty key")
	} else if got := err.Error(); !strings.Contains(got, "APIKeys") {
		t.Errorf("error %q does not name the APIKeys field", got)
	}
	for _, key := range []string{"new-key", "second-key"} {
		if got := authStatus(t, h, key); got != http.StatusOK {
			t.Errorf("%s after a failed reload = %d, want 200", key, got)
		}
	}
	if got := authStatus(t, h, "third-key"); got != http.StatusUnauthorized {
		t.Errorf("a partially applied key = %d, want 401", got)
	}
}

// TestSetAPIKeysEnablesAuthAfterHandlerConstruction proves the middleware is installed even
// when the server starts without keys. A reload is allowed to turn authentication on; a Handler
// built while the snapshot was nil must still consult the new one on the next request.
func TestSetAPIKeysEnablesAuthAfterHandlerConstruction(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{})
	h := srv.Handler()

	if got := authStatus(t, h, ""); got != http.StatusOK {
		t.Fatalf("an unauthenticated request before keys = %d, want 200", got)
	}
	if err := srv.SetAPIKeys([]string{"enabled-key"}); err != nil {
		t.Fatalf("SetAPIKeys: %v", err)
	}
	if got := authStatus(t, h, ""); got != http.StatusUnauthorized {
		t.Fatalf("an unauthenticated request after enabling keys = %d, want 401", got)
	}
	if got := authStatus(t, h, "enabled-key"); got != http.StatusOK {
		t.Fatalf("the enabled key = %d, want 200", got)
	}
}

// TestSetAPIKeysUnderConcurrentRequests is the race test for the atomic snapshot. It is run by
// the normal suite (the package is also exercised under -race by `just test-race`): a writer
// alternates snapshots while readers send both keys, and the only allowed statuses are 200 and
// 401 -- a torn or locked implementation shows up as a 500, a panic, or a race report.
func TestSetAPIKeysUnderConcurrentRequests(t *testing.T) {
	srv, _ := newTestServerConfig(t, gguftest.Default(), Config{APIKeys: []string{"one"}})
	h := srv.Handler()

	var wg sync.WaitGroup
	var failures atomic.Int64
	stop := make(chan struct{})

	// Two readers, each looping until the writer finishes. The keys are different enough that
	// a prefix comparison cannot make both pass.
	for _, key := range []string{"one", "two"} {
		wg.Add(1)
		go func(key string) {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				status := authStatus(t, h, key)
				if status != http.StatusOK && status != http.StatusUnauthorized {
					failures.Add(1)
					return
				}
			}
		}(key)
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(stop)
		for i := 0; i < 50; i++ {
			if i%2 == 0 {
				if err := srv.SetAPIKeys([]string{"two"}); err != nil {
					t.Errorf("SetAPIKeys(two): %v", err)
					return
				}
			} else {
				if err := srv.SetAPIKeys([]string{"one"}); err != nil {
					t.Errorf("SetAPIKeys(one): %v", err)
					return
				}
			}
		}
	}()
	wg.Wait()
	if got := failures.Load(); got != 0 {
		t.Fatalf("%d requests answered a status other than 200/401 during reload", got)
	}

	// The final snapshot is deterministic even though the readers raced the writes.
	if err := srv.SetAPIKeys([]string{"final"}); err != nil {
		t.Fatalf("final SetAPIKeys: %v", err)
	}
	if got := authStatus(t, h, "final"); got != http.StatusOK {
		t.Errorf("final key = %d, want 200", got)
	}
	if got := authStatus(t, h, "one"); got != http.StatusUnauthorized {
		t.Errorf("stale key = %d, want 401", got)
	}
}
