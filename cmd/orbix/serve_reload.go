package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pplmx/orbix/internal/server"
)

// reloadPollIntervalNanos is how often the reloader stats the configured files, in nanoseconds.
//
// It is an atomic rather than a plain variable so a test can shorten the interval while a
// goroutine from a previous test is still finishing: the read happens once at Run's start, and
// a non-atomic test write there would be a race even though production never changes it. The
// poll itself is two stats (and one EvalSymlinks) per configured file per tick, never a read:
// reading only happens when the stamp changes or SIGHUP forces it.
var reloadPollIntervalNanos atomic.Int64

func init() { reloadPollIntervalNanos.Store(int64(30 * time.Second)) }

// fileStamp is what the reloader compares to decide whether a file changed.
//
// mtime and size are the cheap checks, and they are what makes a 30-second poll cost almost
// nothing. The resolved symlink target is the third field because a Kubernetes Secret is a leaf
// symlink to a versioned ..data directory: the Secret update swaps that directory, and a file
// written with the same size and a coarse mtime can otherwise look unchanged. EvalSymlinks
// follows both symlinks, so the target path changes when the Secret does.
type fileStamp struct {
	exists   bool
	size     int64
	modified time.Time
	target   string
	err      string
}

func stampFile(path string) fileStamp {
	info, err := os.Stat(path)
	if err != nil {
		return fileStamp{err: err.Error()}
	}
	target, _ := filepath.EvalSymlinks(path)
	return fileStamp{
		exists:   true,
		size:     info.Size(),
		modified: info.ModTime(),
		target:   target,
	}
}

func (s fileStamp) equal(other fileStamp) bool {
	return s.exists == other.exists &&
		s.size == other.size &&
		s.modified.Equal(other.modified) &&
		s.target == other.target &&
		s.err == other.err
}

// serveReloader re-reads the API key file and the TLS pair on SIGHUP and on the poll tick.
//
// The reloader owns no request-path state. A key reload calls server.SetAPIKeys, which publishes
// a complete new hash snapshot atomically; a TLS reload stores a complete tls.Certificate the
// listener's GetCertificate callback reads. A parse or read failure logs and leaves both
// previous values in place -- a bad file is an operator error at reload time, not a reason to
// stop serving with the configuration that already works.
type serveReloader struct {
	keyFile string
	tlsPair *tlsKeypair
	srv     *server.Server
	logf    func(format string, args ...any)

	mu       sync.Mutex
	keyStamp fileStamp

	certStamp   fileStamp
	tlsKeyStamp fileStamp
}

func newServeReloader(keyFile string, tlsPair *tlsKeypair, srv *server.Server,
	logf func(format string, args ...any)) *serveReloader {
	if logf == nil {
		logf = func(format string, args ...any) {
			fmt.Fprintf(os.Stderr, format+"\n", args...)
		}
	}
	r := &serveReloader{
		keyFile: keyFile,
		tlsPair: tlsPair,
		srv:     srv,
		logf:    logf,
	}
	if keyFile != "" {
		r.keyStamp = stampFile(keyFile)
	}
	if tlsPair != nil {
		r.certStamp = stampFile(tlsPair.certFile)
		r.tlsKeyStamp = stampFile(tlsPair.keyFile)
	}
	return r
}

// needsReload reports whether there is anything to poll. A server with no key file and no TLS
// pair has no reload work: SIGHUP is accepted but does nothing, and no ticker is started.
func (r *serveReloader) needsReload() bool {
	return r.keyFile != "" || r.tlsPair != nil
}

// Run polls until ctx is cancelled. The interval is fixed at 30 seconds in production; a test
// may shorten reloadPollIntervalNanos before constructing the command. An interval of zero
// disables polling while leaving SIGHUP working.
func (r *serveReloader) Run(ctx context.Context) {
	interval := time.Duration(reloadPollIntervalNanos.Load())
	if !r.needsReload() || interval <= 0 {
		return
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			r.reloadChanged("poll")
		}
	}
}

// Reload forces a re-read of both sources. SIGHUP uses this; it is also the test seam for a
// rotation that must not wait for the next tick.
func (r *serveReloader) Reload(reason string) {
	if !r.needsReload() {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reloadKeysLocked(true, reason)
	r.reloadTLSLocked(true, reason)
}

// reloadChanged re-reads only what changed since the last successful or attempted tick.
func (r *serveReloader) reloadChanged(reason string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reloadKeysLocked(false, reason)
	r.reloadTLSLocked(false, reason)
}

func (r *serveReloader) reloadKeysLocked(force bool, reason string) {
	if r.keyFile == "" {
		return
	}
	stamp := stampFile(r.keyFile)
	if !force && stamp.equal(r.keyStamp) {
		return
	}
	// Record the stamp even when the read fails. A missing or bad file stays broken until it
	// changes; without this every 30-second tick would log the same failure forever. SIGHUP
	// forces a retry, which is the documented way to retry without touching the file.
	r.keyStamp = stamp
	keys, err := readAPIKeyFile(r.keyFile)
	if err != nil {
		r.logf("reload: %s: keeping previous API keys: %v", reason, err)
		return
	}
	if err := r.srv.SetAPIKeys(keys); err != nil {
		r.logf("reload: %s: keeping previous API keys: %v", reason, err)
		return
	}
	r.logf("reload: %s: %d API key(s) loaded from %s", reason, len(keys), r.keyFile)
}

func (r *serveReloader) reloadTLSLocked(force bool, reason string) {
	if r.tlsPair == nil {
		return
	}
	certStamp := stampFile(r.tlsPair.certFile)
	keyStamp := stampFile(r.tlsPair.keyFile)
	if !force && certStamp.equal(r.certStamp) && keyStamp.equal(r.tlsKeyStamp) {
		return
	}
	// As with keys, record the observed state even on failure so a persistently bad pair does
	// not produce one log line every tick. SIGHUP retries it.
	r.certStamp = certStamp
	r.tlsKeyStamp = keyStamp
	if err := r.tlsPair.Reload(); err != nil {
		r.logf("reload: %s: keeping previous TLS certificate: %v", reason, err)
		return
	}
	r.logf("reload: %s: TLS certificate loaded from %s", reason, r.tlsPair.certFile)
}
