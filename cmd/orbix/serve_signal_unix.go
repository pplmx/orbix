//go:build !windows

package main

import (
	"os"
	"syscall"
)

// reloadSignals is what serve subscribes to. SIGHUP exists on the Unix targets and is the
// operator's "re-read the files" request; Windows has no SIGHUP, so that file omits it.
var reloadSignals = []os.Signal{syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP}

func isReloadSignal(sig os.Signal) bool { return sig == syscall.SIGHUP }
