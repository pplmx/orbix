//go:build windows

package main

import (
	"os"
	"syscall"
)

// reloadSignals omits SIGHUP because Windows does not define it. The 30-second poll still
// reloads a changed key file or TLS pair; there is no signal to force it early.
var reloadSignals = []os.Signal{syscall.SIGINT, syscall.SIGTERM}

func isReloadSignal(os.Signal) bool { return false }
