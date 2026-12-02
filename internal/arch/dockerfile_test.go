package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestDockerfileAgreesWithTheServerItRuns holds the container's three load-bearing declarations to
// the code they describe.
//
// The Dockerfile is prose as far as the compiler is concerned: nothing fails here if it names a
// port the server does not listen on, probes an address nothing answers, or drops the USER line
// and runs as root. Each of those is a broken deployment rather than a broken test, which is why
// it is the kind of inconsistency that survives review -- and one of them is a privilege
// escalation, not an outage.
//
// The check is deliberately narrow. It compares the values that must agree, not the shape of the
// file: a rewritten Dockerfile with the same three promises passes, which is the point. What it
// cannot check is whether the HEALTHCHECK's timing is appropriate for a given checkpoint --
// that is a judgement, and docs/usage.md carries the measurement behind the current numbers.
func TestDockerfileAgreesWithTheServerItRuns(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "Dockerfile"))
	if err != nil {
		t.Fatalf("reading Dockerfile: %v", err)
	}
	df := string(raw)

	// 1. EXPOSE must name the port serve binds by default. A container that publishes a port the
	//    process does not listen on forwards nothing, and `-p 8080:8080` silently answers nothing.
	serveSrc, err := os.ReadFile(filepath.Join(root, "cmd", "orbix", "serve.go"))
	if err != nil {
		t.Fatalf("reading serve.go: %v", err)
	}
	addrDefault := regexp.MustCompile(`fs\.String\("addr",\s*":(\d+)"`).FindSubmatch(serveSrc)
	if addrDefault == nil {
		t.Fatalf("could not read the -addr default out of serve.go; if the flag moved, update this " +
			"check rather than leaving the Dockerfile unguarded")
	}
	defaultPort := string(addrDefault[1])

	exposed := regexp.MustCompile(`(?m)^EXPOSE\s+(\d+)`).FindSubmatch(raw)
	if exposed == nil {
		t.Fatalf("the Dockerfile no longer declares EXPOSE; this check cannot tell whether the " +
			"published port matches the server's")
	}
	if got := string(exposed[1]); got != defaultPort {
		t.Errorf("Dockerfile EXPOSEs %s and serve binds :%s by default; a container publishing one "+
			"and listening on the other forwards nothing", got, defaultPort)
	}

	// 2. The HEALTHCHECK must probe a loopback address on that port. Loopback is what keeps the
	//    probe out of the hands of http_proxy, which docs/usage.md records turning a healthy
	//    container into a restart loop.
	hc := regexp.MustCompile(`(?m)^HEALTHCHECK.*\n\s*CMD\s+\[(.*)\]`).FindStringSubmatch(df)
	if hc == nil {
		t.Fatalf("the Dockerfile no longer declares a HEALTHCHECK with an exec-form CMD; this " +
			"check cannot read the address it probes")
	}
	cmd := hc[1]
	if !strings.Contains(cmd, "healthcheck") {
		t.Errorf("the HEALTHCHECK does not run `healthcheck`: %s", cmd)
	}
	wantAddr := "http://127.0.0.1:" + defaultPort
	if !strings.Contains(cmd, wantAddr) {
		t.Errorf("the HEALTHCHECK probes something other than %s: %s\n"+
			"That address matters twice over: it is the port serve binds, and loopback is exempt "+
			"from http_proxy so the probe cannot be answered by a proxy.", wantAddr, cmd)
	}

	// 3. The image must not run as root. `scratch` has no /etc/passwd, so a name would resolve to
	//    nothing; the numeric uid is the only form that works, and its absence is an escalation.
	user := regexp.MustCompile(`(?m)^USER\s+(\S+)`).FindSubmatch(raw)
	if user == nil {
		t.Fatalf("the Dockerfile has no USER line, so the container runs as root on the host's " +
			"kernel while the binary needs no privileges at all")
	}
	u := string(user[1])
	if u == "root" || u == "0" || strings.HasPrefix(u, "0:") {
		t.Errorf("USER is %q: root inside a container is root on the host's kernel, and orbix "+
			"reads a checkpoint, holds a port above 1024 and writes nothing", u)
	}
	// A numeric uid is required here rather than preferred: scratch has no passwd file.
	uid := strings.SplitN(u, ":", 2)[0]
	if uid == "$UID" {
		// The ARG default is what actually lands in the image, so check that instead.
		arg := regexp.MustCompile(`(?m)^ARG\s+UID=(\d+)`).FindSubmatch(raw)
		if arg == nil {
			t.Fatalf("USER $UID is used but no numeric ARG UID default is declared, so the image " +
				"would have an empty USER and run as root")
		}
		uid = string(arg[1])
	}
	if n, convErr := strconv.Atoi(uid); convErr != nil {
		t.Errorf("USER resolves to %q, which is not numeric: scratch has no /etc/passwd, so a "+
			"name resolves to nothing and the process falls back to root's filesystem view", uid)
	} else if n < 1 {
		t.Errorf("USER resolves to uid %d, which is root", n)
	}
}
