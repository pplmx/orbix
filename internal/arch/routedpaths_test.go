package arch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestReadmeEndpointsAreRouted checks that every path README advertises is registered on the mux.
//
// README says the server "implements /v1/chat/completions, /v1/completions, /v1/models plus
// /v1/models/{id} for models.retrieve, /healthz and /metrics". That is a promise to a reader who
// is about to point their OpenAI client at the binary, and nothing compared it with the routes.
//
// The comparison is deliberately one-directional, and both halves of that were measured with
// check-guard rather than assumed. Removing /healthz from the README leaves this green, which is
// correct: a route the README does not mention is an internal path, while an advertised path with
// no route answers 404 to exactly the reader who trusted the sentence. Changing /v1/models to
// /v1/modelfiles is RED.
//
// The brace form is normalised -- README writes {id} where the mux writes {model} -- because the
// promise is about the shape of the path, not the name of the parameter. That means renaming a
// parameter on either side also stays green, which is intended: the reader's request works either
// way.
func TestReadmeEndpointsAreRouted(t *testing.T) {
	root := repoRoot(t)

	src, err := os.ReadFile(filepath.Join(root, "internal", "server", "server.go"))
	if err != nil {
		t.Fatalf("reading server.go: %v", err)
	}
	// Two registrations shapes: the v1Routes table, which a loop registers, and the two literal
	// HandleFunc calls beside it. Scanning only HandleFunc text found just the latter two plus
	// the /v1/ fallback, which is how the first version reported three routes where there are six.
	routed := map[string]bool{}
	for _, m := range v1RoutePath.FindAllStringSubmatch(string(src), -1) {
		routed[normaliseRoute(m[1])] = true
	}
	for _, m := range muxRoute.FindAllStringSubmatch(string(src), -1) {
		if strings.HasSuffix(m[1], "/") {
			continue // the /v1/ fallback is a catch-all, not an endpoint a reader calls
		}
		routed[normaliseRoute(m[1])] = true
	}
	if len(routed) < 4 {
		t.Fatalf("found %d routed paths, too few to be the real mux: %v", len(routed), routed)
	}

	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("reading README.md: %v", err)
	}
	advertised := 0
	for _, m := range readmeEndpoint.FindAllStringSubmatch(string(readme), -1) {
		path := m[1]
		if path == "" {
			path = m[2]
		}
		if strings.Contains(path, ":") || strings.HasSuffix(path, "://") {
			continue // a host:port example rather than a route
		}
		advertised++
		if !routed[normaliseRoute(path)] {
			t.Errorf("README advertises %s, which server.go does not route; a client following "+
				"the README gets a 404 from the path the sentence names", path)
		}
	}
	if advertised < 4 {
		t.Fatalf("found %d advertised paths in README, too few to be reading the paragraph: "+
			"update this pattern or restore the sentence", advertised)
	}
}

// normaliseRoute strips a method prefix and collapses a path parameter to a single placeholder, so
// "/v1/models/{id}" and "GET /v1/models/{model}" compare equal.
func normaliseRoute(path string) string {
	path = strings.TrimSpace(path)
	path = strings.TrimPrefix(path, "GET ")
	path = strings.TrimPrefix(path, "POST ")
	segments := strings.Split(path, "/")
	for i, seg := range segments {
		if strings.HasPrefix(seg, "{") && strings.HasSuffix(seg, "}") {
			segments[i] = "{}"
		}
	}
	return strings.Join(segments, "/")
}

var (
	// muxRoute captures the path in a HandleFunc registration, with or without a method prefix.
	muxRoute = regexp.MustCompile(`HandleFunc\("((?:GET |POST )?/[^"]*)"`)
	// v1RoutePath captures a path from the v1Route literal table.
	v1RoutePath = regexp.MustCompile(`\{"(/v1/[^"]*)"`)
	// readmeEndpoint captures a route-shaped path in prose: /v1/... first, then the two bare ones.
	readmeEndpoint = regexp.MustCompile(
		"`?(/v1/[A-Za-z0-9/{}._-]+)`?|`?(/healthz|/metrics)`?")
)
