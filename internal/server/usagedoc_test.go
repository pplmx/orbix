package server

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestUsageDocStatesTheErrorShapesItPromises checks three claims docs/usage.md makes about the
// error envelope, each of which a client can branch on.
//
// The document says, in one paragraph each:
//
//   - a body this server will not expand answers 415 with code unsupported_encoding;
//   - a refused-for-capacity request answers 503 with type service_unavailable_error and **no**
//     code, and the absence is the signal to retry rather than to fix the request;
//   - only the 503 path is counted in orbix_requests_refused_pool_total, not the 400 for a
//     request that can never fit.
//
// None of the three was read by anything. `just check-guard` rewriting the code name in that
// paragraph left the whole suite green -- TestEveryErrorCodeIsDocumented checks the *set* of codes
// against doc.go, not what usage.md promises about their status or about the empty `code`.
//
// The first and third are checked against the code that decides them, not against a second copy
// of the same sentence: the 415 branch in writeDecodeError, and the two call sites that touch
// refusedPool. The middle one is checked by actually making a refusal and reading the envelope,
// because "no code" is a property of the writer, not of a constant.
func TestUsageDocStatesTheErrorShapesItPromises(t *testing.T) {
	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "usage.md"))
	if err != nil {
		t.Fatalf("reading docs/usage.md: %v", err)
	}
	text := string(doc)

	t.Run("the 415 sentence names the code the branch assigns", func(t *testing.T) {
		m := usageEncodingClaim.FindStringSubmatch(text)
		if m == nil {
			t.Fatalf("docs/usage.md no longer states the encoding refusal as \"`415` and " +
				"`code: <name>`\"; update this pattern or restore the sentence")
		}
		src, err := os.ReadFile("server.go")
		if err != nil {
			t.Fatalf("reading server.go: %v", err)
		}
		// The status and the code are set together in writeDecodeError's switch; require both to
		// appear in the same arm so a document naming a code some other path assigns fails.
		arm := encodingArm.FindStringSubmatch(string(src))
		if arm == nil {
			t.Fatalf("server.go no longer has the errUnsupportedEncoding arm this test reads; " +
				"its shape changed")
		}
		if m[1] != arm[1] {
			t.Errorf("docs/usage.md says a refused encoding answers code %q; writeDecodeError "+
				"assigns %q", m[1], arm[1])
		}
		// The arm sets the status through the constant rather than a literal, so the check is
		// that the constant is the one that means 415.
		if !strings.Contains(arm[0], "StatusUnsupportedMediaType") {
			t.Errorf("writeDecodeError's encoding arm no longer sets StatusUnsupportedMediaType, "+
				"which is the 415 the document promises: %q", arm[0])
		}
	})

	t.Run("a capacity refusal carries a type and no code", func(t *testing.T) {
		claim := usageNoCodeClaim.FindStringSubmatch(text)
		if claim == nil {
			t.Fatalf("docs/usage.md no longer states that a refused request answers 503 with " +
				"service_unavailable_error and no code; update this pattern or restore the sentence")
		}
		if claim[1] != errorTypeFor(http.StatusServiceUnavailable) {
			t.Errorf("docs/usage.md says a 503 carries type %q; errorTypeFor gives %q",
				claim[1], errorTypeFor(http.StatusServiceUnavailable))
		}

		// The envelope itself, from a real refusal rather than from the sentence.
		rec := httptest.NewRecorder()
		writeError(rec, http.StatusServiceUnavailable, "no capacity right now")
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("writeError with 503 wrote status %d", rec.Code)
		}
		body := rec.Body.String()
		if !strings.Contains(body, `"type":"`+claim[1]+`"`) {
			t.Errorf("the 503 envelope does not carry type %q: %s", claim[1], body)
		}
		if strings.Contains(body, `"code":`) && !strings.Contains(body, `"code":""`) {
			t.Errorf("the 503 envelope carries a non-empty code, but docs/usage.md tells clients "+
				"to read a missing code as \"capacity, not your fields\": %s", body)
		}
	})

	t.Run("only the pool refusal is counted", func(t *testing.T) {
		src, err := os.ReadFile("server.go")
		if err != nil {
			t.Fatalf("reading server.go: %v", err)
		}
		// Each increment has to sit under an ErrPoolExhausted test. The document's claim is that
		// the 400 for an impossible request is not counted; that 400 is written by the
		// StatusBadRequest arm beside this one, so an increment that moved out of the guard would
		// show up here as a site with no nearby errors.Is.
		sites := refusedPoolIncrement.FindAllStringIndex(string(src), -1)
		if len(sites) < 2 {
			t.Fatalf("found %d refusedPool increments; docs/usage.md describes two (the blocking "+
				"refusal and the one that arrives mid-stream), and this test reads both", len(sites))
		}
		for _, s := range sites {
			start := max(0, s[0]-600)
			if !strings.Contains(string(src[start:s[0]]), "errors.Is(") {
				// The one on the streaming path is guarded by the same errors.Is a few lines
				// above its comment block; anything further means the guard moved.
				t.Errorf("a refusedPool increment at byte %d has no errors.Is within the "+
					"preceding 600 bytes, so it may count a refusal docs/usage.md says is not "+
					"counted", s[0])
			}
		}
	})
}

// The three sentences this test reads, anchored on their own wording so a rewrite is reported as
// "update the pattern" rather than as a wrong value.
var (
	usageEncodingClaim = regexp.MustCompile("`415` and `code: ([a-z_]+)`")
	usageNoCodeClaim   = regexp.MustCompile(
		`answers 503 with \x60type: ([a-z_]+)\x60\s*\nand no \x60code\x60`)
	encodingArm = regexp.MustCompile(
		`(?s)errUnsupportedEncoding\):\s*\n\s*status = http\.StatusUnsupportedMediaType` +
			`\s*\n\s*code = "([a-z_]+)"`)
	refusedPoolIncrement = regexp.MustCompile(`refusedPool\.Add\(1\)`)
)

// TestErrorTypeForCoversEveryStatusItIsAsked keeps the classification honest for statuses the
// document does not mention.
//
// errorTypeFor's comment records that the two error writers disagreed about it once; this pins the
// mapping itself so a third caller cannot get a surprise.
func TestErrorTypeForCoversEveryStatusItIsAsked(t *testing.T) {
	for _, c := range []struct {
		status int
		want   string
	}{
		{http.StatusBadRequest, "invalid_request_error"},
		{http.StatusUnsupportedMediaType, "invalid_request_error"},
		{http.StatusRequestEntityTooLarge, "invalid_request_error"},
		{http.StatusServiceUnavailable, "service_unavailable_error"},
		{http.StatusInternalServerError, "server_error"},
	} {
		if got := errorTypeFor(c.status); got != c.want {
			t.Errorf("errorTypeFor(%d) = %q, want %q", c.status, got, c.want)
		}
	}
}

// TestDecodeErrorEncodingArmIsReachable measures the branch the document's 415 sentence describes.
//
// A claim about a status is only worth documenting if a request can produce it. This calls the
// writer that decides, rather than a copy of its table: the point is that the arm is reached, and
// the envelope it produces matches the sentence beside it.
func TestDecodeErrorEncodingArmIsReachable(t *testing.T) {
	rec := httptest.NewRecorder()
	writeDecodeError(rec, fmt.Errorf("decoding body: %w", errUnsupportedEncoding))

	if rec.Code != http.StatusUnsupportedMediaType {
		t.Errorf("a body refused for its Content-Encoding answered %d, want 415", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"code":"unsupported_encoding"`) {
		t.Errorf("the 415 envelope does not carry code unsupported_encoding: %s", body)
	}
	if !strings.Contains(body, `"type":"invalid_request_error"`) {
		t.Errorf("the 415 envelope should keep the request error type, since the caller can fix "+
			"it by resending uncompressed: %s", body)
	}
}
