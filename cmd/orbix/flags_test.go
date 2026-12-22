package main

import (
	"math"
	"testing"
)

// TestSamplingFlagsAreSharedByRunAndChat guards the reason registerSamplingFlags exists.
//
// run and chat each registered --temp, --top-k and --top-p by hand, with wording that had to stay
// identical and validation that had to stay equivalent. Nothing failed while they agreed, which is
// exactly what makes hand-maintained duplication dangerous: the drift only shows up as a behaviour
// difference between two commands nobody thought to compare.
//
// The check is that one validation refuses the same values for both commands and that the message
// differs only by the prefix, which is the property the shared helper has to keep.
func TestSamplingFlagsAreSharedByRunAndChat(t *testing.T) {
	cases := []struct {
		name string
		set  func(*samplingFlags)
		want string
	}{
		{"negative temp", func(s *samplingFlags) { s.temp = -1 },
			"--temp must be a finite, non-negative number (0 means greedy)"},
		{"NaN temp", func(s *samplingFlags) { s.temp = math.NaN() },
			"--temp must be a finite, non-negative number (0 means greedy)"},
		{"infinite temp", func(s *samplingFlags) { s.temp = math.Inf(1) },
			"--temp must be a finite, non-negative number (0 means greedy)"},
		{"temp too large for float32", func(s *samplingFlags) { s.temp = 1e39 },
			"--temp must fit in float32 (at most 3.4028235e+38), got 1e+39 (0 means greedy)"},
		{"negative top-k", func(s *samplingFlags) { s.topK = -1 },
			"--top-k must not be negative (0 disables it)"},
		{"top-p above one", func(s *samplingFlags) { s.topP = 2 },
			"--top-p must be between 0 and 1 (0 disables it)"},
		{"NaN top-p", func(s *samplingFlags) { s.topP = math.NaN() },
			"--top-p must be between 0 and 1 (0 disables it)"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			for _, cmd := range []string{"run", "chat"} {
				var s samplingFlags
				c.set(&s)
				err := s.validate(cmd)
				if err == nil {
					t.Fatalf("%s accepted the value", cmd)
				}
				if want := cmd + ": " + c.want; err.Error() != want {
					t.Errorf("%s: err = %q, want %q", cmd, err, want)
				}
			}
		})
	}

	// A valid combination is accepted with either prefix, or the refusals above would be
	// satisfied by a function that rejected everything.
	for _, cmd := range []string{"run", "chat"} {
		if err := (samplingFlags{temp: 0.7, topK: 40, topP: 0.9}).validate(cmd); err != nil {
			t.Errorf("%s refused valid sampling settings: %v", cmd, err)
		}
		// Zero is meaningful for all three: greedy, cutoff off, cutoff off.
		if err := (samplingFlags{}).validate(cmd); err != nil {
			t.Errorf("%s refused the zero value: %v", cmd, err)
		}
	}
}

// TestRedactURLCredentialsMasksOnlyPasswords covers the value every URL-shaped flag error and
// banner prints. The request itself still receives the full userinfo (see the healthcheck and
// exporter tests); only the displayed form is masked, because the same logs are often collected
// and read more widely than the operator who typed the password.
func TestRedactURLCredentialsMasksOnlyPasswords(t *testing.T) {
	cases := []struct{ in, want string }{
		{"http://collector:4318", "http://collector:4318"},
		{"http://user@collector:4318", "http://user@collector:4318"},
		{"http://user:hunter2@collector:4318", "http://user:xxxxx@collector:4318"},
		{"https://user:p%40ss@collector:4318/otlp", "https://user:xxxxx@collector:4318/otlp"},
		// A value url.Parse refuses still must not echo its password.
		{"http://user:hunter2@bad host:4318", "http://user:xxxxx@bad host:4318"},
		// An '@' after a path, query or fragment delimiter is not userinfo.
		{"http://collector:4318/otlp@x", "http://collector:4318/otlp@x"},
		{"not-a-url", "not-a-url"},
		// A scheme-less user:password@host parses as an opaque URL with no User field, so it
		// used to be returned verbatim; healthcheck --addr and serve --otlp-endpoint echo it.
		{"user:hunter2@collector:4318", "user:xxxxx@collector:4318"},
		// A list is not a URL at all; only its first '@' was masked before, leaving later
		// entries' passwords in the error message.
		{"http://u:pw1@h:1,http://u:pw2@h:2", "http://u:xxxxx@h:1,http://u:xxxxx@h:2"},
		{"http://u:pw1@h:1 http://u:pw2@h:2", "http://u:xxxxx@h:1 http://u:xxxxx@h:2"},
		// An '@' before a path delimiter still belongs to userinfo, and the last '@' is the
		// authority separator.
		{"://user:hunter2@host", "://user:xxxxx@host"},
		{"http://user:p@ss@host:8080", "http://user:xxxxx@host:8080"},
		// A separator inside the password is not a list boundary: it splits only when the next
		// token looks like another entry. These were masked before the list handling and were
		// briefly echoed verbatim after it.
		{"http://user:pass word@host:8080", "http://user:xxxxx@host:8080"},
		{"user:pass word@host:8080", "user:xxxxx@host:8080"},
		{"http://user:pa,ss@host:8080", "http://user:xxxxx@host:8080"},
		{"http://u:p@h:1,other", "http://u:xxxxx@h:1,other"},
		// A space inside one password followed by a second real entry: both passwords masked.
		{"http://user:pass word@host:8080 http://u:p2@h:2", "http://user:xxxxx@host:8080 http://u:xxxxx@h:2"},
		{"user:pass word@host:8080 http://u:p2@h:2", "user:xxxxx@host:8080 http://u:xxxxx@h:2"},
		// A colon inside a password belongs to the password, not to the userinfo separator.
		{"http://user:pa:ss@host:8080", "http://user:xxxxx@host:8080"},
		// A password carrying a URL delimiter makes url.Parse refuse the value, so the '@'
		// lands after the first '/', '?' or '#'. The hand mask now lines the '@' up with the
		// userinfo colon instead of giving up at the delimiter; a numeric colon before the
		// delimiter is a host:port whose '@' belongs to the path, so it stays untouched.
		{"http://user:p#ss@host:8080", "http://user:xxxxx@host:8080"},
		{"http://user:p/ss@host:8080", "http://user:xxxxx@host:8080"},
		{"http://user:p?ss@host:8080", "http://user:xxxxx@host:8080"},
		{"http://user:p#ss@host:8080?q=1", "http://user:xxxxx@host:8080?q=1"},
		{"http://collector:4318/otlp@x", "http://collector:4318/otlp@x"},
		{"http://host/path?x=a@b", "http://host/path?x=a@b"},
	}
	for _, c := range cases {
		if got := redactURLCredentials(c.in); got != c.want {
			t.Errorf("redactURLCredentials(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}
