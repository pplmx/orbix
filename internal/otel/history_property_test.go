package otel

// Property tests that generalise eight historical behavior fixes in this package.
//
// Each of the fixes had a regression test built around one representative input. These
// tests state the rule behind the fix over a small but exhaustive domain instead, so a
// parameter moved to the wrong slot, or a second call with a different value, fails:
//
//	Regression: 621b2a7 trace and span ids are lowercase hex of the OTLP/JSON lengths
//	Regression: 3a71788 a child span either inherits a non-zero trace or is refused
//	Regression: f59447b a parent link names a span in the same request, or is absent
//	Regression: 90347bf a span's status describes the last Finish, and a message never
//	                   accompanies an OK status
//	Regression: 6a0f771 resource attributes and span attributes are different levels
//	Regression: 1d57131 a string[] attribute is an array, in order, with no scalar branch
//	Regression: a1bff8d normalization keeps the trace path exactly once, wherever it was
//	Regression: f59447b a rejected-span count in a 2xx is added exactly once
//	Regression: 04a8e7f Close is bounded by its budget and counts what the budget lost
//
// The domains are enumerated rather than random: the package has no entropy of its own
// and a deterministic sweep makes a failure reproducible.

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"
)

// propTraceID is a deterministic non-zero trace id. Seed 0 is the zero id, which callers
// that need a valid id must not use.
func propTraceID(seed int) TraceID {
	var id TraceID
	if seed == 0 {
		return id
	}
	for i := range id {
		id[i] = byte(seed*53 + i*37 + 1)
	}
	return id
}

// propSpanID is a deterministic non-zero span id; seed 0 is the zero id.
func propSpanID(seed int) SpanID {
	var id SpanID
	if seed == 0 {
		return id
	}
	for i := range id {
		id[i] = byte(seed*91 + i*29 + 7)
	}
	return id
}

// propHexBytes asserts an id on the wire is lowercase hex of the expected length and
// returns its bytes, or nil after reporting. Hex is what OTLP/JSON requires; proto3's
// standard mapping would put these bytes fields in base64.
func propHexBytes(t *testing.T, field, s string, wantLen int) []byte {
	t.Helper()
	if len(s) != wantLen {
		t.Errorf("%s = %q has %d characters, want %d", field, s, len(s), wantLen)
		return nil
	}
	if s != strings.ToLower(s) {
		t.Errorf("%s = %q is not lowercase hex", field, s)
	}
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Errorf("%s = %q is not hex: %v", field, s, err)
		return nil
	}
	return b
}

// TestExportedSpanTreeIdsAreHexAndParentsResolve pins the wire shape of a whole tree: every
// id is the lowercase hex of the bytes it was built from, and every parent link names a span
// that is in the same request.
//
// Regression: 621b2a7 trace and span ids went out as base64, which a collector reading the
// spec's hex form cannot parse. Regression: f59447b added the parent link to the wire and
// nothing checked what a child looked like; the earlier tests asserted the Span struct and a
// root's field names only.
func TestExportedSpanTreeIdsAreHexAndParentsResolve(t *testing.T) {
	base := time.Unix(1700000000, 0)
	for seed := 1; seed <= 3; seed++ {
		traceID := propTraceID(seed)
		rootID := propSpanID(seed)
		tr := NewTracer(StringAttr("service.name", "orbix"))
		root := Span{
			TraceID: traceID, SpanID: rootID, Name: "root", Kind: 2,
			Start: base, End: base.Add(time.Millisecond),
		}.Finish(nil)

		// wantParent maps each span's id to the parent the tree gives it. Width grows with
		// the seed so more than one shape is encoded.
		wantParent := map[SpanID]SpanID{rootID: {}}
		spans := []Span{root}
		for c := range 2 + seed {
			child, ok := tr.StartChild(root, fmt.Sprintf("child-%d", c), 1)
			if !ok {
				t.Fatalf("seed %d: StartChild(%q) refused a valid parent", seed, child.Name)
			}
			child = child.Finish(nil)
			spans = append(spans, child)
			wantParent[child.SpanID] = rootID
			if c == 0 {
				grand, ok := tr.StartChild(child, "grandchild", 1)
				if !ok {
					t.Fatalf("seed %d: StartChild refused a valid child as parent", seed)
				}
				grand = grand.Finish(nil)
				spans = append(spans, grand)
				wantParent[grand.SpanID] = child.SpanID
			}
		}
		// A caller-assembled child: a real trace id, no parent span id. The wire form must
		// omit the link rather than write sixteen zeroes, which would name a span no
		// collector has.
		hand, ok := tr.StartChild(Span{TraceID: traceID}, "hand-assembled", 1)
		if !ok {
			t.Fatalf("seed %d: StartChild refused a parent that has a trace id", seed)
		}
		hand = hand.Finish(nil)
		spans = append(spans, hand)
		wantParent[hand.SpanID] = SpanID{}

		body, err := Encode(tr.Resource(), spans)
		if err != nil {
			t.Fatalf("seed %d: Encode: %v", seed, err)
		}
		req := unmarshalRequest(t, body)
		wire := req.ResourceSpans[0].ScopeSpans[0].Spans
		if len(wire) != len(spans) {
			t.Fatalf("seed %d: encoded %d spans, want %d: %s", seed, len(wire), len(spans), body)
		}

		known := make(map[string]bool, len(wire))
		for _, w := range wire {
			known[w.SpanID] = true
		}
		for _, w := range wire {
			// The trace id must decode back to the bytes the tree was built with. A hex
			// string of the right length that encodes different bytes would still be
			// "valid hex" and still be wrong.
			if b := propHexBytes(t, "traceId", w.TraceID, len(traceID)*2); b != nil {
				var got TraceID
				copy(got[:], b)
				if got != traceID {
					t.Errorf("seed %d: span %q traceId decodes to %s, want %s",
						seed, w.Name, got.Hex(), traceID.Hex())
				}
			}
			var sid SpanID
			if b := propHexBytes(t, "spanId", w.SpanID, len(sid)*2); b != nil {
				copy(sid[:], b)
			}
			parent, inTree := wantParent[sid]
			if !inTree {
				t.Errorf("seed %d: span %q has spanId %q, which the tree never built",
					seed, w.Name, w.SpanID)
				continue
			}
			if parent == (SpanID{}) {
				if w.ParentSpanID != "" {
					t.Errorf("seed %d: span %q has no parent but carries parentSpanId %q",
						seed, w.Name, w.ParentSpanID)
				}
				continue
			}
			if b := propHexBytes(t, "parentSpanId", w.ParentSpanID, len(sid)*2); b != nil {
				var got SpanID
				copy(got[:], b)
				if got != parent {
					t.Errorf("seed %d: span %q parentSpanId decodes to %s, want %s",
						seed, w.Name, got.Hex(), parent.Hex())
				}
			}
			if !known[w.ParentSpanID] {
				t.Errorf("seed %d: span %q parentSpanId %q names no span in the request: %s",
					seed, w.Name, w.ParentSpanID, body)
			}
		}
	}
}

// TestChildSpansEitherInheritAValidTraceOrAreRefused generalises the zero-parent guard.
//
// Regression: 3a71788 StartChild copied a zero parent TraceID and returned ok with trace id
// 00000000000000000000000000000000. The rule is one-sided on purpose: only the trace id
// decides, because a zero parent SpanID is what a caller assembling a span by hand has and
// the child still belongs to a real trace.
func TestChildSpansEitherInheritAValidTraceOrAreRefused(t *testing.T) {
	parents := []struct {
		name string
		span Span
	}{
		{"zero span", Span{}},
		{"trace id only", Span{TraceID: propTraceID(1)}},
		{"zero trace, real span id", Span{SpanID: propSpanID(2)}},
		{"complete", Span{TraceID: propTraceID(3), SpanID: propSpanID(4)}},
		{"complete, other id", Span{TraceID: propTraceID(5), SpanID: propSpanID(6)}},
	}
	for _, p := range parents {
		t.Run(p.name, func(t *testing.T) {
			tr := NewTracer()
			child, ok := tr.StartChild(p.span, "child", 3)
			if p.span.TraceID == (TraceID{}) {
				if ok {
					t.Errorf("StartChild accepted a zero trace id and returned trace id %s",
						child.TraceID.Hex())
				}
				if child.TraceID.IsValid() || child.SpanID.IsValid() || child.Name != "" {
					t.Errorf("a refused child is not the zero span: %+v", child)
				}
				if got := tr.Dropped(); got != 1 {
					t.Errorf("Dropped() = %d after one refused child, want 1", got)
				}
				return
			}

			if !ok {
				t.Fatalf("StartChild refused a parent with trace id %s", p.span.TraceID.Hex())
			}
			if got := tr.Dropped(); got != 0 {
				t.Errorf("Dropped() = %d after an accepted child, want 0", got)
			}
			if child.TraceID != p.span.TraceID {
				t.Errorf("child trace id = %s, want the parent's %s",
					child.TraceID.Hex(), p.span.TraceID.Hex())
			}
			if !child.SpanID.IsValid() {
				t.Errorf("child span id = %s, which OTLP reads as invalid", child.SpanID.Hex())
			}
			if child.ParentID != p.span.SpanID {
				t.Errorf("child parent id = %s, want the parent's span id %s",
					child.ParentID.Hex(), p.span.SpanID.Hex())
			}
			if child.Start.IsZero() {
				t.Error("child has no start time")
			}

			// A chain keeps the same trace and points each level at the one above it.
			grand, ok := tr.StartChild(child, "grandchild", 1)
			if !ok {
				t.Fatal("StartChild refused a child span as a parent")
			}
			if grand.TraceID != p.span.TraceID {
				t.Errorf("grandchild trace id = %s, want %s",
					grand.TraceID.Hex(), p.span.TraceID.Hex())
			}
			if grand.ParentID != child.SpanID {
				t.Errorf("grandchild parent id = %s, want the child's span id %s",
					grand.ParentID.Hex(), child.SpanID.Hex())
			}

			body, err := Encode(tr.Resource(), []Span{child.Finish(nil), grand.Finish(nil)})
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			req := unmarshalRequest(t, body)
			byName := map[string]spanIn{}
			for _, si := range req.ResourceSpans[0].ScopeSpans[0].Spans {
				byName[si.Name] = si
			}
			wireChild, okChild := byName["child"]
			wireGrand, okGrand := byName["grandchild"]
			if !okChild || !okGrand {
				t.Fatalf("encoded spans are %v, want child and grandchild: %s", byName, body)
			}
			// The parent that has no span id must produce an absent link, not a hex zero:
			// a zero span id is not a span any collector can join to.
			wantChildParent := ""
			if p.span.SpanID.IsValid() {
				wantChildParent = p.span.SpanID.Hex()
			}
			if wireChild.ParentSpanID != wantChildParent {
				t.Errorf("child parentSpanId on the wire = %q, want %q",
					wireChild.ParentSpanID, wantChildParent)
			}
			if wireGrand.ParentSpanID != child.SpanID.Hex() {
				t.Errorf("grandchild parentSpanId on the wire = %q, want %q",
					wireGrand.ParentSpanID, child.SpanID.Hex())
			}
			if b := propHexBytes(t, "child traceId", wireChild.TraceID, len(p.span.TraceID)*2); b != nil {
				var got TraceID
				copy(got[:], b)
				if got != p.span.TraceID {
					t.Errorf("child traceId decodes to %s, want %s", got.Hex(), p.span.TraceID.Hex())
				}
			}
		})
	}
}

// TestFinishLastOutcomeDecidesStatusAndMessage generalises clearing the status message.
//
// Regression: 90347bf Finish(err) then Finish(nil) produced status 1 with the error message
// still attached, which encodes as an OK status carrying a message -- a pairing OTLP reserves
// for failure. Finish takes a value receiver and returns a new span, so the rule is that the
// last call describes the outcome: success has no message, an error has exactly its text.
func TestFinishLastOutcomeDecidesStatusAndMessage(t *testing.T) {
	outcomes := []error{
		nil,
		errors.New("boom"),
		errors.New("quota exceeded: 3 spans"),
		errors.New(""),
		errors.New("模型不可用"),
		errors.New("line\nbreak"),
	}
	tr := NewTracer()
	base := time.Unix(1700000000, 0)
	for i, first := range outcomes {
		for j, last := range outcomes {
			name := fmt.Sprintf("%v-then-%v", first, last)
			t.Run(name, func(t *testing.T) {
				span := Span{
					TraceID: propTraceID(1), SpanID: propSpanID(i*len(outcomes) + j + 1),
					Name: "request", Kind: 2, Start: base, End: base.Add(time.Millisecond),
				}
				got := span.Finish(first).Finish(last)

				wantStatus, wantMessage := 1, ""
				if last != nil {
					wantStatus, wantMessage = 2, last.Error()
				}
				if got.Status != wantStatus {
					t.Errorf("status after Finish(%v) = %d, want %d", last, got.Status, wantStatus)
				}
				if got.StatusMessage != wantMessage {
					t.Errorf("status message after Finish(%v) = %q, want %q",
						last, got.StatusMessage, wantMessage)
				}
				if got.End.IsZero() || got.End.Before(span.Start) {
					t.Errorf("Finish left End at %v, before the start %v", got.End, span.Start)
				}

				body, err := Encode(tr.Resource(), []Span{got})
				if err != nil {
					t.Fatalf("Encode: %v", err)
				}
				si := unmarshalRequest(t, body).ResourceSpans[0].ScopeSpans[0].Spans[0]
				if si.Status == nil {
					t.Fatalf("status is absent from the wire body: %s", body)
				}
				if si.Status.Code != wantStatus {
					t.Errorf("wire status code = %d, want %d: %s", si.Status.Code, wantStatus, body)
				}
				if si.Status.Message != wantMessage {
					t.Errorf("wire status message = %q, want %q: %s",
						si.Status.Message, wantMessage, body)
				}
				// A message from the earlier outcome must not survive the later success:
				// that is the exact shape of the defect, and the encoded body is where a
				// backend would read it.
				if last == nil && first != nil && first.Error() != "" &&
					strings.Contains(string(body), first.Error()) {
					t.Errorf("a successful span still carries the earlier error %q: %s",
						first, body)
				}
			})
		}
	}
}

// propAttrMap renders one attribute as "type:value", so a value moved to the wrong key or the
// wrong type is a difference rather than a coincidence.
func propAttrMap(t *testing.T, attrs []keyValue) map[string]string {
	t.Helper()
	out := make(map[string]string, len(attrs))
	for _, a := range attrs {
		v := a.Value
		set := 0
		for _, nonNil := range []bool{
			v.StringValue != nil, v.IntValue != nil, v.BoolValue != nil, v.ArrayValue != nil,
		} {
			if nonNil {
				set++
			}
		}
		if set != 1 {
			t.Errorf("attribute %q has %d value branches set, want exactly 1: %+v", a.Key, set, v)
			continue
		}
		switch {
		case v.StringValue != nil:
			out[a.Key] = "string:" + *v.StringValue
		case v.IntValue != nil:
			out[a.Key] = "int:" + *v.IntValue
		case v.BoolValue != nil:
			out[a.Key] = fmt.Sprintf("bool:%t", *v.BoolValue)
		default:
			var vals []string
			for _, e := range v.ArrayValue.Values {
				if e.StringValue == nil {
					t.Errorf("attribute %q has a non-string array element: %+v", a.Key, e)
					continue
				}
				vals = append(vals, *e.StringValue)
			}
			out[a.Key] = "array:[" + strings.Join(vals, ",") + "]"
		}
	}
	return out
}

// TestResourceAndSpanAttributesAreDifferentLevels generalises keeping span attributes off the
// resource.
//
// Regression: 6a0f771 the exporter's resource carried gen_ai.request.model, a span-level
// attribute, which tells a collector every span this process ever produced was made to that
// model. The process-level fix is in cmd/orbix (covered by
// TestOTelResourceHasNoSpanAttributes there); this pins the encoding boundary the rule
// relies on: a resource attribute appears only in resource, a span attribute only on its
// own span, whatever the names are.
func TestResourceAndSpanAttributesAreDifferentLevels(t *testing.T) {
	resource := []Attribute{
		StringAttr("service.name", "orbix"),
		StringAttr("service.version", "v1.2.3"),
		StringAttr("orbix.model", "tiny"),
	}
	spans := []Span{
		{
			TraceID: propTraceID(1), SpanID: propSpanID(1), Name: "request-0",
			Start: time.Unix(1700000000, 0), End: time.Unix(1700000000, 1),
			Attributes: []Attribute{
				StringAttr("gen_ai.request.model", "tiny"),
				IntAttr("gen_ai.usage.input_tokens", 11),
				IntAttr("gen_ai.usage.output_tokens", 7),
				BoolAttr("gen_ai.request.stream", true),
				StringsAttr("gen_ai.response.finish_reasons", "stop", "length"),
			},
		},
		{
			TraceID: propTraceID(2), SpanID: propSpanID(2), Name: "request-1",
			Start: time.Unix(1700000002, 0), End: time.Unix(1700000002, 3),
			Attributes: []Attribute{
				StringAttr("gen_ai.request.model", "other-model"),
				IntAttr("gen_ai.usage.output_tokens", 13),
				StringsAttr("gen_ai.response.finish_reasons", "stop"),
			},
		},
	}
	body, err := Encode(resource, spans)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	req := unmarshalRequest(t, body)
	if len(req.ResourceSpans) != 1 {
		t.Fatalf("%d resourceSpans, want 1: %s", len(req.ResourceSpans), body)
	}
	rs := req.ResourceSpans[0]
	if rs.Resource == nil {
		t.Fatalf("the request has no resource: %s", body)
	}
	resourceLevel := propAttrMap(t, rs.Resource.Attributes)
	wantResource := map[string]string{
		"service.name":    "string:orbix",
		"service.version": "string:v1.2.3",
		"orbix.model":     "string:tiny",
	}
	if len(resourceLevel) != len(wantResource) {
		t.Errorf("resource has %v, want %v", resourceLevel, wantResource)
	}
	for key, want := range wantResource {
		if got := resourceLevel[key]; got != want {
			t.Errorf("resource attribute %q = %q, want %q", key, got, want)
		}
	}

	wire := rs.ScopeSpans[0].Spans
	if len(wire) != len(spans) {
		t.Fatalf("%d spans on the wire, want %d", len(wire), len(spans))
	}
	for i, si := range wire {
		spanLevel := propAttrMap(t, si.Attributes)
		wantSpan := propAttrMap(t, encodeAttrs(spans[i].Attributes))
		if len(spanLevel) != len(wantSpan) {
			t.Errorf("span %q has attributes %v, want %v", si.Name, spanLevel, wantSpan)
		}
		for key, want := range wantSpan {
			if got := spanLevel[key]; got != want {
				t.Errorf("span %q attribute %q = %q, want %q", si.Name, key, got, want)
			}
			if _, leaked := resourceLevel[key]; leaked {
				t.Errorf("span attribute %q also appears on the resource, which describes the "+
					"process rather than one operation", key)
			}
		}
		for key := range resourceLevel {
			if _, leaked := spanLevel[key]; leaked {
				t.Errorf("resource attribute %q also appears on span %q", key, si.Name)
			}
		}
		// The regression's own key: a gen_ai.* attribute must never be on the resource.
		for _, key := range []string{"gen_ai.request.model", "gen_ai.usage.output_tokens",
			"gen_ai.response.finish_reasons"} {
			if _, onResource := resourceLevel[key]; onResource {
				t.Errorf("span attribute %q is on the resource", key)
			}
		}
	}
}

// TestStringArrayAttributesPreserveEveryElement generalises the finish_reasons shape.
//
// Regression: 1d57131 the encoder could not represent an array at all, and the attribute was
// emitted as a scalar under the singular name. A convention attribute typed string[] has to
// be an arrayValue with one stringValue per element, in order, and must not also set a scalar
// branch -- a union with two fields set is what a strict collector rejects.
func TestStringArrayAttributesPreserveEveryElement(t *testing.T) {
	spans := []struct {
		name   string
		key    string
		values []string
	}{
		{"one reason", "gen_ai.response.finish_reasons", []string{"stop"}},
		{"two reasons", "gen_ai.response.finish_reasons", []string{"length", "stop"}},
		{"three reasons", "gen_ai.response.finish_reasons", []string{"stop", "tool_calls", "length"}},
		{"other key, empty middle", "orbix.choices", []string{"alpha", "", "gamma", "delta"}},
	}
	tr := NewTracer()
	for i, c := range spans {
		t.Run(c.name, func(t *testing.T) {
			span := Span{
				TraceID: propTraceID(1), SpanID: propSpanID(i + 1), Name: c.name,
				Start: time.Unix(1700000000, 0), End: time.Unix(1700000000, 1),
				Attributes: []Attribute{StringsAttr(c.key, c.values...)},
			}
			body, err := Encode(tr.Resource(), []Span{span})
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			req := unmarshalRequest(t, body)
			attrs := req.ResourceSpans[0].ScopeSpans[0].Spans[0].Attributes
			if len(attrs) != 1 {
				t.Fatalf("%d attributes on the wire, want 1: %s", len(attrs), body)
			}
			a := attrs[0]
			if a.Key != c.key {
				t.Errorf("attribute key = %q, want %q", a.Key, c.key)
			}
			if a.Value.StringValue != nil || a.Value.IntValue != nil || a.Value.BoolValue != nil {
				t.Errorf("%q also set a scalar branch: %+v", c.key, a.Value)
			}
			if a.Value.ArrayValue == nil {
				t.Fatalf("%q is not an array: %+v", c.key, a.Value)
			}
			got := a.Value.ArrayValue.Values
			if len(got) != len(c.values) {
				t.Fatalf("%q has %d array elements, want %d: %s", c.key, len(got), len(c.values), body)
			}
			for j, want := range c.values {
				if got[j].StringValue == nil {
					t.Errorf("%q[%d] is not a string: %+v", c.key, j, got[j])
					continue
				}
				if v := *got[j].StringValue; v != want {
					t.Errorf("%q[%d] = %q, want %q", c.key, j, v, want)
				}
				if got[j].IntValue != nil || got[j].BoolValue != nil || got[j].ArrayValue != nil {
					t.Errorf("%q[%d] has a second value branch set: %+v", c.key, j, got[j])
				}
			}
		})
	}
}

// TestEndpointNormalizationKeepsExactlyOneTracePath sweeps endpoint spellings.
//
// Regression: a1bff8d path stripping ran before the trailing-slash trim, so
// "http://host:4318/v1/traces/" became "http://host:4318/v1/traces" and the caller appended
// the path again -- every span to /v1/traces/v1/traces, a 404 the exporter reports only as a
// dropped batch. The property is about the URL a collector receives, not about the strings:
// the path must appear exactly once and a mounted prefix must survive.
func TestEndpointNormalizationKeepsExactlyOneTracePath(t *testing.T) {
	schemes := []string{"http", "https"}
	hosts := []string{"host:4318", "127.0.0.1:4319"}
	prefixes := []string{"", "/otlp", "/otlp/", "/collector/otlp"}
	for _, scheme := range schemes {
		for _, host := range hosts {
			for _, prefix := range prefixes {
				wantPrefix := strings.TrimRight(prefix, "/")
				for _, withPath := range []bool{false, true} {
					for trailing := range 3 {
						in := scheme + "://" + host + prefix
						if withPath {
							in += tracesPath
						}
						in += strings.Repeat("/", trailing)

						got := normalizeEndpoint(in)
						wantEndpoint := scheme + "://" + host + wantPrefix
						if got != wantEndpoint {
							t.Errorf("normalizeEndpoint(%q) = %q, want %q", in, got, wantEndpoint)
						}
						// The URL the exporter actually posts to.
						full := got + tracesPath
						u, err := url.Parse(full)
						if err != nil {
							t.Errorf("normalizeEndpoint(%q) produced an unparseable URL %q: %v",
								in, full, err)
							continue
						}
						if want := wantPrefix + tracesPath; u.Path != want {
							t.Errorf("normalizeEndpoint(%q) posts to path %q, want %q (URL %q)",
								in, u.Path, want, full)
						}
						if count := strings.Count(u.Path, tracesPath); count != 1 {
							t.Errorf("normalizeEndpoint(%q) posts to %q, which has the path %d times",
								in, u.Path, count)
						}
						// Normalizing something already normalized must not move it: the
						// exporter is allowed to construct the endpoint once, but a second
						// pass must not strip a path that is genuinely part of a prefix.
						if again := normalizeEndpoint(got); again != got {
							t.Errorf("normalizeEndpoint is not idempotent: %q -> %q -> %q",
								in, got, again)
						}
					}
				}
			}
		}
	}

	// The bare path is the length where stripping it and leaving it differ; it is its own
	// spelling of "localhost, default port" and must still yield exactly one path.
	for _, in := range []string{tracesPath, tracesPath + "/", tracesPath + "//"} {
		if got := normalizeEndpoint(in); got != "" {
			t.Errorf("normalizeEndpoint(%q) = %q, want the empty endpoint", in, got)
		}
		if got := normalizeEndpoint(in) + tracesPath; got != tracesPath {
			t.Errorf("normalizeEndpoint(%q) + path = %q, want %q", in, got, tracesPath)
		}
	}
}

// TestCollectorRejectedCountsAreAddedExactlyOnce sweeps acknowledgement bodies.
//
// Regression: f59447b the exporter did not read a 2xx body at all, so spans a collector
// rejected inside a 200 vanished with Dropped() at zero. The rule: a positive rejectedSpans
// is added to the counter exactly once per response, in either the proto3 string form or a
// number form; zero, absent, negative and unreadable counts add nothing and are not export
// failures, because the spans were sent.
func TestCollectorRejectedCountsAreAddedExactlyOnce(t *testing.T) {
	cases := []struct {
		name string
		ack  string
		want int
	}{
		{"string form 1", `{"partialSuccess":{"rejectedSpans":"1"}}`, 1},
		{"number form 3", `{"partialSuccess":{"rejectedSpans":3}}`, 3},
		{"string form 9 with message", `{"partialSuccess":{"rejectedSpans":"9","errorMessage":"quota exceeded"}}`, 9},
		{"number form 21", `{"partialSuccess":{"rejectedSpans":21}}`, 21},
		{"explicit zero", `{"partialSuccess":{"rejectedSpans":"0"}}`, 0},
		{"clean partialSuccess", `{"partialSuccess":{}}`, 0},
		{"no partialSuccess", `{}`, 0},
		{"empty body", ``, 0},
		{"unreadable acknowledgement", `not json`, 0},
		{"non-numeric count", `{"partialSuccess":{"rejectedSpans":"lots"}}`, 0},
		{"object where a count belongs", `{"partialSuccess":{"rejectedSpans":{"n":1}}}`, 0},
		{"negative count", `{"partialSuccess":{"rejectedSpans":"-3"}}`, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, c.ack)
			}))
			defer srv.Close()

			exp, err := NewExporter(ExporterOptions{Endpoint: srv.URL, Interval: time.Hour})
			if err != nil {
				t.Fatalf("NewExporter: %v", err)
			}
			defer func() { _ = exp.Close() }()

			before := exp.Dropped()
			// send, not Flush: send is the function that reads the acknowledgement, and a
			// Record followed by an immediate Flush races the queue's own guarantee.
			if err := exp.send(context.Background(), []Span{testSpan(t, "chat")}); err != nil {
				t.Fatalf("a 2xx acknowledgement was reported as an export failure: %v", err)
			}
			after := exp.Dropped()
			if got := after - before; got != c.want {
				t.Errorf("Dropped moved by %d after %q, want %d", got, c.ack, c.want)
			}
			if after < before {
				t.Errorf("Dropped went down from %d to %d; the counter must only grow",
					before, after)
			}

			// A second response must add its own figure again; a counter that only ever
			// records the last acknowledgement would pass the first check and lose the sum.
			if err := exp.send(context.Background(), []Span{testSpan(t, "chat")}); err != nil {
				t.Fatalf("second send: %v", err)
			}
			if got, want := exp.Dropped()-after, c.want; got != want {
				t.Errorf("second acknowledgement moved Dropped by %d, want %d", got, want)
			}
			if got, want := exp.Dropped()-before, 2*c.want; got != want {
				t.Errorf("Dropped moved by %d across two identical acknowledgements, want %d",
					got, want)
			}
		})
	}
}

// TestCloseBudgetBoundsShutdownAndCountsTheLoss sweeps budgets and queue depths.
//
// Regression: 04a8e7f Close flushed on context.Background() and its sender goroutine's ticker
// flush was equally unbounded, so a collector that accepts and never answers held shutdown
// for one client timeout per batch -- and the spans still queued at the budget were neither
// sent nor counted. The rule: Close returns within its budget, whatever the number of queued
// spans or batches, and every span still queued is counted as dropped exactly once.
func TestCloseBudgetBoundsShutdownAndCountsTheLoss(t *testing.T) {
	hungServer := func(t *testing.T) *httptest.Server {
		t.Helper()
		block := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			<-block
		}))
		t.Cleanup(func() {
			close(block)
			srv.Close()
		})
		return srv
	}

	cases := []struct {
		name     string
		budget   time.Duration
		queued   int
		maxBatch int
	}{
		{"one span", 20 * time.Millisecond, 1, 2},
		{"three spans in two batches", 35 * time.Millisecond, 3, 2},
		{"two spans in the default batch", 25 * time.Millisecond, 2, 512},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv := hungServer(t)
			exp, err := NewExporter(ExporterOptions{
				Endpoint:    srv.URL,
				Interval:    time.Hour, // no ticker flush: this measures Close's own budget
				MaxBatch:    c.maxBatch,
				MaxQueue:    100,
				Client:      &http.Client{Timeout: 2 * time.Second},
				CloseBudget: c.budget,
			})
			if err != nil {
				t.Fatalf("NewExporter: %v", err)
			}
			defer func() { _ = exp.Close() }()
			for range c.queued {
				exp.Record(testSpan(t, "chat"))
			}

			start := time.Now()
			err = exp.Close()
			elapsed := time.Since(start)

			// The client timeout is two seconds, so an unbounded flush is at least that per
			// batch. One second of slack over the budget keeps the bound honest without
			// turning a loaded machine into a failure.
			if elapsed > c.budget+time.Second {
				t.Errorf("Close took %v with a %v budget and %d spans, so the budget did not "+
					"bound it", elapsed, c.budget, c.queued)
			}
			if err == nil {
				t.Error("Close reported success although the collector never answered")
			}
			if got := exp.Dropped(); got != c.queued {
				t.Errorf("Dropped = %d after a Close that lost %d queued spans, want %d",
					got, c.queued, c.queued)
			}

			// A second Close does not get a second flush or a second loss.
			if err := exp.Close(); err != nil {
				t.Errorf("the second Close returned %v, want nil", err)
			}
			if got := exp.Dropped(); got != c.queued {
				t.Errorf("the second Close changed Dropped to %d, want %d", got, c.queued)
			}
		})
	}

	// The sender goroutine's ticker flush is the second unbounded point: Close waits for
	// the goroutine through <-e.stopped, so a flush already in flight when Close is called
	// must be bounded too. The server signals when the request has arrived, which makes
	// "in flight" a fact rather than a sleep.
	t.Run("in-flight ticker flush", func(t *testing.T) {
		block := make(chan struct{})
		started := make(chan struct{})
		var once sync.Once
		srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			once.Do(func() { close(started) })
			<-block
		}))
		t.Cleanup(func() {
			close(block)
			srv.Close()
		})

		const budget = 25 * time.Millisecond
		exp, err := NewExporter(ExporterOptions{
			Endpoint:    srv.URL,
			Interval:    5 * time.Millisecond,
			MaxQueue:    100,
			Client:      &http.Client{Timeout: 2 * time.Second},
			CloseBudget: budget,
		})
		if err != nil {
			t.Fatalf("NewExporter: %v", err)
		}
		defer func() { _ = exp.Close() }()
		exp.Record(testSpan(t, "chat"))
		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatal("the interval never flushed the queued span")
		}

		start := time.Now()
		_ = exp.Close()
		elapsed := time.Since(start)
		if elapsed > budget+time.Second {
			t.Errorf("Close took %v waiting for an in-flight ticker flush with a %v budget",
				elapsed, budget)
		}
		// The span the ticker took is lost with the hung send, and the loss is visible.
		if got := exp.Dropped(); got != 1 {
			t.Errorf("Dropped = %d after a bounded Close lost one in-flight span, want 1", got)
		}
	})
}
