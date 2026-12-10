package otel

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

// TestEncodeOmitsAbsentParentAndZeroStatus covers the two fields the encoder leaves out.
//
// parentSpanId is optional in the OTLP schema and its absence is meaningful: a span with no parent
// is a root. An invalid id rendered anyway becomes sixteen hex zeroes, which a collector reads as a
// real parent -- a root span quietly attached to a node that does not exist.
//
// status is omitted when it is zero, which the schema defines as unset. Emitting it as 0 writes the
// same value a collector would assume, but the field's presence is what distinguishes "not set"
// from "set to unset in the enum", and it costs a field on every span.
//
// Both were uncovered: the encoder test asserted the fields that are present and never that these
// two are absent.
func TestEncodeOmitsAbsentParentAndZeroStatus(t *testing.T) {
	traceID, err := NewTraceID()
	if err != nil {
		t.Fatalf("NewTraceID: %v", err)
	}
	spanID, err := NewSpanID()
	if err != nil {
		t.Fatalf("NewSpanID: %v", err)
	}
	spans := []Span{{
		TraceID: traceID,
		SpanID:  spanID,
		Name:    "root",
		Kind:    2,
		Start:   time.Unix(0, 0),
		End:     time.Unix(1, 0),
		// No ParentID, and Status left at its zero value.
	}}

	raw, err := Encode(nil, spans)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("the output is not JSON: %v\n%s", err, raw)
	}
	// Find the span object wherever it sits in the envelope.
	var span map[string]any
	var walk func(v any)
	walk = func(v any) {
		switch x := v.(type) {
		case map[string]any:
			if _, ok := x["spanId"]; ok {
				span = x
				return
			}
			for _, e := range x {
				walk(e)
			}
		case []any:
			for _, e := range x {
				walk(e)
			}
		}
	}
	walk(got)
	if span == nil {
		t.Fatalf("no span in the output:\n%s", raw)
	}

	if _, ok := span["parentSpanId"]; ok {
		t.Errorf("a span with no parent carried parentSpanId = %v; its absence is what makes the "+
			"span a root", span["parentSpanId"])
	}
	if _, ok := span["status"]; ok {
		t.Errorf("a span with the zero status carried a status field: %v", span["status"])
	}

	// The same encoder must include both when they are set, so the omissions above are about the
	// values rather than about the fields never being written.
	parent, err := NewSpanID()
	if err != nil {
		t.Fatalf("NewSpanID: %v", err)
	}
	spans[0].ParentID = parent
	spans[0].Status = 2
	spans[0].StatusMessage = "boom"
	raw, err = Encode(nil, spans)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	for _, want := range []string{`"parentSpanId":"` + parent.String() + `"`, `"status":{`, `"boom"`} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("the set case is missing %s:\n%s", want, raw)
		}
	}
}

// TestEncodeOmitsAnEmptyResource covers the field a relaxed guard adds to every payload.
//
// `if len(resourceAttrs) > 0` sets the resource only when there is something to put in it.
// Relaxing it to `>= 0` left the package green on 2026-12-10, and the difference is visible in
// the encoded document: with no resource attributes the mutant emits `"resource":{}` where the
// real code emits no resource key at all.
//
// An empty resource is not the same claim as an absent one. OTLP reads the member as "these are
// the attributes of the entity that produced this batch", and an exporter that has none should
// say so by leaving it out rather than by asserting an empty set -- a collector that merges
// resource attributes across batches treats the two differently.
func TestEncodeOmitsAnEmptyResource(t *testing.T) {
	b, err := Encode(nil, nil)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if strings.Contains(string(b), `"resource"`) {
		t.Errorf("a batch with no resource attributes carries a resource member:\n%s", b)
	}

	// The other direction, so the test is not satisfied by dropping the field always: with
	// attributes present the member is there and holds them.
	b, err = Encode([]Attribute{{Key: "service.name", Value: "orbix"}}, nil)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if !strings.Contains(string(b), `"resource":{"attributes"`) {
		t.Errorf("a batch with resource attributes has no resource member:\n%s", b)
	}
	if !strings.Contains(string(b), "service.name") {
		t.Errorf("the resource member does not hold the attribute:\n%s", b)
	}
}
