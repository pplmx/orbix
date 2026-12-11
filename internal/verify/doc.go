// Package verify holds the finite-domain checks behind docs/invariants.md.
//
// The tests here do not exercise new behaviour. Each one replays a small, explicitly
// bounded input domain against an exported API and asserts a property that the package's
// own tests only sample: that a parallel kernel is bit-identical to its serial reference,
// that every registered quant codec's byte accounting is consistent with gguf's size table,
// that every truncation of a GGUF file is an error rather than a panic, and so on.
//
// The domain of every check is stated in its test so a reader can tell an exhaustive check
// from a spot check. A property that could not be bounded this way lives in
// docs/invariants.md as a proof or as a model-checked abstraction, not here.
//
// This package deliberately has no non-test API. It imports internal packages only to
// observe them; nothing in the repository imports it.
package verify
