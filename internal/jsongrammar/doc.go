// Package jsongrammar decides, one byte at a time, whether a growing byte string can still
// become a valid JSON document, and turns that decision into a mask over a vocabulary.
//
// # What this layer is for
//
// It is the constrained-decoding layer: the piece that lets `response_format: {"type":
// "json_object"}` be the promise OpenAI documents rather than the hint it used to be refused as.
// At every sampling step the engine asks which vocabulary entries would keep the reply a prefix
// of a JSON document, and the mask sets every other logit to negative infinity before the sampler
// runs. What is left is the distribution the model would have had if it had been allowed to say
// only things that keep the answer parseable.
//
// # Boundaries
//
// It knows nothing about models, tokens as numbers, or HTTP. The vocabulary reaches it as a
// `[][]byte` -- one entry per token id, each holding the bytes that token contributes -- and that
// is the whole interface. It is off the reading path in docs/architecture.md because nothing in
// the forward pass goes through it: a request that does not ask for JSON never calls it.
//
// # Why bytes rather than tokens
//
// A token is not text. A byte-level vocabulary spells one character as up to four tokens, and a
// SentencePiece one folds a space into the marker on the following piece, so a grammar written
// over tokens would have to know every vocabulary's spelling rules. Over bytes, "{" and "1" are
// the same bytes in every vocabulary. The fixture vocabulary this repository tests with makes the
// case concretely: it carries no brace, quote, colon or digit at all, only letters, five
// punctuation marks and 256 single-byte fallbacks -- so a decoder working on tokens could not
// write `{}` from it, and one working on bytes can.
//
// # Prefix, not validity
//
// A checker answers "is this valid?". A sampler needs "can any valid document start this way?",
// and the two disagree on nearly every prefix: `{"a":` is not valid and is exactly where a
// constrained decoder has to be able to stand. That is why grammar.go is an incremental state
// machine with a stack for nesting rather than a call to encoding/json.
//
// # The budget is part of the grammar
//
// A prefix can be legal and still leave no room to finish. Left alone, the sampler stops at
// max_tokens with an unclosed brace, and the caller who asked for "guaranteed valid JSON" gets a
// json.loads exception far from the request that caused it. State.MinClose reports the fewest
// bytes that can still complete the document, and the mask refuses any step that would need more
// than the tokens remaining. That is what makes the guarantee hold at the boundary rather than
// only in the middle of a reply.
//
// # How the guarantee is checked
//
// The tests compare against Go's own decoder rather than against a hand-written table: every
// prefix the grammar accepts is completed with State.Finish and required to parse with
// encoding/json. A table of expectations would have encoded this file's reading of JSON rather
// than JSON's, and two of the bugs found while writing this package were exactly that -- a
// finished member name completed without its colon, and a number state that could not tell
// whether it was allowed to end.
package jsongrammar
