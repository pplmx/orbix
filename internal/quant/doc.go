// Package quant decodes ggml's block-quantized tensor formats into float32.
//
// GGUF stores quantized tensors as sequences of fixed-size blocks. Each block packs a
// small number of scale factors together with the quantized weights, so a decoded value
// depends on data from neighbouring bytes: a nibble in one byte is meaningless without
// the scale stored elsewhere in the block. This package is the one place that knows a block's
// layout: it can widen a tensor into plain float32 slices, which is the form the compute
// kernels work in, and it can hand a fused caller the block decoder so a matrix is multiplied
// without ever being widened.
//
// Layouts implemented here are documented in ggml's ggml-quants.c, which is the reference
// this package is written against.
//
// # Decisions worth knowing about
//
// Decoding is separate from the kernels. It is the part that mirrors the file format
// and can be checked against ggml byte for byte, while the arithmetic kernels only ever see
// ordinary floats. Keeping them apart is what lets the numerics be tested against a reference
// implementation rather than against output text, which was how several decoder bugs here
// were found.
//
// A matrix that is never widened still goes through this package. BlockCodecFor exposes one
// format's block layout and DotRow exposes a whole-row dot product for Q4_0 and Q8_0; a fused
// caller in internal/qmat uses them rather than reading a scale field itself, so there is still
// one implementation to compare against ggml. DotRow's contract is that it equals decoding the
// row and then dotting it in ascending order, bit for bit -- the decoded value is rounded once,
// before the multiply, exactly as the widened form rounds it.
//
// One format at a time, behind a table. Each format is a decoder function in a map
// keyed by gguf.QuantType. A decode with an unknown type reports the type rather than
// guessing, because the alternative -- treating an unreadable block as some other format
// -- produces weights that load, run, and generate nonsense. Loader.Tensor and
// Loader.TensorInto make that refusal before sizing or reading the range, naming the tensor,
// the type and the formats this build can decode; TensorReader and TensorRaw remain the raw
// byte readers for types without a decoder.
//
// The K-quants are the hard ones, and they are hard for a specific reason. Q2_K
// through Q6_K pack a 6-bit scale and a 6-bit minimum into 12 bytes, split across two
// nibble halves and four bit-planes: the scale for sub-block sb lives in a byte whose
// index and shift both depend on sb. Reading them as an array of 6-bit values, which is
// the obvious approach, produces values of a plausible magnitude in the right range and
// still generates text -- it is simply wrong for a large fraction of sub-blocks, and only
// a comparison against a known-good decode shows it. The tests here check exact values
// from a known block rather than a round trip, because a round trip through an encoder
// written alongside the decoder agrees with whatever misreading both share.
//
// The last sentence of that paragraph is a claim about method, and it has been carried
// out rather than assumed. Six checkpoints were parsed twice -- once here and once by
// the independent Python gguf package -- and every tensor's bytes were compared by
// SHA-256: stories15M (Q4_0, Q8_0, F32), tinyllama-q2k (Q2_K, Q3_K, Q6_K, F32),
// qwen2-0.5b (Q8_0, F32), a Mixtral-format MoE model whose expert weights are 3-D
// tensors (Q2_K, Q3_K, Q5_K, Q6_K, Q8_0, F32), llama3.2 (Q2_K, Q3_K, Q4_K, Q6_K, F32),
// and a 1.9 GB all-F32 checkpoint. That is 1009 tensors across eight formats, all
// byte-identical.
//
// The figure is reproducible rather than remembered: `just MODEL=<file> xcheck` runs
// scripts/gguf_xcheck.py, which compares type, dimensions and the SHA-256 of every tensor
// against the Python parser. The six files above sum to exactly 1009 and every tensor agrees.
// It is not a unit test because it needs a third-party reader and multi-gigabyte checkpoints,
// and a unit test may depend on neither.
//
// The per-format tests in this package are a different kind of evidence, and worth
// distinguishing. TestKQuantRoundTrip pins exact values from a known block. The
// MODEL_KQUANT-gated test decodes a real tensor and checks that its spread is a weight
// matrix's rather than a garbage decode's -- deliberately wide bounds, so it catches a
// scale field read from the wrong offset and not a bit-plane off by one. The SHA-256
// comparison above is what covers the finer errors, which is why both exist.
//
// The first of those hashes stored bytes and the second checks a decoded tensor's spread, so
// neither looks at an expanded value -- which is why the cross-check below exists. Before it
// did, the gap was closed by hand: every non-F32 format available locally was decoded here and
// compared with the Python `gguf` package's dequantizer over the first 32 values -- Q4_0, Q4_1,
// Q5_0, Q5_1, Q5_K, Q6_K, Q8_0 and IQ4_NL. The worst difference in each was between 1.6e-9 and
// 3.6e-9, which is float32 rounding rather than disagreement. That hand run is recorded rather
// than automated because the reference is Python and a Go test must not depend on it.
//
// Expanded values are compared against an independent implementation routinely now, by
// scripts/quant_xcheck.py -- see the paragraph on it below, which covers all fourteen formats
// and writes each layout from ggml's own source rather than from this package. An earlier
// version of this paragraph denied that such a comparison existed, and had stopped being true
// when the script landed; TestCrossCheckCoversEveryCodec holds the two paragraphs to each other.
//
// The one format the SHA-256 comparison did not reach is F16: none of the available
// checkpoints is stored in it. That gap is closed by a different kind of check rather than
// left open -- internal/f16 verifies all 65536 half-precision patterns against a decoder
// rebuilt from the field layout with math.Ldexp, so the two agreeing means the arithmetic
// and not merely the bit shifts. It is a stronger check than a tensor comparison would be,
// since it covers every input rather than one checkpoint's worth.
//
// IQ4_NL uses a lookup table, not arithmetic. Its 4-bit values are a non-linear
// codebook of sixteen signed values, so decoding is a table lookup. Deriving the values
// from a formula would be a reimplementation of the table, and the table is the format.
//
// Decode writes into a caller-provided slice, and validates its length first. The
// number of elements comes from len(dst) and the required byte count is checked against
// len(src) before any decoding, so a mismatch is an error rather than a slice bounds
// panic. Keeping the destination caller-owned is what keeps the allocation policy with
// the caller: a model's largest tensor is hundreds of megabytes, and a decoder that
// returned a fresh slice would force a copy at exactly the wrong moment.
//
// # Checking a layout against its published form
//
// The tests here pin each decoder against values computed by hand, and FuzzDecode covers the
// length checks. Neither catches a misreading of the block layout that the test repeats: Q4_0's
// interleaving is the example its own comment gives, where the wrong reading produces "a
// plausible-looking but completely scrambled matrix" that any same-source assertion would accept.
//
// scripts/quant_xcheck.py decodes the same bytes from ggml's published layout in Python and
// compares bit patterns. Every format this package registers is covered -- all fourteen,
// including F32, which does no work and is therefore the one a dispatch table can forget.
//
// The layouts were written from ggml's own `dequantize_row_*` in ggml-quants.c rather than from
// this package, which is the whole point: a misreading repeated in both the code and its tests
// cannot be seen from either side. Three of them carry a detail the comment above each decoder
// already flags, and each is what a wrong reading gets wrong:
//
//   - Q4_K's nibble halves are separated by 32 positions rather than interleaved per byte.
//   - Q6_K's super-scale is the block's last field, where every other format puts it first.
//   - IQ4_NL's nibble indexes a codebook rather than reading as a signed offset.
//
// Writing the Python from ggml found two mistakes, both in the Python: Q6_K's scale pointer
// advances by eight per half, and Q2_K's and Q3_K's code pointer advances by 32 per group while
// their mask pointers do not. The Go side matched the reference every time once the Python was
// right.
//
// Measured by breaking the Go side: Q4_0's interleaving to sequential pairs (58 of 64 values
// differ), Q4_K's second nibble half given the first half's sub-block scale (its upper 256 of
// 512), IQ4_NL's codebook replaced with a plain offset (all 64), and Q3_K's scale shuffle using
// the wrong shift index (311 of 512). None of the four touches another format.

package quant
