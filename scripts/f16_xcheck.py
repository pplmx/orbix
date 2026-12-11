#!/usr/bin/env python3
"""Compare binary16 conversions with numpy, from the IEEE 754 definition.

    ORBIX_F16DUMP=/tmp/f16.json go test ./internal/f16/ -run TestDumpF16
    uv run --with numpy python3 scripts/f16_xcheck.py /tmp/f16.json

The Go package has a reference of its own: from_float32_reference_test.go brute-forces the
nearest half with float64 arithmetic, and that comparison is exhaustive over midpoints. It is
still a second reading of the same specification by the same author, so it can share a
misreading -- the rounding mode, the overflow midpoint, where subnormals start. numpy is an
implementation nobody here wrote, and it was what showed the Go reference answering infinity
for values between 65505 and 65519, where the nearest half is still 65504.

Both directions are checked. Decoding is exact for every one of the 65536 patterns; encoding
only makes a decision at a midpoint, so the dump carries every midpoint between adjacent
halves (plus its float32 neighbours) and the one above the largest finite value.

NaN payloads are an implementation choice -- this package keeps the payload and sets the quiet
bit, numpy canonicalises -- so a NaN is compared by class rather than by bits.
"""

import json
import sys

import numpy as np


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    with open(sys.argv[1]) as f:
        dump = json.load(f)

    decode = np.array(dump["decode"], dtype=np.uint32)
    hs, got_bits = decode[0::2], decode[1::2]
    ref = np.frombuffer(hs.astype(np.uint16).tobytes(), dtype=np.float16).astype(np.float32)
    ref_bits = ref.view(np.uint32)
    got = got_bits.view(np.float32)
    nan = np.isnan(ref) & np.isnan(got)
    bad_decode = np.nonzero((ref_bits != got_bits) & ~nan)[0]

    encode = np.array(dump["encode"], dtype=np.uint32)
    in_bits, got_half_bits = encode[0::2], encode[1::2]
    src = in_bits.view(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        ref_half = src.astype(np.float16)
    ref_half_bits = ref_half.view(np.uint16).astype(np.uint32)
    got_half = got_half_bits.astype(np.uint16).view(np.float16)
    nan = np.isnan(ref_half) & np.isnan(got_half)
    bad_encode = np.nonzero((ref_half_bits != got_half_bits) & ~nan)[0]

    print(f"decode: {len(hs)} patterns, {len(bad_decode)} differ")
    print(f"encode: {len(in_bits)} values, {len(bad_encode)} differ")
    for i in bad_decode[:5]:
        print(f"  decode 0x{hs[i]:04x}: go {got[i]!r}, numpy {ref[i]!r}")
    for i in bad_encode[:5]:
        print(f"  encode {src[i]!r}: go {got_half[i]!r}, numpy {ref_half[i]!r}")
    if len(bad_decode) or len(bad_encode):
        return 1
    print("all conversions agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
