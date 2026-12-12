//go:build linux && amd64

package cuda

import _ "embed"

//go:embed kernels/attention.ptx
var attentionPTX []byte

// AttentionPTX returns the embedded decode-attention kernels (qkv_bias, rope_qk, kv_append,
// attention_decode) compiled for compute_80 by nvcc. They are used only by the opt-in device-KV
// path; the row-dot image is separate.
func AttentionPTX() []byte { return attentionPTX }
