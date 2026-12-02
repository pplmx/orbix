"""Convert a Qwen2.5 safetensors checkpoint to a GGUF file Orbix can read.

This is a cross-validation tool, not part of the engine: it exists so the pure-Go
Qwen2 support can be checked against a real checkpoint's weights. It is deliberately
independent of the Go code -- a converter that shared its assumptions could not catch
a wrong assumption -- and it writes F32 throughout, because the point is numerical
agreement rather than file size.

The file it writes is meant to be a valid GGUF, not merely one this repository can open.
That claim is checked by loading the output with llama.cpp, and it was false for three
tokenizer keys until 2026-12-02 -- see the comments at the metadata block for what each
one costs. Its tokenizer is also compared against Hugging Face's `tokenizers` library by
internal/tokenize/hfdiff_test.go.

Run it with uv, which provides numpy without touching the system Python:

    uv run --with numpy python3 scripts/hf_to_gguf.py <src-dir> out.gguf

Then point Orbix at the result:

    orbix run --model out.gguf "The capital of France is"

Two mistakes this script made before it worked, recorded because they are the kind a
hand-written writer makes and the format's own readers catch:

- The GGUF header is magic, version, tensor count, metadata count. Writing those two
  counts in the other order shifts every later field.
- The tensor count appears once, in the header. The directory after the metadata is
  just the entries.
"""
import json, os, struct, sys
import numpy as np

# The source has no default. It used to fall back to a path on the machine this was written
# on, which is not a path anyone else has, so omitting the argument failed with a
# FileNotFoundError about a directory the reader never chose.
if len(sys.argv) < 2:
    sys.exit("hf_to_gguf: missing source directory\n"
             "usage: hf_to_gguf.py <checkpoint-dir> [out.gguf]")
SRC = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "qwen2-f32.gguf"

# The two ways this is run wrong, reported as what they mean rather than as a traceback. A
# converter is pointed at a directory a person typed, and "FileNotFoundError: ... /config.json"
# makes them read a stack to learn the path was wrong.
if not os.path.isdir(SRC):
    sys.exit(f"hf_to_gguf: {SRC} is not a directory; pass the checkpoint directory as the first argument")
CFG_PATH = f"{SRC}/config.json"
if not os.path.exists(CFG_PATH):
    sys.exit(f"hf_to_gguf: {CFG_PATH} not found; the first argument must be a Hugging Face "
             f"checkpoint directory (the one holding config.json and *.safetensors)")
CFG = json.load(open(CFG_PATH))

# The tensor-name mapping and every metadata key below are Qwen2's, so a checkpoint of another
# architecture fails further down with a KeyError naming an internal tensor. Saying which
# architecture the directory actually holds is what tells the reader they passed the wrong one.
MODEL_TYPE = CFG.get("model_type", "")
if MODEL_TYPE != "qwen2":
    sys.exit(f"hf_to_gguf: {SRC} is a {MODEL_TYPE or 'unknown'} checkpoint; this converter "
             f"writes Qwen2 metadata and tensor names, so it can only convert model_type=qwen2")

# This converter reads the single-file form. A sharded checkpoint keeps several
# *.safetensors plus an index, and opening the missing fixed name would report a path rather
# than the reason it is absent.
WEIGHTS = f"{SRC}/model.safetensors"
if not os.path.exists(WEIGHTS):
    shards = sorted(f for f in os.listdir(SRC) if f.endswith(".safetensors"))
    if shards:
        # "1 .safetensors files" reads as a bug in the message rather than in the input. A
        # sharded checkpoint has at least two, so the singular only appears for a directory
        # holding a single oddly-named file -- which is still not model.safetensors, and is
        # worth reporting as what it is rather than as a shard count.
        n = len(shards)
        what = f"{n} .safetensors files, e.g. {shards[0]}" if n > 1 else f"one .safetensors file named {shards[0]}"
        sys.exit(f"hf_to_gguf: {SRC} has no model.safetensors ({what}); "
                 f"this converter reads the single-file form only")
    sys.exit(f"hf_to_gguf: {SRC} has no model.safetensors; the checkpoint directory must hold "
             f"the weights alongside config.json")

NAMES = [  # GGUF key order is arbitrary; names must match llama.cpp's mapping.
    (("model.embed_tokens.weight",), "token_embd.weight"),
    (("model.norm.weight",), "output_norm.weight"),
]

def load_safetensors(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        f.seek(base + s)
        raw = f.read(e - s)
        dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[meta["dtype"]]
        arr = np.frombuffer(raw, dtype=dt).reshape(meta["shape"])
        if meta["dtype"] == "BF16":
            # widen bf16 to f32 by shifting into the high half of a float32
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        out[name] = arr.astype(np.float32)
    return out

T = load_safetensors(WEIGHTS)
print("loaded", len(T), "tensors")

# Map HF names onto GGUF names.
mapped = {}
mapped["token_embd.weight"] = T["model.embed_tokens.weight"]
mapped["output_norm.weight"] = T["model.norm.weight"]
if "lm_head.weight" in T:
    mapped["output.weight"] = T["lm_head.weight"]
for i in range(CFG["num_hidden_layers"]):
    p = f"model.layers.{i}."
    g = f"blk.{i}."
    mapped[g+"attn_norm.weight"] = T[p+"input_layernorm.weight"]
    mapped[g+"attn_q.weight"] = T[p+"self_attn.q_proj.weight"]
    mapped[g+"attn_k.weight"] = T[p+"self_attn.k_proj.weight"]
    mapped[g+"attn_v.weight"] = T[p+"self_attn.v_proj.weight"]
    mapped[g+"attn_output.weight"] = T[p+"self_attn.o_proj.weight"]
    mapped[g+"ffn_norm.weight"] = T[p+"post_attention_layernorm.weight"]
    mapped[g+"ffn_gate.weight"] = T[p+"mlp.gate_proj.weight"]
    mapped[g+"ffn_up.weight"] = T[p+"mlp.up_proj.weight"]
    mapped[g+"ffn_down.weight"] = T[p+"mlp.down_proj.weight"]
    for src, dst in (("q_proj","attn_q"),("k_proj","attn_k"),("v_proj","attn_v")):
        key = p+f"self_attn.{src}.bias"
        if key in T:
            mapped[g+dst+".bias"] = T[key]
# Qwen2 has no dense FFN bias; anything else present is unexpected.
unmapped = set(T) - set(f"model.layers.{i}.self_attn.q_proj.weight" for i in range(0))
print("wrote", len(mapped), "mapped tensors")

tj = json.load(open(f"{SRC}/tokenizer.json"))
tokens = tj["model"]["vocab"]
# added_tokens carry ids past the base vocab (Qwen2's chat markers), so the full
# vocabulary is base + added.
added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
total = max(list(tokens.values()) + list(added.values())) + 1
# The tokenizer's own highest id is not the embedding's row count, and the difference is a
# hole rather than spare room. Qwen2.5-0.5B-Instruct's tokenizer.json stops at 151664 while
# config.json declares vocab_size 151936; the weights carry all 151936 rows and the wide
# ones are what the model can address. Writing the smaller number produced a file that
# orbix loaded and llama.cpp refused:
#
#   check_tensor_dims: tensor 'token_embd.weight' has wrong shape;
#   expected 896, 151665, got 896, 151936
#
# So the row count comes from the weights, and the tokenizer's ids have to fit inside it.
rows = CFG.get("vocab_size")
if not isinstance(rows, int) or rows <= 0:
    sys.exit(f"hf_to_gguf: {CFG_PATH} has no usable vocab_size; the embedding's row count is "
             f"what the tokenizer ids have to fit inside")
if total > rows:
    sys.exit(f"hf_to_gguf: {SRC}/tokenizer.json defines ids up to {total - 1}, but "
             f"{CFG_PATH} declares vocab_size {rows}; one of the two belongs to another model")
total = rows
# The difference is real and harmless, but a reader comparing the two numbers should not have
# to discover it: the gaps are filled below, which is what makes the vocabulary as wide as the
# embedding.
defined = len(set(tokens.values()) | set(added.values()))
if total > defined:
    print(f"vocab: {total} rows, {defined} defined, the rest filled with <unusedN>")
vocab = [None]*total
for tok, idx in tokens.items():
    vocab[idx] = tok
for tok, idx in added.items():
    vocab[idx] = tok
for i, v in enumerate(vocab):
    if v is None:
        vocab[i] = f"<unused{i}>"
print("vocab", len(vocab))

# The merge list is what makes this a BPE file rather than a vocabulary of independent
# pieces, and leaving it out is not a cosmetic loss. Without it a reader has the ranks
# missing, so a word the checkpoint spells in one token is spelled in several, and the
# prompt the model actually sees is not the one its reference values were produced with.
# Measured before this was written: converting Qwen2.5-0.5B-Instruct gave
# "def f(x):\n    return x + 1\n" as [750, 282, 2075, 982, 257, 689, ...] where Hugging
# Face's own tokenizers library gives [..., 262, 470, ...].
#
# tokenizer.json stores each merge as "left right", which is GGUF's own spelling, so the
# list transfers unchanged. A SentencePiece source has none -- its vocab already carries
# the merged pieces -- so a missing list is only reported for a model that should have one.
MERGES = tj["model"].get("merges") or []
if tj["model"].get("type") == "BPE" and not MERGES:
    sys.exit(f"hf_to_gguf: {SRC}/tokenizer.json declares a BPE model with no merge list; "
             f"a reader would tokenize this file as a bag of pieces")
print("merges", len(MERGES))


def pre_tokenizer_name():
    """Return GGUF's tokenizer.ggml.pre for this checkpoint, or explain why it cannot.

    A family name here is a pointer into the reader's own table of pre-tokenization
    expressions, and getting it wrong splits text differently from the model's training
    data. The two families this converter can vouch for are the ones whose expression it
    can check against the checkpoint's own tokenizer.json:

      - qwen2's regex is the one in tokenizer.json's pre_tokenizer, compared literally
        below; if the checkpoint's differs, the file would be mislabelled.
      - llama3's differs from qwen2's in the digit rule (\\p{N}{1,3} against \\p{N}), so
        accepting either without looking would tokenize "12345" wrongly for one of them.

    Anything else exits rather than guessing: a wrong name tokenizes plausible text, which
    is the failure mode that survives every test that does not compare against the model's
    own tokenizer.
    """
    pre = tj.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers") if pre.get("type") == "Sequence" else [pre]
    regexes = []
    for part in parts or []:
        pat = part.get("pattern") or {}
        if isinstance(pat, dict) and isinstance(pat.get("Regex"), str):
            regexes.append(pat["Regex"])
    for spelling, name in QWEN2_PRE_REGEXES:
        if spelling in regexes:
            return name
    sys.exit(
        f"hf_to_gguf: {SRC}/tokenizer.json uses a pre-tokenizer this converter does not "
        f"know ({regexes!r}); GGUF records it as a family name and a wrong name splits text "
        f"differently from the model's training data. Add its spelling to QWEN2_PRE_REGEXES "
        f"with the family it corresponds to")


# The pre-tokenization expression Qwen2 and Qwen2.5 checkpoints declare, and the family
# name GGUF records for it. Written from the checkpoint's tokenizer.json rather than from
# llama.cpp's table, so a drift between the two shows up here.
QWEN2_PRE_REGEXES = [
    (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
     r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", "qwen2"),
]

def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def tokenizer_chat_template():
    """Emit tokenizer.chat_template when the source model declares one.

    A missing template is not an error -- a base model has no chat format -- so this
    contributes nothing rather than writing an empty string, which a reader would treat
    as a template that renders to nothing.
    """
    path = os.path.join(SRC, "tokenizer_config.json")
    try:
        with open(path) as fh:
            tcfg = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    tmpl = tcfg.get("chat_template")
    if not isinstance(tmpl, str) or not tmpl.strip():
        return []
    return [kv_str("tokenizer.chat_template", tmpl)]


def kv_str(k, v):
    return gstr(k) + struct.pack("<I", 8) + gstr(v)
def kv_u32(k, v):
    return gstr(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def kv_f32(k, v):
    return gstr(k) + struct.pack("<I", 6) + struct.pack("<f", v)
def kv_strs(k, vals):
    # Value type 9 is array; its element type (8 = string) follows, then the count.
    out = gstr(k) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(vals))
    for x in vals:
        out += gstr(x)
    return out
def kv_i32s(k, vals):
    out = gstr(k) + struct.pack("<I", 9) + struct.pack("<I", 5) + struct.pack("<Q", len(vals))
    for x in vals:
        out += struct.pack("<i", x)
    return out

# Qwen2 special tokens.
#
# eos is <|im_end|>, not <|endoftext|>: an instruction-tuned Qwen2 ends a turn with
# im_end and only uses endoftext as a document separator. Writing the wrong one does
# not fail to load -- generation simply runs past the end of the answer until it hits
# the token budget, so the defect shows up as verbose output rather than an error.
def chat_marker(piece):
    """Return the id of a Qwen2 chat marker, or explain what is missing.

    next() without a default raises StopIteration, and a traceback pointing at this line says
    nothing about the input: a tokenizer.json whose added_tokens omits the chat markers, or a
    base model whose vocab predates them, both land here. Naming the token and the file is what
    lets a caller fix the checkpoint rather than the script.
    """
    for i, t in enumerate(vocab):
        if t == piece:
            return i
    sys.exit(f"hf_to_gguf: the vocabulary has no {piece} token, which Qwen2's chat template "
             f"needs; checked {len(vocab)} entries from {SRC}/tokenizer.json")

im_start = chat_marker("<|im_start|>")
im_end   = chat_marker("<|im_end|>")
eos      = im_end
# Every added special token is a control token, not just the three the model needs to
# generate. GGUF distinguishes them because a control token never appears in decoded
# text: marking only the ones this converter happens to know treats the rest as ordinary
# words, so a checkpoint that emits <|endoftext|> renders it as literal angle brackets
# and keeps generating instead of stopping.
types = [1]*len(vocab)   # normal
for i, piece in enumerate(vocab):
    if piece.startswith("<|") and piece.endswith("|>"):
        types[i] = 3      # control

_meta_list = ([
    kv_str("general.architecture", "qwen2"),
    kv_str("general.name", "Qwen2.5-0.5B-Instruct"),
    kv_u32("qwen2.block_count", CFG["num_hidden_layers"]),
    kv_u32("qwen2.context_length", CFG["max_position_embeddings"]),
    kv_u32("qwen2.embedding_length", CFG["hidden_size"]),
    kv_u32("qwen2.feed_forward_length", CFG["intermediate_size"]),
    kv_u32("qwen2.attention.head_count", CFG["num_attention_heads"]),
    kv_u32("qwen2.attention.head_count_kv", CFG["num_key_value_heads"]),
    kv_f32("qwen2.attention.layer_norm_rms_epsilon", CFG["rms_norm_eps"]),
    kv_u32("qwen2.rope.dimension_count", CFG["hidden_size"]//CFG["num_attention_heads"]),
    kv_f32("qwen2.rope.freq_base", CFG["rope_theta"]),
    # The chat format is part of the model: a checkpoint trained on im_start turns
    # answers a neutral transcript badly, so the template travels with the weights.
    *tokenizer_chat_template(),
    # The vocab family, which decides how a space is represented before merging.
    # Omitting it makes a reader fall back to SentencePiece's convention and silently
    # drop every space in the prompt, so this key is not optional.
    kv_str("tokenizer.ggml.model", "gpt2"),
    # The pre-tokenization family. This was missing, and its absence is silent in exactly
    # the same way: a reader with no family applies no pre-tokenization, so text still
    # tokenizes -- into the wrong pieces. Measured on the Qwen2.5 conversion, "  leading
    # and trailing  " came out [256, 20654, 323, 27748, 256] against Hugging Face's
    # [220, 6388, 323, 27748, 256].
    kv_str("tokenizer.ggml.pre", pre_tokenizer_name()),
    kv_strs("tokenizer.ggml.tokens", vocab),
    kv_i32s("tokenizer.ggml.token_type", types),
    # The ranks. A reader without these cannot merge at all, which is why llama.cpp
    # refuses such a file outright -- so omitting this key made every converted file
    # unloadable outside this repository.
    kv_strs("tokenizer.ggml.merges", MERGES),
    kv_u32("tokenizer.ggml.bos_token_id", CFG["bos_token_id"]),
    kv_u32("tokenizer.ggml.eos_token_id", eos),
])
meta = b"".join(_meta_list)
kv_count = len(_meta_list)
print("metadata bytes", len(meta))

order = list(mapped)
# GGUF stores dims innermost-first, so an HF [out, in] weight becomes [in, out].
# The tensor count appears once, in the header. The directory itself is just the
# entries in order.
dir_bytes = b""
data = b""
offsets = []
for name in order:
    arr = mapped[name]
    gguf_dims = list(arr.shape[::-1])
    dir_bytes += gstr(name) + struct.pack("<I", len(gguf_dims))
    for d in gguf_dims:
        dir_bytes += struct.pack("<Q", d)
    dir_bytes += struct.pack("<I", 0)          # F32
    dir_bytes += struct.pack("<Q", len(data))   # offset
    data += arr.astype(np.float32).tobytes()

# GGUF header order is magic, version, tensor count, metadata count.
header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(order)) + struct.pack("<Q", kv_count)
# align tensor data to 32 bytes
# The tensor directory follows the metadata immediately; only the data section is
# aligned. Padding between metadata and directory shifts every directory read.
body = header + meta + dir_bytes
pad = (-len(body)) % 32
body += b"\x00"*pad
open(OUT, "wb").write(body + data)
print("wrote", OUT, len(body)+len(data), "bytes")
