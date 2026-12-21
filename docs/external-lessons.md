# Lessons from goinfer and yzma

Two Go projects solve adjacent problems: [goinfer](https://github.com/townsendmerino/goinfer)
implements the model itself in Go, while [yzma](https://github.com/hybridgroup/yzma) binds the
llama.cpp shared libraries through purego. Neither is a dependency of Orbix; this page records
what is worth copying, what Orbix already does, and what is deliberately deferred.

## goinfer: residency is a contract, not a flag

goinfer's CUDA backend is cgo-free and toolkit-free: it dlopens the driver, loads embedded PTX,
and keeps a dense model resident. The parts that matter to Orbix are its admission rules, not its
kernel list:

- **A capability matrix decides admission.** `ResidentBackendFeatures` is compared with the
  features an architecture needs; a backend that lacks a kernel declines at load instead of
  dropping a feature silently. Orbix's GPUFull path implements attention softcap, QK norm,
  post-norms, per-layer sliding windows and GELU, and refuses only dense MoE outside EP rather
  than approximating it. `orbix model inspect --gpu` publishes the matrix: it names each mode's
  refused model features and checks a checkpoint against the same validators the load path runs.
- **VRAM is checked before the model is half loaded.** goinfer computes KV bytes per position,
  compares them with the free memory at load, and fails an explicit `-ctx` that cannot fit with
  the required and available sizes in the message. A default that does not fit declines instead
  of failing the boot. Orbix does the same before any weight upload in every GPU mode: single
  device, TP, EP, DCP and PP each estimate per rank the uploaded weights plus device-attention
  K/V and scratch, probe free memory, and refuse with required/free MiB and a 64 MiB runtime
  headroom.
- **The decode path is visible.** goinfer prints a `decode path:` line and exposes it on
  `/health`; a silent fallback is treated as an operational bug, not a convenience. Orbix's
  banner and per-rank `orbix_gpu_*` metrics serve the same purpose, but the metrics were added
  after the paths existed.
- **Fast prefill is a separate kernel family.** goinfer's fused attention (`attn_fused.cu`) and
  tensor-core int4 GEMM (`gemm_w4a8_mma.cu`) are not bit-identical to its decode path; it gates
  them on prompt length, documents the numeric divergence and has tests for start-offset and
  reused-KV provenance. Orbix's device prefill uses the same FP32 fast path as decode and shares
  its 1e-3 tolerance; a prefix-indexed cache uploads adopted whole host blocks into the device
  slot, prefills the suffix on the device, and writes the new positions back into host blocks,
  where reused-KV provenance is tested. The expert-parallel path now routes prefill expert
  groups to the owner GPUs too;
  attention and the KV stay on the CPU without `--gpu-full` and move to rank 0's device with it;
  the router remains on the CPU.
- **Parity gates are per family and counted honestly.** goinfer runs each model family through a
  logit-parity gate and reports ran/skipped/failed counts; a missing fixture skips. Orbix has
  real-checkpoint tests for Qwen and TinyMixtral but no family-wide matrix.

## yzma: the library is an external, versioned dependency

yzma loads llama.cpp with `purego` and `ffi`, so the same Go binary can use CUDA, Metal, Vulkan
or a CPU build. Its operational lessons are about the boundary:

- **The library location is configuration.** `YZMA_LIB` names a directory; the loader resolves
  platform filenames from it. Orbix hard-coded `libcublas.so.12` and `libnccl.so.2`, which works
  in the CUDA image but makes a mounted or non-system toolkit a rebuild.
- **The version is pinned and the download is verified.** yzma's downloader resolves a release
  manifest, checks SHA-256 digests, and has a `verify` command; tagged yzma releases pin the
  compatible llama.cpp version in a table. Orbix pins its CUDA base image by tag and documents
  the digest, but does not verify the runtime libraries it opens.
- **Backend load failures are reported.** `GGMLBackendLoadErrors` distinguishes "the backend is
  absent" from "the backend failed to load"; a silent CPU fallback is the failure mode both
  projects try to avoid. Orbix's `gpu-info` now reports both optional libraries, and the loader
  errors carry the resolved path.
- **The binding is not the engine.** yzma deliberately does not reimplement llama.cpp; Orbix
  deliberately does, to keep the CPU path pure Go. Copying yzma's dependency would remove the
  pure-Go property, so only its loader discipline transfers.

## What Orbix adopted

- Device load preflight: `qmat.ProbeDeviceMemory` reads free memory before any weight upload,
  and `qmat.DeviceMemoryUse` adds each rank's encoded/FP32 weights to the device-attention K/V
  and scratch estimate. A configuration that cannot fit fails with the mode, rank, device,
  component MiB and free/total MiB instead of an allocator error; a probe that cannot report
  memory is ignored so the real load error still surfaces. `InitDeviceAttention` keeps the same
  check as a fallback for direct callers.
- Configurable GPU libraries: `ORBIX_CUDA_LIB_DIR`, `ORBIX_CUBLAS_LIB` and `ORBIX_NCCL_LIB`
  resolve the two optional images; the error names the path that failed.
- `orbix gpu-info` reports `libraries: cublas=... nccl=...` in text and under `libraries` in
  JSON, so a missing image is distinguishable from a missing driver.

## Low-precision hardware gates on A100

The tensor-core experiments are a negative result and are recorded so the next attempt does not
repeat them:

- **FP8 is not available.** A100 is sm80 and has no FP8 tensor core. cuBLAS `GemmEx` with
  `CUDA_R_8F_E4M3` returns `CUBLAS_STATUS_INVALID_VALUE`; there is no hardware path to measure.
- **cuBLAS int4 is not available.** `CUDA_R_4I` also returns `INVALID_VALUE`. A 4-bit path needs
  a custom MMA kernel and a weight layout, not a cuBLAS compute-type switch.
- **FP16 fast weights missed the logit contract.** Dequantizing the weights to FP16 and using
  FP16 inputs with FP32 accumulation made 4k prefill 737 ms against 860 ms, but the FP32
  comparison was 1.5e-2 relative even with the lm_head kept FP32, above the 1e-3 fast-path
  tolerance.
- **TF32 and BF16x9 did not pay off.** TF32 reached 8.5e-3 relative; `COMPUTE_32F_EMULATED_16BFX9`
  was exact but only 1.00x at 4k. An int8 prototype did not produce a trustworthy scaled result
  and was not carried into the model.

The default remains FP32. A future attempt should start with a custom int4/int8 MMA kernel and a
residual/compensation scheme validated per GEMM, not with a library compute-type flag.

## What is deferred, and why

- **A custom low-precision MMA kernel.** The library paths above do not exist on A100; see the
  hardware gates section. GPU prefill itself is implemented with FP32 weights and a
  FlashAttention-style tile. A CUDA-core Q4_0 GEMV prototype was measured on 2026-12-15 and lost
  to cuBLAS FP32 by 2.8-3.0x on the lm_head shape and 2-3x on the FFN/down shapes; the path has
  to go through the int4 tensor cores instead (see `docs/engineering-notes.md`).
- **A family-wide parity matrix.** Orbix's tests cover the checkpoints it ships; adding 68
  families and a reference runner is a project, not a patch.
- **A digest-verified library downloader.** The GPU image already pins the base; a downloader
  would duplicate the package manager and is only worth it if Orbix ships a runtime without the
  NVIDIA base image.
- **Decline-to-CPU fallback for an unsupported GPU model.** Orbix treats a requested GPU that
  cannot serve the model as an error, which is the safer default for a serving deployment. A
  fallback mode would need the same capability report and a metric that makes the fallback
  visible.
