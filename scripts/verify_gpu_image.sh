#!/usr/bin/env bash
# Verify a Dockerfile.gpu image: image config, resolvable cuBLAS/NCCL, and CUDA device access.
#
#   podman build --format docker -f Dockerfile.gpu -t orbix-gpu:dev .
#   scripts/verify_gpu_image.sh orbix-gpu:dev
#
# The three checks answer different questions, and passing one does not imply the others:
#
#   config  the image runs as uid 65534, keeps STOPSIGNAL SIGTERM and HEALTHCHECK (the last one
#           only survives a Docker-format export), and its entrypoint is /orbix.
#   libs    ldconfig resolves libcublas.so.12 and libnccl.so.2 *inside the image* and ldd resolves
#           their own dependencies. This is the check that catches a base image without cuBLAS,
#           or a build from the distroless Dockerfile, without needing a GPU.
#   gpu     `orbix gpu-info` exits 0 and reports at least one device. This needs an NVIDIA
#           container runtime: a CDI spec, or nvidia-container-runtime on PATH. When neither is
#           present the check is skipped with a message rather than failed -- a build host without
#           a driver can still verify the first two. Pass --require-gpu to make the skip a failure.
#
# The image is checked as-is (a running container mounts the injected driver); the host's own
# libcuda is not used, which is why a missing CDI/runtime is a skip rather than a pass.
#
# ORBIX_PODMAN overrides the podman command, for a store outside the default root:
#   ORBIX_PODMAN="podman --root /var/tmp/podman-gpu/root --runroot /var/tmp/podman-gpu/run \
#     --storage-driver=overlay" scripts/verify_gpu_image.sh orbix-gpu:dev
set -euo pipefail

require_gpu=0
image=""
for argument in "$@"; do
    case "$argument" in
        --require-gpu) require_gpu=1 ;;
        -h|--help)
            sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --*)
            echo "verify_gpu_image: unknown option $argument" >&2
            exit 2
            ;;
        *)
            if [ -n "$image" ]; then
                echo "verify_gpu_image: expected one image, got $image and $argument" >&2
                exit 2
            fi
            image="$argument"
            ;;
    esac
done
image="${image:-${ORBIX_GPU_IMAGE:-orbix-gpu:dev}}"

read -r -a podman <<<"${ORBIX_PODMAN:-podman}"
if ! command -v "${podman[0]}" >/dev/null 2>&1; then
    echo "verify_gpu_image: ${podman[0]} not found" >&2
    exit 2
fi

failures=0
pass() { printf 'ok:   %s\n' "$1"; }
fail() {
    printf 'FAIL: %s\n' "$1" >&2
    failures=$((failures + 1))
}
skip() { printf 'skip: %s\n' "$1"; }

echo "==> image config: $image"
if ! "${podman[@]}" image exists "$image"; then
    echo "verify_gpu_image: image $image is not in ${podman[*]}" >&2
    exit 2
fi

user=$("${podman[@]}" image inspect --format '{{.Config.User}}' "$image")
if [ "$user" = "65534:65534" ]; then
    pass "runs as 65534:65534"
else
    fail "Config.User is '$user', want '65534:65534'"
fi

stop_signal=$("${podman[@]}" image inspect --format '{{.Config.StopSignal}}' "$image")
if [ "$stop_signal" = "SIGTERM" ]; then
    pass "STOPSIGNAL SIGTERM"
else
    fail "Config.StopSignal is '$stop_signal', want 'SIGTERM'"
fi

healthcheck=$("${podman[@]}" image inspect --format '{{if .Config.Healthcheck}}{{json .Config.Healthcheck.Test}}{{end}}' "$image")
if [ -n "$healthcheck" ]; then
    case "$healthcheck" in
        *healthcheck*) pass "HEALTHCHECK declares /orbix healthcheck" ;;
        *) fail "HEALTHCHECK.Test is $healthcheck, want a /orbix healthcheck probe" ;;
    esac
else
    fail "no HEALTHCHECK in the image config (an OCI export drops it; build with --format docker)"
fi

entrypoint=$("${podman[@]}" image inspect --format '{{json .Config.Entrypoint}}' "$image")
if [ "$entrypoint" = '["/orbix"]' ]; then
    pass "entrypoint is /orbix"
else
    fail "Config.Entrypoint is $entrypoint, want [\"/orbix\"]"
fi

echo
echo "==> GPU libraries inside the image"
if libs_output=$("${podman[@]}" run --rm --entrypoint /bin/sh "$image" -c '
    set -eu
    for lib in libcublas.so.12 libnccl.so.2; do
        line=$(ldconfig -p | grep -E "[[:space:]]$lib " | head -n 1) || true
        if [ -z "$line" ]; then
            echo "missing $lib (ldconfig -p finds no entry)"
            exit 1
        fi
        path=${line##*=> }
        if ! ldd "$path" >/dev/null 2>&1; then
            echo "unresolved dependencies for $lib at $path:"
            ldd "$path" 2>&1 | grep "not found" || true
            exit 1
        fi
        echo "resolved $lib -> $path"
    done
' 2>&1); then
    while IFS= read -r line; do
        case "$line" in
            resolved*) pass "$line" ;;
            "") ;;
            *) printf '  %s\n' "$line" ;;
        esac
    done <<<"$libs_output"
else
    fail "the image cannot resolve the GPU libraries:"
    printf '%s\n' "$libs_output" | sed 's/^/  /' >&2
fi

echo
echo "==> CUDA device access"
gpu_args=()
if [ -f /etc/cdi/nvidia.yaml ] || [ -f /var/run/cdi/nvidia.yaml ]; then
    gpu_args=(--device nvidia.com/gpu=all)
elif command -v nvidia-container-runtime >/dev/null 2>&1; then
    gpu_args=(--runtime "$(command -v nvidia-container-runtime)" -e NVIDIA_VISIBLE_DEVICES=all)
fi
if [ "${#gpu_args[@]}" -eq 0 ]; then
    if [ "$require_gpu" -eq 1 ]; then
        fail "no NVIDIA CDI spec or nvidia-container-runtime; cannot check libcuda/injected devices"
    else
        skip "no NVIDIA CDI spec or nvidia-container-runtime; libcuda is injected at run time"
    fi
else
    if gpu_output=$("${podman[@]}" run --rm "${gpu_args[@]}" "$image" gpu-info 2>&1); then
        if printf '%s\n' "$gpu_output" | grep -Eq '^devices: [1-9][0-9]*$'; then
            pass "gpu-info sees $(printf '%s\n' "$gpu_output" | sed -n 's/^devices: //p') device(s)"
            printf '%s\n' "$gpu_output" | sed 's/^/  /'
        else
            fail "gpu-info exited 0 but reported no device: $gpu_output"
        fi
    else
        fail "gpu-info failed with the runtime injected:"
        printf '%s\n' "$gpu_output" | sed 's/^/  /' >&2
    fi
fi

echo
if [ "$failures" -ne 0 ]; then
    echo "verify_gpu_image: $failures failure(s) for $image" >&2
    exit 1
fi
echo "verify_gpu_image: $image passed (libcuda device access was checked only if not skipped)"
