# A container for `orbix serve`.
#
# CGO_ENABLED=0 no longer means statically linked. purego binds the CUDA driver through
# `//go:cgo_import_dynamic`, and the Go linker records libdl, libpthread and libc as DT_NEEDED;
# measured, `readelf -d` lists those three and the kernel loader resolves them at startup. A
# `scratch` image has no /lib64/ld-linux and no libc, so the binary cannot start there. The
# runtime stage is distroless base-debian12 instead: it supplies exactly the glibc loader, libc,
# libdl, libpthread and CA certificates, and still has no shell, no package manager and no
# curl.
#
# It also does not include libcuda or the NVIDIA driver. `orbix gpu-info` and
# `serve --gpu-device` need the NVIDIA container runtime (or `--gpus` / a device plugin) to
# inject the host driver's libcuda; without it `gpu-info` reports the driver as unavailable and
# the default CPU path runs unchanged.
#
# What this image is NOT: it does not include a model. A GGUF checkpoint is hundreds of
# megabytes to several gigabytes and belongs in a volume or a derived image, not here. Mount one
# at /models and point --model at it, or build on top of this stage.
#
#   docker build -t orbix .
#   docker run --rm -p 8080:8080 -v /path/to/models:/models:ro \
#     orbix --model /models/your-model.gguf

# ---------------------------------------------------------------- build
FROM --platform=$BUILDPLATFORM golang:1.27 AS build

# The target platform, so one Dockerfile builds a correct image for each architecture a
# manifest lists. Without it the build stage cross-compiles with the builder's GOARCH -- on an
# amd64 runner every arm64 image would carry an amd64 binary, and the failure would only appear
# when someone ran it.
#
# --platform=$BUILDPLATFORM on FROM is the other half: build on the runner's own architecture
# and cross-compile, rather than running the whole Go toolchain under emulation.
ARG TARGETOS
ARG TARGETARCH

WORKDIR /src

# The one module dependency is purego (the CUDA driver binding). Copy the module files first so
# the download layer survives source edits, then the sources.
COPY go.mod go.sum ./
RUN go mod download
COPY . .

# The same flags `just build` uses, minus the version metadata: a container build has no
# guarantee that .git is present, and stamping a wrong commit hash is worse than stamping none.
# Pass the release metadata explicitly when building a tagged image:
#   --build-arg VERSION=v0.1.0 --build-arg COMMIT=abc1234
ARG VERSION=
ARG COMMIT=
ARG DATE=
# -buildvcs=false because .dockerignore excludes .git: without it the go command fails with
# "error obtaining VCS status: exit status 128" and the build stops. Verified by building from
# the exact filtered context. The version metadata that -buildvcs would have derived comes from
# the --build-arg values below instead.
# TARGETARCH is empty under a plain `docker build` -- only buildx sets it -- and the go command
# treats `GOARCH=` as unset, so such a build uses the builder's own architecture, which is what
# a single-arch image should be. The two cases need no separate branch.
RUN CGO_ENABLED=0 GOOS=${TARGETOS:-linux} GOARCH=${TARGETARCH} go build \
        -buildvcs=false \
        -trimpath \
        -ldflags "-s -w \
            -X main.version=${VERSION:-dev} \
            -X main.commit=${COMMIT:-none} \
            -X main.date=${DATE:-unknown}" \
        -o /out/orbix ./cmd/orbix

# ---------------------------------------------------------------- runtime
#
# base-debian12, not scratch: the binary needs the glibc loader (see the header). The `nonroot`
# tag sets uid 65532; the manifest and the volume-permission documentation use 65534, so the
# USER below overrides it. A numeric uid needs no /etc/passwd entry, and keeping 65534 means
# existing volumes and deployment manifests keep the ownership they already document.
FROM gcr.io/distroless/base-debian12:nonroot

# Trace export is OTLP over HTTP, which means TLS to any real collector. The distroless base
# ships the Debian CA bundle at /etc/ssl/certs/ca-certificates.crt and sets SSL_CERT_FILE, so
# the exporter can verify a collector without a COPY here.
COPY --from=build /out/orbix /orbix

# Keep the working directory out of the base's /home/nonroot: this image user is 65534, not the
# base's 65532, and the server writes nothing.
WORKDIR /

# The default address is ":8080", which is every interface. Inside a container that is what a
# port mapping needs, so it is left alone -- but authentication is opt-in ("--api-key", or
# ORBIX_API_KEY) and off by default, so publish it only on a network you trust or use the key or
# an authenticating proxy. docs/usage.md, "No CORS, and authentication that is off by default",
# has the flags and their defaults.
# A container process runs as root unless told otherwise, and root in a container is root on
# the host's kernel. The binary needs no privileges: it reads a checkpoint, holds a port above
# 1024, and writes nothing.
#
# 65534 is nobody:nogroup, conventional for "a process that needs no identity". Exported so a
# volume can be given matching ownership without guessing the number.
ARG UID=65534
ARG GID=65534
USER $UID:$GID

EXPOSE 8080

# `orbix healthcheck` is the probe, not a shell one-liner: distroless has no curl, no wget and no
# shell, so the http client has to be the binary. It asks for /healthz and decodes the body, so a
# 200 from some unrelated process on the same port does not pass.
#
# HEALTHCHECK is Docker image-config metadata rather than an OCI config field. `docker build` and
# `buildah bud --format docker` keep it; buildah's default OCI export drops it, so an image
# config checked through that path reports no healthcheck. A Docker-format export keeps it.
#
# /healthz is answered from the HTTP layer after the engine exists (serve builds the engine, then
# calls net.Listen), which is what makes a 200 mean "weights resident" rather than "process not
# dead". --start-period covers a load that takes longer than the interval: measured, Qwen2.5-0.5B
# at 1.84 GiB takes about 2.9 s, and a paged 7B checkpoint on a slow disk can take a minute.
# The probe speaks plain HTTP on the container port; if --tls-cert/--tls-key are enabled inside
# the container, this healthcheck fails and the Deployment's httpGet probes need scheme: HTTPS
# (and a trusted certificate) or TLS must terminate at an ingress instead.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["/orbix", "healthcheck", "--addr", "http://127.0.0.1:8080", "--quiet"]

# SIGTERM is what `docker stop` sends, and serve already waits on it for --shutdown-grace. The
# two timeouts interact and the smaller one wins: docker waits 10s by default and then SIGKILLs,
# so a --shutdown-grace above that has to be matched with `docker stop -t`, or the shutdown is
# cut at ten seconds however the flag is set. Declared rather than defaulted so the signal is
# visible in `docker inspect`, and so a future change of default cannot make it implicit.
STOPSIGNAL SIGTERM

ENTRYPOINT ["/orbix"]
CMD ["serve", "--model", "/models/model.gguf", "--addr", ":8080"]
