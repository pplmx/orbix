"""Validate the deployment manifests and alerting rules under deploy/.

deploy/ is applied by hand, and most of what it promises is a relationship between two fields
rather than a property of one file: a selector that matches the pod template, a probe port that
names a container port, a grace period above the drain it must cover, a claim name that names a
claim, a PDB selector that selects the pods. Reading those was the check. This script parses the
files, asserts the relationships, and names the file and field path of every failure.

`just deploy-check` runs this and then `promtool check rules`, which validates the PromQL that a
YAML parser cannot. The split matters both ways: a rule file can be valid YAML with a broken
expression, and a manifest can be valid YAML with a probe that points nowhere.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
KUBERNETES_DIR = REPO_ROOT / "deploy" / "kubernetes"
KUBERNETES_BASE_DIR = KUBERNETES_DIR / "base"
PROMETHEUS_DIR = REPO_ROOT / "deploy" / "prometheus"

# shutdownSettle in cmd/orbix/serve.go: after --shutdown-grace expires, a cancelled handler gets
# this long to write its response. Copied rather than parsed out of the Go source, because this
# gate reads manifests and a regex over serve.go's text would break on a refactor that changed
# no behaviour.
SETTLE_SECONDS = 2.0

# shutdownGrace in cmd/orbix/serve.go: the value that applies when a Deployment does not pass
# --shutdown-grace. The shipped manifest passes 25s, so this is a fallback.
DEFAULT_SHUTDOWN_GRACE = 5.0

# The only routes a probe may target. The server registers both (internal/server/server.go) and
# exempts both from --api-key and --rate-limit, so a probe never needs a Secret or a bucket token.
# Any other absolute path is accepted by the API server and produces a probe that fails every
# time -- a typo the manifest's own YAML cannot show.
PROBE_PATHS = frozenset({"/healthz", "/readyz"})

MISSING = object()
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_DURATION_PART = re.compile(r"(?P<number>\d+(?:\.\d+)?)(?P<unit>ms|s|m|h)")


class Report:
    """An assertion counter beside the failures, so a green run shows what it checked."""

    def __init__(self) -> None:
        self.assertions = 0
        self.failures: list[str] = []
        self.failed_files: set[Path] = set()
        self.files: list[Path] = []

    def note(self, path: Path) -> None:
        if path not in self.files:
            self.files.append(path)

    def check(self, path: Path, field: str, condition: bool, message: str) -> None:
        self.assertions += 1
        if not condition:
            self.fail(path, field, message)

    def fail(self, path: Path, field: str, message: str) -> None:
        self.failed_files.add(path)
        self.failures.append(f"{display(path)}: {field}: {message}")


def display(path: Path) -> str:
    """Repository-relative for the shipped files, absolute for anything else."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def shown(value: Any) -> str:
    if value is MISSING:
        return "<missing>"
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return repr(value)


def value_at(document: Any, dotted: str) -> Any:
    """Follow dotted keys, returning MISSING instead of raising on a missing level."""
    value = document
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return MISSING
        value = value[key]
    return value


def mapping_at(document: Any, *keys: str) -> dict[str, Any] | None:
    value = document
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if isinstance(value, dict) else None


def namespace_of(document: dict[str, Any]) -> str:
    namespace = value_at(document, "metadata.namespace")
    return namespace if isinstance(namespace, str) and namespace else "default"


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_duration(text: str) -> float | None:
    """Seconds for a Go duration such as "25s", "1m30s" or "0", or None if it is not one."""
    if text == "0":
        return 0.0
    total = 0.0
    position = 0
    while position < len(text):
        match = _DURATION_PART.match(text, position)
        if match is None:
            return None
        total += float(match.group("number")) * _UNITS[match.group("unit")]
        position = match.end()
    return total if position else None


def flag_value(args: list[Any], name: str) -> Any:
    """The last value given for a flag in `--flag value` or `--flag=value` form."""
    found: Any = MISSING
    for index, argument in enumerate(args):
        if not isinstance(argument, str):
            continue
        if argument == name:
            found = args[index + 1] if index + 1 < len(args) else MISSING
        elif argument.startswith(name + "="):
            found = argument.split("=", 1)[1]
    return found


def read_documents(path: Path, report: Report) -> list[dict[str, Any]]:
    report.note(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        report.fail(path, "<file>", f"cannot be read: {exc}")
        return []
    try:
        documents = list(yaml.safe_load_all(text))
    except yaml.YAMLError as exc:
        report.fail(path, "<document>", f"is not valid YAML: {exc}")
        return []
    objects = []
    for index, document in enumerate(documents):
        if document is None:
            continue
        if not isinstance(document, dict):
            report.fail(
                path,
                f"document {index}",
                f"is {type(document).__name__}, not a mapping",
            )
            continue
        objects.append(document)
    if not objects:
        report.fail(path, "<document>", "contains no YAML document")
    return objects


def check_metadata(path: Path, document: dict[str, Any], report: Report) -> str | None:
    api_version = document.get("apiVersion")
    report.check(
        path,
        "apiVersion",
        isinstance(api_version, str) and bool(api_version),
        f"must be a non-empty string, is {shown(api_version)}",
    )
    kind = document.get("kind")
    if not isinstance(kind, str) or not kind:
        report.fail(path, "kind", f"must be a non-empty string, is {shown(kind)}")
        return None
    if kind != "Kustomization":
        name = value_at(document, "metadata.name")
        report.check(
            path,
            "metadata.name",
            isinstance(name, str) and bool(name),
            f"must be a non-empty string, is {shown(name)}",
        )
    return kind


def validate_kubernetes(
    report: Report,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    files = sorted(KUBERNETES_BASE_DIR.glob("*.yaml"))
    if not files:
        report.fail(KUBERNETES_BASE_DIR, "<directory>", "contains no *.yaml manifests")
        return
    objects: list[tuple[Path, dict[str, Any]]] = []
    for path in files:
        for document in read_documents(path, report):
            kind = check_metadata(path, document, report)
            if kind is not None:
                objects.append((path, document))
    # The root kustomization is the documented `kubectl apply -k deploy/kubernetes` entry
    # point; keep it in the same object list so its resource reference is checked too.
    root_kustomization = KUBERNETES_DIR / "kustomization.yaml"
    for document in read_documents(root_kustomization, report):
        kind = check_metadata(root_kustomization, document, report)
        if kind is not None:
            objects.append((root_kustomization, document))

    deployments = [
        (path, item) for path, item in objects if item.get("kind") == "Deployment"
    ]
    if not deployments:
        report.fail(KUBERNETES_DIR, "<directory>", "contains no Deployment")

    claims: set[tuple[str, str]] = set()
    for _, claim in objects:
        if claim.get("kind") != "PersistentVolumeClaim":
            continue
        name = value_at(claim, "metadata.name")
        if isinstance(name, str) and name:
            claims.add((namespace_of(claim), name))

    for path, deployment in deployments:
        validate_deployment(path, deployment, claims, report)
    for path, budget in objects:
        if budget.get("kind") == "PodDisruptionBudget":
            validate_pdb(path, budget, deployments, report)
    for path, kustomization in objects:
        if kustomization.get("kind") == "Kustomization":
            validate_kustomization(path, kustomization, report)

    base_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for _, document in objects:
        base_by_key[object_key(document)] = document
    return base_by_key, deployments


def validate_deployment(
    path: Path,
    deployment: dict[str, Any],
    claims: set[tuple[str, str]],
    report: Report,
) -> None:
    spec = deployment.get("spec")
    if not isinstance(spec, dict):
        report.fail(path, "spec", "must be a mapping")
        return
    template = spec.get("template")
    if not isinstance(template, dict):
        report.fail(path, "spec.template", "must be a mapping")
        return
    pod_spec = template.get("spec")
    if not isinstance(pod_spec, dict):
        report.fail(path, "spec.template.spec", "must be a mapping")
        return

    validate_selector(path, spec, template, report)
    volume_names = validate_volumes(
        path, namespace_of(deployment), pod_spec, claims, report
    )

    containers = pod_spec.get("containers")
    if not isinstance(containers, list) or not containers:
        report.fail(path, "spec.template.spec.containers", "must be a non-empty list")
        return
    for index, container in enumerate(containers):
        prefix = f"spec.template.spec.containers[{index}]"
        if not isinstance(container, dict):
            report.fail(path, prefix, "must be a mapping")
            continue
        name = container.get("name")
        report.check(
            path,
            f"{prefix}.name",
            isinstance(name, str) and bool(name),
            f"must be a non-empty string, is {shown(name)}",
        )
        port_names, port_numbers = validate_ports(
            path, prefix, container.get("ports"), report
        )
        for probe_name in ("startupProbe", "livenessProbe", "readinessProbe"):
            probe = container.get(probe_name)
            if probe is None:
                if probe_name != "startupProbe":
                    report.fail(
                        path,
                        f"{prefix}.{probe_name}",
                        "is missing; without it the pod is never considered healthy/ready",
                    )
                continue
            validate_probe(
                path, f"{prefix}.{probe_name}", probe, port_names, port_numbers, report
            )
        validate_container_security(
            path,
            prefix,
            pod_spec.get("securityContext"),
            container.get("securityContext"),
            report,
        )
        validate_mounts(path, prefix, container, volume_names, report)

    validate_termination(path, pod_spec, containers, report)


def validate_selector(
    path: Path, spec: dict[str, Any], template: dict[str, Any], report: Report
) -> None:
    selector = spec.get("selector")
    if not isinstance(selector, dict):
        report.fail(path, "spec.selector", "must be a mapping with matchLabels")
        return
    if "matchExpressions" in selector:
        # The gate could not prove pod ownership from an expression without reimplementing
        # label matching. Refuse the form rather than pass a selector it did not check.
        report.fail(
            path,
            "spec.selector.matchExpressions",
            "is not supported by this check; express the selector as matchLabels",
        )
    match_labels = selector.get("matchLabels")
    if not isinstance(match_labels, dict) or not match_labels:
        report.fail(path, "spec.selector.matchLabels", "must be a non-empty mapping")
        return
    pod_labels = mapping_at(template, "metadata", "labels") or {}
    for key in sorted(match_labels):
        want = match_labels[key]
        got = pod_labels.get(key, MISSING)
        report.check(
            path,
            f"spec.template.metadata.labels.{key}",
            got == want,
            f"is {shown(got)}, but spec.selector.matchLabels.{key} is {shown(want)}; "
            "the Deployment would not own its own pods",
        )


def validate_ports(
    path: Path, prefix: str, ports: Any, report: Report
) -> tuple[set[str], set[int]]:
    names: set[str] = set()
    numbers: set[int] = set()
    if ports is None:
        return names, numbers
    if not isinstance(ports, list):
        report.fail(path, f"{prefix}.ports", "must be a list")
        return names, numbers
    for index, port in enumerate(ports):
        where = f"{prefix}.ports[{index}]"
        if not isinstance(port, dict):
            report.fail(path, where, "must be a mapping")
            continue
        name = port.get("name")
        if name is not None:
            report.check(
                path,
                f"{where}.name",
                isinstance(name, str) and bool(name),
                f"must be a non-empty string, is {shown(name)}",
            )
            if isinstance(name, str) and name:
                names.add(name)
        number = port.get("containerPort")
        valid = is_int(number) and 0 < number < 65536
        report.check(
            path,
            f"{where}.containerPort",
            valid,
            f"must be a TCP port number, is {shown(number)}",
        )
        if valid:
            numbers.add(number)
    return names, numbers


def validate_probe(
    path: Path,
    where: str,
    probe: Any,
    port_names: set[str],
    port_numbers: set[int],
    report: Report,
) -> None:
    if not isinstance(probe, dict):
        report.fail(path, where, "must be a mapping")
        return
    handlers = [
        kind for kind in ("httpGet", "exec", "tcpSocket", "grpc") if kind in probe
    ]
    if len(handlers) != 1:
        report.fail(
            path,
            where,
            f"must define exactly one handler, defines {handlers if handlers else 'none'}",
        )
        return
    kind = handlers[0]
    handler = probe[kind]
    if not isinstance(handler, dict):
        report.fail(path, f"{where}.{kind}", "must be a mapping")
        return
    if kind == "httpGet":
        probe_path = handler.get("path")
        report.check(
            path,
            f"{where}.httpGet.path",
            isinstance(probe_path, str) and probe_path in PROBE_PATHS,
            f"must be one of {', '.join(sorted(PROBE_PATHS))} -- the routes served and exempted "
            f"from auth and rate limiting; is {shown(probe_path)}",
        )
        check_probe_port(
            path, where, handler.get("port"), port_names, port_numbers, report
        )
    elif kind == "tcpSocket":
        check_probe_port(
            path, where, handler.get("port"), port_names, port_numbers, report
        )
    elif kind == "exec":
        command = handler.get("command")
        report.check(
            path,
            f"{where}.exec.command",
            isinstance(command, list)
            and bool(command)
            and all(isinstance(part, str) for part in command),
            "must be a non-empty list of strings",
        )
    else:
        port = handler.get("port")
        report.check(
            path,
            f"{where}.grpc.port",
            is_int(port) and 0 < port < 65536,
            f"must be a TCP port number, is {shown(port)}",
        )


def check_probe_port(
    path: Path,
    where: str,
    port: Any,
    port_names: set[str],
    port_numbers: set[int],
    report: Report,
) -> None:
    if isinstance(port, str) and port:
        report.check(
            path,
            f"{where}.port",
            port in port_names,
            f"names no containerPort: the container declares {sorted(port_names) if port_names else 'no named ports'}",
        )
    elif is_int(port) and 0 < port < 65536:
        report.check(
            path,
            f"{where}.port",
            port in port_numbers,
            f"is {port}, but the container declares {sorted(port_numbers) if port_numbers else 'no ports'}",
        )
    else:
        report.fail(
            path,
            f"{where}.port",
            f"must be a containerPort name or number, is {shown(port)}",
        )


def validate_container_security(
    path: Path,
    prefix: str,
    pod_context: Any,
    container_context: Any,
    report: Report,
) -> None:
    pod_context = pod_context if isinstance(pod_context, dict) else {}
    container_context = container_context if isinstance(container_context, dict) else {}

    # runAsNonRoot is one securityContext value with two legal homes: the pod sets it for every
    # container, and a container may override it. The effective value is what Kubernetes acts on.
    if "runAsNonRoot" in container_context:
        non_root = container_context["runAsNonRoot"]
        non_root_field = f"{prefix}.securityContext.runAsNonRoot"
    elif "runAsNonRoot" in pod_context:
        non_root = pod_context["runAsNonRoot"]
        non_root_field = "spec.template.spec.securityContext.runAsNonRoot"
    else:
        non_root = MISSING
        non_root_field = f"{prefix}.securityContext.runAsNonRoot"
    report.check(
        path,
        non_root_field,
        non_root is True,
        f"is {shown(non_root)}; the namespace's restricted pod-security profile requires a "
        "non-root user",
    )
    read_only = container_context.get("readOnlyRootFilesystem")
    report.check(
        path,
        f"{prefix}.securityContext.readOnlyRootFilesystem",
        read_only is True,
        f"is {shown(read_only)}; the image writes nothing, so a writable root is only an attack "
        "surface",
    )
    privilege_escalation = container_context.get("allowPrivilegeEscalation")
    report.check(
        path,
        f"{prefix}.securityContext.allowPrivilegeEscalation",
        privilege_escalation is False,
        f"is {shown(privilege_escalation)}; set it to false",
    )
    capabilities = container_context.get("capabilities")
    drop = capabilities.get("drop") if isinstance(capabilities, dict) else None
    dropped = (
        [entry for entry in drop if isinstance(entry, str)]
        if isinstance(drop, list)
        else []
    )
    report.check(
        path,
        f"{prefix}.securityContext.capabilities.drop",
        any(entry.upper() == "ALL" for entry in dropped),
        f"must include ALL, is {shown(drop) if drop is not None else '<missing>'}",
    )


def validate_volumes(
    path: Path,
    namespace: str,
    pod_spec: dict[str, Any],
    claims: set[tuple[str, str]],
    report: Report,
) -> set[str]:
    volumes = pod_spec.get("volumes")
    if volumes is None:
        return set()
    if not isinstance(volumes, list):
        report.fail(path, "spec.template.spec.volumes", "must be a list")
        return set()
    names: set[str] = set()
    for index, volume in enumerate(volumes):
        where = f"spec.template.spec.volumes[{index}]"
        if not isinstance(volume, dict):
            report.fail(path, where, "must be a mapping")
            continue
        name = volume.get("name")
        if not isinstance(name, str) or not name:
            report.fail(
                path, f"{where}.name", f"must be a non-empty string, is {shown(name)}"
            )
            continue
        if name in names:
            report.fail(
                path, f"{where}.name", f"{name!r} is defined by an earlier volume"
            )
        names.add(name)
        claim = volume.get("persistentVolumeClaim")
        if claim is None:
            continue
        claim_name = claim.get("claimName") if isinstance(claim, dict) else None
        if not isinstance(claim_name, str) or not claim_name:
            report.fail(
                path,
                f"{where}.persistentVolumeClaim.claimName",
                f"must name a PersistentVolumeClaim, is {shown(claim_name)}",
            )
            continue
        declared = sorted(
            name for claim_namespace, name in claims if claim_namespace == namespace
        )
        report.check(
            path,
            f"{where}.persistentVolumeClaim.claimName",
            (namespace, claim_name) in claims,
            f"names no PersistentVolumeClaim in namespace {namespace!r}; "
            f"declared: {declared if declared else 'none'}",
        )
    return names


def validate_mounts(
    path: Path,
    prefix: str,
    container: dict[str, Any],
    volume_names: set[str],
    report: Report,
) -> None:
    mounts = container.get("volumeMounts")
    if mounts is None:
        return
    if not isinstance(mounts, list):
        report.fail(path, f"{prefix}.volumeMounts", "must be a list")
        return
    for index, mount in enumerate(mounts):
        where = f"{prefix}.volumeMounts[{index}]"
        if not isinstance(mount, dict):
            report.fail(path, where, "must be a mapping")
            continue
        name = mount.get("name")
        report.check(
            path,
            f"{where}.name",
            isinstance(name, str) and name in volume_names,
            f"names no volume in spec.template.spec.volumes; "
            f"declared: {sorted(volume_names) if volume_names else 'none'}",
        )
        mount_path = mount.get("mountPath")
        report.check(
            path,
            f"{where}.mountPath",
            isinstance(mount_path, str) and mount_path.startswith("/"),
            f"must be an absolute path, is {shown(mount_path)}",
        )


def validate_termination(
    path: Path, pod_spec: dict[str, Any], containers: list[Any], report: Report
) -> None:
    grace_text: Any = MISSING
    grace_field = "spec.template.spec.containers[0].args"
    for index, container in enumerate(containers):
        if not isinstance(container, dict):
            continue
        args = container.get("args")
        if isinstance(args, list):
            found = flag_value(args, "--shutdown-grace")
            if found is not MISSING:
                grace_text = found
                grace_field = f"spec.template.spec.containers[{index}].args"
                break

    if grace_text is MISSING:
        grace = DEFAULT_SHUTDOWN_GRACE
        grace_note = f"serve's default {grace:g}s, since no --shutdown-grace is passed"
    elif (
        isinstance(grace_text, str)
        and (parsed := parse_duration(grace_text)) is not None
    ):
        grace = parsed
        grace_note = f"--shutdown-grace {grace_text}"
    else:
        report.fail(
            path,
            grace_field,
            f"--shutdown-grace must be a Go duration such as 25s, is {shown(grace_text)}",
        )
        return

    termination = pod_spec.get("terminationGracePeriodSeconds", MISSING)
    if not is_int(termination) or termination < 1:
        report.fail(
            path,
            "spec.template.spec.terminationGracePeriodSeconds",
            f"must be a positive integer, is {shown(termination)}",
        )
        return
    required = grace + SETTLE_SECONDS
    report.check(
        path,
        "spec.template.spec.terminationGracePeriodSeconds",
        termination >= required,
        f"is {termination}s, below the {required:g}s this Deployment needs ({grace_note} plus "
        f"{SETTLE_SECONDS:g}s settle); the kubelet sends SIGKILL first, so the drain is never reached",
    )


def validate_pdb(
    path: Path,
    budget: dict[str, Any],
    deployments: list[tuple[Path, dict[str, Any]]],
    report: Report,
) -> None:
    spec = budget.get("spec")
    match_labels = mapping_at(spec, "selector", "matchLabels")
    if not match_labels:
        report.fail(path, "spec.selector.matchLabels", "must be a non-empty mapping")
        return
    if mapping_at(spec, "selector", "matchExpressions") is not None:
        report.fail(
            path,
            "spec.selector.matchExpressions",
            "is not supported by this check; express the selector as matchLabels",
        )
    namespace = namespace_of(budget)
    candidates = [
        deployment
        for _, deployment in deployments
        if namespace_of(deployment) == namespace
    ]
    if not candidates:
        report.fail(
            path,
            "metadata.namespace",
            f"is {namespace!r}, but no Deployment is defined in that namespace",
        )
        return
    for candidate in candidates:
        pod_labels = (
            mapping_at(candidate, "spec", "template", "metadata", "labels") or {}
        )
        if all(
            pod_labels.get(key, MISSING) == value for key, value in match_labels.items()
        ):
            report.assertions += 1
            return
    candidate_name = value_at(candidates[0], "metadata.name")
    pod_labels = (
        mapping_at(candidates[0], "spec", "template", "metadata", "labels") or {}
    )
    for key in sorted(match_labels):
        want = match_labels[key]
        got = pod_labels.get(key, MISSING)
        if got != want:
            report.fail(
                path,
                f"spec.selector.matchLabels.{key}",
                f"is {shown(want)}, but Deployment {candidate_name!r} pod template labels give "
                f"{key}={shown(got)}; no Deployment in namespace {namespace!r} matches the whole selector",
            )


def validate_kustomization(
    path: Path, kustomization: dict[str, Any], report: Report
) -> None:
    resources = kustomization.get("resources")
    if not isinstance(resources, list) or not resources:
        report.fail(path, "resources", "must list at least one manifest")
        return
    for index, resource in enumerate(resources):
        where = f"resources[{index}]"
        if not isinstance(resource, str) or not resource:
            report.fail(path, where, f"must be a path string, is {shown(resource)}")
            continue
        if "://" in resource or resource.startswith("git@"):
            # kustomize fetches a remote ref at apply time; there is no local file to prove.
            report.assertions += 1
            continue
        target = (path.parent / resource).resolve()
        exists = target.is_file() or (
            target.is_dir() and (target / "kustomization.yaml").is_file()
        )
        report.check(
            path,
            where,
            exists,
            f"{resource!r} does not exist as a file or kustomization directory at {display(target)}",
        )


OVERLAYS_DIR = KUBERNETES_DIR / "overlays"
GPU_RESOURCE = "nvidia.com/gpu"
# The image every GPU overlay renders, produced by gpu-common's images transformer. It is the one
# Dockerfile.gpu builds; `dev` is a local build tag rather than a release, because no GPU image
# has been published. A cluster replaces it with the tag or digest it built and pushed
# (docs/deployment.md, "The GPU image").
GPU_IMAGE = "ghcr.io/pplmx/orbix-gpu:dev"

# What each directory under deploy/kubernetes/overlays must render to. `flags` is the complete
# GPU/parallel flag set the container args must carry; gpu-common carries none. `gpus` None marks
# the shared fragment, replicas None says the directory keeps the base's replica count. `zero_surge`
# is the rollout rule for a pool sized exactly to the overlay: a maxSurge pod would need a GPU the
# pool does not have.
OVERLAY_MATRIX: dict[str, dict[str, Any]] = {
    "gpu-common": {
        "gpus": None,
        "replicas": None,
        "flags": {},
        "zero_surge": False,
    },
    "gpu": {
        "gpus": 1,
        "replicas": 2,
        "flags": {"gpu-device": "0", "gpu-fast": True, "gpu-full": True},
        "zero_surge": False,
    },
    "gpu-dp": {
        "gpus": 1,
        "replicas": 4,
        "flags": {"gpu-device": "0", "gpu-fast": True, "gpu-full": True},
        "zero_surge": True,
    },
    "gpu-pp4": {
        "gpus": 4,
        "replicas": 1,
        "flags": {
            "gpu-devices": "0,1,2,3",
            "parallel": "pp",
            "gpu-fast": True,
            "gpu-full": True,
            "workers": "32",
        },
        "zero_surge": True,
    },
    "gpu-tp2": {
        "gpus": 2,
        "replicas": 1,
        "flags": {
            "gpu-devices": "0,1",
            "parallel": "tp",
            "gpu-fast": True,
            "gpu-full": True,
        },
        "zero_surge": True,
    },
    "gpu-ep2": {
        "gpus": 2,
        "replicas": 1,
        "flags": {
            "gpu-devices": "0,1",
            "parallel": "ep",
            "gpu-fast": True,
        },
        "zero_surge": True,
    },
    "gpu-dcp2": {
        "gpus": 2,
        "replicas": 1,
        "flags": {
            "gpu-devices": "0,1",
            "parallel": "dcp",
            "gpu-fast": True,
            "gpu-full": True,
        },
        "zero_surge": True,
    },
}

# The flags this check owns. --workers is here because the matrix fixes it for PP4; every other
# flag is inherited from the base Deployment and is not this matrix's contract.
GPU_FLAGS = ("gpu-device", "gpu-devices", "parallel", "gpu-fast", "gpu-full", "workers")

# MaxDeviceSequences in internal/llama/gpu.go: the single-device whole-layer path and every
# non-EP parallel path own this many device KV slots, and engine.New refuses a larger
# --max-active before it loads a checkpoint.
DEVICE_KV_SLOTS = 8


def object_name(document: dict[str, Any]) -> str:
    name = value_at(document, "metadata.name")
    return name if isinstance(name, str) else ""


def object_key(document: dict[str, Any]) -> tuple[str, str]:
    kind = document.get("kind")
    return (kind if isinstance(kind, str) else "", object_name(document))


def select_target(
    objects: dict[tuple[str, str], dict[str, Any]], target: Any
) -> list[dict[str, Any]]:
    """The manifests a kustomize patch target selects; no target selects everything."""
    if not isinstance(target, dict):
        return list(objects.values())
    kind = target.get("kind")
    name = target.get("name")
    group = target.get("group", "")
    version = target.get("version")
    selected = []
    for document in objects.values():
        if isinstance(kind, str) and document.get("kind") != kind:
            continue
        if isinstance(name, str) and object_name(document) != name:
            continue
        api_version = document.get("apiVersion")
        api_version = api_version if isinstance(api_version, str) else ""
        if isinstance(group, str) and group:
            if not api_version.startswith(group + "/"):
                continue
            if isinstance(version, str) and version and api_version.split("/", 1)[1] != version:
                continue
        elif "/" in api_version:
            continue
        selected.append(document)
    return selected


def parse_index(part: str) -> int | None:
    """A JSON pointer array index: digits only, so '-1' or '+1' is not one."""
    if not part.isdigit():
        return None
    return int(part)


def apply_json6902(document: dict[str, Any], operation: Any) -> str | None:
    """Apply one JSON6902 operation in place; return the failure, or None on success."""
    if not isinstance(operation, dict):
        return f"is {type(operation).__name__}, not a mapping"
    op = operation.get("op")
    if op not in ("add", "remove", "replace", "test"):
        return f"op {op!r} is not supported by this check"
    pointer = operation.get("path")
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        return f"path {pointer!r} is not a JSON6902 pointer"
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
    parent: Any = document
    for part in parts[:-1]:
        if isinstance(parent, list):
            index = parse_index(part)
            if index is None or index >= len(parent):
                return f"path {pointer!r} does not exist"
            parent = parent[index]
        elif isinstance(parent, dict):
            if part not in parent:
                return f"path {pointer!r} does not exist"
            parent = parent[part]
        else:
            return f"path {pointer!r} does not exist"
    key = parts[-1]
    value = copy.deepcopy(operation.get("value"))
    if op == "test":
        if isinstance(parent, dict):
            actual = parent.get(key, MISSING)
        elif isinstance(parent, list) and parse_index(key) is not None:
            index = parse_index(key)
            actual = parent[index] if index is not None and index < len(parent) else MISSING
        else:
            actual = MISSING
        return None if actual == value else f"path {pointer!r} holds {shown(actual)}, not {shown(value)}"
    if op == "remove":
        if isinstance(parent, dict):
            if key not in parent:
                return f"path {pointer!r} does not exist"
            del parent[key]
            return None
        if isinstance(parent, list):
            index = parse_index(key)
            if index is None or index >= len(parent):
                return f"path {pointer!r} does not exist"
            del parent[index]
            return None
        return f"path {pointer!r} does not exist"
    if op == "replace":
        if isinstance(parent, dict):
            if key not in parent:
                return f"path {pointer!r} does not exist, so there is nothing to replace"
            parent[key] = value
            return None
        if isinstance(parent, list):
            index = parse_index(key)
            if index is None or index >= len(parent):
                return f"path {pointer!r} does not exist, so there is nothing to replace"
            parent[index] = value
            return None
        return f"path {pointer!r} does not exist, so there is nothing to replace"
    if isinstance(parent, dict):
        parent[key] = value
        return None
    if isinstance(parent, list):
        if key == "-":
            parent.append(value)
            return None
        index = parse_index(key)
        if index is None or index > len(parent):
            return f"path {pointer!r} is not an appendable array index"
        parent.insert(index, value)
        return None
    return f"path {pointer!r} has no parent that can hold a value"


def split_image(reference: str) -> tuple[str, str, str]:
    """Split an image reference into repository, tag and digest; missing parts are ''."""
    digest = ""
    if "@" in reference:
        reference, digest = reference.split("@", 1)
    tag = ""
    slash = reference.rfind("/")
    colon = reference.rfind(":")
    if colon > slash:
        reference, tag = reference[:colon], reference[colon + 1 :]
    return reference, tag, digest


def apply_images_transformer(
    path: Path,
    kustomization: dict[str, Any],
    objects: dict[tuple[str, str], dict[str, Any]],
    report: Report,
) -> None:
    """Apply the kustomize `images` transformer, which renames container images."""
    images = kustomization.get("images")
    if images is None:
        return
    if not isinstance(images, list):
        report.fail(path, "images", "must be a list")
        return
    for index, entry in enumerate(images):
        where = f"images[{index}]"
        if not isinstance(entry, dict):
            report.fail(path, where, "must be a mapping")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            report.fail(path, f"{where}.name", f"must be a non-empty string, is {shown(name)}")
            continue
        new_name = entry.get("newName", name)
        if not isinstance(new_name, str) or not new_name:
            report.fail(path, f"{where}.newName", f"must be a non-empty string, is {shown(new_name)}")
            continue
        new_tag = entry.get("newTag")
        if new_tag is not None and (not isinstance(new_tag, str) or not new_tag):
            report.fail(path, f"{where}.newTag", f"must be a non-empty string, is {shown(new_tag)}")
            continue
        digest = entry.get("digest")
        if digest is not None and (not isinstance(digest, str) or not digest.startswith("sha256:")):
            report.fail(path, f"{where}.digest", f"must be a sha256 digest, is {shown(digest)}")
            continue
        replaced = 0
        for document in objects.values():
            if document.get("kind") != "Deployment":
                continue
            pod = mapping_at(document, "spec", "template", "spec") or {}
            containers = pod.get("containers")
            if not isinstance(containers, list):
                continue
            for container in containers:
                if not isinstance(container, dict):
                    continue
                current = container.get("image")
                if not isinstance(current, str):
                    continue
                repository, tag, current_digest = split_image(current)
                if repository != name:
                    continue
                rebuilt = new_name
                if isinstance(digest, str) and digest:
                    rebuilt += "@" + digest
                elif isinstance(new_tag, str) and new_tag:
                    rebuilt += ":" + new_tag
                elif tag:
                    rebuilt += ":" + tag
                if not (isinstance(digest, str) and digest) and current_digest:
                    rebuilt += "@" + current_digest
                container["image"] = rebuilt
                replaced += 1
        report.check(
            path,
            f"{where}.name",
            replaced > 0,
            f"images entry {name!r} matches no container in the composed Deployment",
        )


def read_patch_operations(path: Path, report: Report) -> list[dict[str, Any]]:
    """Read a kustomize JSON6902 patch file, which is a list rather than a Kubernetes object."""
    report.note(path)
    try:
        documents = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    except OSError as exc:
        report.fail(path, "<file>", f"cannot be read: {exc}")
        return []
    except yaml.YAMLError as exc:
        report.fail(path, "<document>", f"is not valid YAML: {exc}")
        return []
    operations: list[dict[str, Any]] = []
    for index, document in enumerate(documents):
        if document is None:
            continue
        candidates = document if isinstance(document, list) else [document]
        if not isinstance(document, list) and not isinstance(document, dict):
            report.fail(path, f"document {index}", "must be a list of patch operations")
            continue
        for operation in candidates:
            if not isinstance(operation, dict):
                report.fail(path, f"document {index}", "contains a non-mapping operation")
                continue
            operations.append(operation)
    if not operations:
        report.fail(path, "<document>", "contains no patch operations")
    return operations


def compose_overlay(
    directory: Path,
    base_objects: dict[tuple[str, str], dict[str, Any]],
    report: Report,
    stack: tuple[Path, ...] = (),
) -> dict[tuple[str, str], dict[str, Any]]:
    """Render one overlay the way kustomize would: resources first, then images, then patches.

    Only the subset this repository uses is implemented -- resources, patches with a target,
    the images transformer, JSON6902 add/remove/replace -- because the point is to assert the
    rendered pod spec, not to be a second kustomize. A field the renderer meets but does not
    understand is reported as a failure instead of being ignored.
    """
    kustomization_path = directory / "kustomization.yaml"
    if not kustomization_path.is_file():
        report.fail(kustomization_path, "<file>", "overlay kustomization is missing")
        return {}
    kustomizations = [
        document
        for document in read_documents(kustomization_path, report)
        if document.get("kind") == "Kustomization"
    ]
    if not kustomizations:
        report.fail(kustomization_path, "kind", "must define one Kustomization")
        return {}
    kustomization = kustomizations[0]
    validate_kustomization(kustomization_path, kustomization, report)
    for field in ("configMapGenerator", "secretGenerator", "helmCharts", "components"):
        if field in kustomization:
            report.fail(
                kustomization_path,
                field,
                "is not implemented by this check; add it to compose_overlay before using it",
            )
    objects: dict[tuple[str, str], dict[str, Any]] = {}
    resources = kustomization.get("resources")
    if not isinstance(resources, list) or not resources:
        report.fail(kustomization_path, "resources", "must list at least one manifest")
        return objects
    for resource in resources:
        if not isinstance(resource, str) or not resource:
            continue
        target = (directory / resource).resolve()
        if target == KUBERNETES_BASE_DIR.resolve():
            objects.update(copy.deepcopy(base_objects))
        elif (target / "kustomization.yaml").is_file():
            if target in stack:
                report.fail(
                    kustomization_path,
                    "resources",
                    f"{resource!r} makes the overlay graph cyclic",
                )
                continue
            objects.update(compose_overlay(target, base_objects, report, stack + (directory,)))
        elif target.is_file():
            for document in read_documents(target, report):
                kind = check_metadata(target, document, report)
                if kind is not None:
                    objects[object_key(document)] = document
        # A missing target was already reported by validate_kustomization.
    apply_images_transformer(kustomization_path, kustomization, objects, report)
    apply_overlay_patches(kustomization_path, kustomization, objects, report)
    return objects


def apply_overlay_patches(
    path: Path,
    kustomization: dict[str, Any],
    objects: dict[tuple[str, str], dict[str, Any]],
    report: Report,
) -> None:
    patches = kustomization.get("patches")
    if patches is None:
        return
    if not isinstance(patches, list):
        report.fail(path, "patches", "must be a list")
        return
    for index, entry in enumerate(patches):
        where = f"patches[{index}]"
        if not isinstance(entry, dict):
            report.fail(path, where, "must be a mapping")
            continue
        operations: list[dict[str, Any]] = []
        if "path" in entry:
            patch_path = (path.parent / str(entry["path"])).resolve()
            if not patch_path.is_file():
                report.fail(path, f"{where}.path", f"{display(patch_path)} does not exist")
                continue
            operations = read_patch_operations(patch_path, report)
        elif "patch" in entry:
            try:
                parsed = list(yaml.safe_load_all(str(entry["patch"])))
            except yaml.YAMLError as exc:
                report.fail(path, f"{where}.patch", f"is not valid YAML: {exc}")
                continue
            for document in parsed:
                if isinstance(document, list):
                    operations.extend(item for item in document if isinstance(item, dict))
                elif isinstance(document, dict):
                    operations.append(document)
        else:
            report.fail(path, where, "must define path or patch")
            continue
        selected = select_target(objects, entry.get("target"))
        report.check(
            path,
            f"{where}.target",
            bool(selected),
            "selects no manifest in the composed overlay",
        )
        for document in selected:
            for op_index, operation in enumerate(operations):
                failure = apply_json6902(document, operation)
                report.check(
                    path,
                    f"{where}.operations[{op_index}]",
                    failure is None,
                    f"{operation.get('op')} {operation.get('path')!r} did not apply: {failure}",
                )


def gpu_flag_values(args: list[Any]) -> dict[str, Any]:
    """The GPU/parallel flags in an args list, normalized to flag name -> value."""
    values: dict[str, Any] = {}
    for name in ("gpu-device", "gpu-devices", "parallel", "workers"):
        value = flag_value(args, "--" + name)
        if value is not MISSING:
            values[name] = value
    for name in ("gpu-fast", "gpu-full"):
        if any(
            isinstance(argument, str)
            and (argument == "--" + name or argument.startswith("--" + name + "="))
            for argument in args
        ):
            values[name] = True
    return values


def as_int(value: Any) -> int | None:
    if is_int(value):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def validate_overlay_matrix(
    path: Path,
    name: str,
    expected: dict[str, Any],
    deployment: dict[str, Any],
    report: Report,
) -> None:
    spec = mapping_at(deployment, "spec") or {}
    pod = mapping_at(spec, "template", "spec") or {}
    containers = pod.get("containers")
    container = (
        containers[0]
        if isinstance(containers, list) and containers and isinstance(containers[0], dict)
        else {}
    )
    args = container.get("args")
    args = args if isinstance(args, list) else []
    report.check(
        path,
        "spec.template.spec.containers[0].args",
        bool(args) and args[0] == "serve",
        f"must start with the entrypoint's subcommand 'serve', is {shown(args[:1])}",
    )

    flags = gpu_flag_values(args)
    report.check(
        path,
        "gpu flags",
        flags == expected["flags"],
        f"renders {shown(flags)}, the matrix in docs/deployment.md says {shown(expected['flags'])}",
    )
    report.check(
        path,
        "--gpu-device vs --gpu-devices",
        not ("gpu-device" in flags and "gpu-devices" in flags),
        "are mutually exclusive; serve refuses a command that passes both",
    )
    parallel = flags.get("parallel")
    if parallel is not None:
        report.check(
            path,
            "--parallel",
            parallel in ("pp", "tp", "ep", "dcp"),
            f"is {shown(parallel)}; serve accepts pp, tp, ep or dcp",
        )
        report.check(
            path,
            "--parallel",
            "gpu-devices" in flags,
            "requires --gpu-devices; serve refuses --parallel without it",
        )
        report.check(
            path,
            "--gpu-fast",
            flags.get("gpu-fast") is True,
            "every parallel mode runs its projections through cuBLAS and needs --gpu-fast",
        )
        if parallel == "ep":
            report.check(
                path,
                "--gpu-full",
                "gpu-full" not in flags,
                "EP keeps attention and the router on the CPU and the engine ignores --gpu-full; "
                "do not pass a flag that does not select anything",
            )
        else:
            report.check(
                path,
                "--gpu-full",
                flags.get("gpu-full") is True,
                f"--parallel {parallel} needs --gpu-full; serve refuses the combination otherwise",
            )
    elif "gpu-full" in flags:
        report.check(
            path,
            "--gpu-full",
            flags.get("gpu-fast") is True,
            "requires --gpu-fast",
        )

    devices = flags.get("gpu-devices")
    gpus = expected["gpus"]
    if isinstance(devices, str):
        fields = devices.split(",")
        parsed = [as_int(field) for field in fields]
        invalid = [field for field, value in zip(fields, parsed) if value is None or value < 0]
        report.check(
            path,
            "--gpu-devices",
            not invalid,
            f"must be comma-separated non-negative device indices, has {shown(invalid)}",
        )
        report.check(
            path,
            "--gpu-devices",
            gpus is not None and len(parsed) == gpus,
            f"lists {len(parsed)} device(s), but the pod requests {gpus} nvidia.com/gpu",
        )
        report.check(
            path,
            "--gpu-devices",
            len(set(parsed)) == len(parsed),
            f"repeats a device: {shown(devices)}",
        )

    resources = container.get("resources")
    resources = resources if isinstance(resources, dict) else {}
    request = (resources.get("requests") or {}).get(GPU_RESOURCE, MISSING)
    limit = (resources.get("limits") or {}).get(GPU_RESOURCE, MISSING)
    if gpus is None:
        report.check(
            path,
            f"resources.{GPU_RESOURCE}",
            request is MISSING and limit is MISSING,
            "the shared fragment must not request a GPU; the concrete overlay decides the count",
        )
    else:
        report.check(
            path,
            f"resources.requests.{GPU_RESOURCE}",
            as_int(request) == gpus,
            f"is {shown(request)}, matrix says {gpus}",
        )
        report.check(
            path,
            f"resources.limits.{GPU_RESOURCE}",
            as_int(limit) == gpus,
            f"is {shown(limit)}; an extended resource must have limit == request == {gpus}",
        )

    replicas = spec.get("replicas", 1)
    if expected["replicas"] is not None:
        report.check(
            path,
            "spec.replicas",
            replicas == expected["replicas"],
            f"is {shown(replicas)}, matrix says {expected['replicas']}",
        )
    rolling = mapping_at(spec, "strategy", "rollingUpdate") or {}
    if expected["zero_surge"]:
        report.check(
            path,
            "spec.strategy.rollingUpdate.maxSurge",
            rolling.get("maxSurge", MISSING) == 0,
            "must be 0: a surge pod needs one more GPU than the overlay's replica count",
        )
        report.check(
            path,
            "spec.strategy.rollingUpdate.maxUnavailable",
            rolling.get("maxUnavailable", MISSING) == 1,
            "must be 1 so a rollout can still make progress with maxSurge: 0",
        )

    report.check(
        path,
        "spec.template.spec.runtimeClassName",
        pod.get("runtimeClassName") == "nvidia",
        "must be nvidia so the device plugin injects the driver",
    )
    node_selector = pod.get("nodeSelector")
    report.check(
        path,
        "spec.template.spec.nodeSelector",
        isinstance(node_selector, dict) and bool(node_selector),
        "must carry a non-empty GPU-node selector placeholder (replace the key for the cluster)",
    )
    tolerations = pod.get("tolerations")
    has_gpu_toleration = isinstance(tolerations, list) and any(
        isinstance(item, dict)
        and item.get("key") == "nvidia.com/gpu"
        and item.get("operator") == "Exists"
        for item in tolerations
    )
    report.check(
        path,
        "spec.template.spec.tolerations",
        has_gpu_toleration,
        "must tolerate nvidia.com/gpu so the pod can land on a tainted GPU node",
    )
    report.check(
        path,
        "spec.template.spec.containers[0].image",
        container.get("image") == GPU_IMAGE,
        f"must be {GPU_IMAGE}, the Dockerfile.gpu image; the distroless base image has neither "
        "libcublas nor libnccl",
    )

    max_active = as_int(flag_value(args, "--max-active"))
    if (
        max_active is not None
        and (parallel is not None or "gpu-full" in flags)
        and parallel != "ep"
    ):
        report.check(
            path,
            "--max-active",
            max_active <= DEVICE_KV_SLOTS,
            f"is {max_active}, but the device paths own {DEVICE_KV_SLOTS} KV slots; "
            "engine.New refuses a larger --max-active",
        )


def validate_overlay_pdb(
    path: Path,
    deployment: dict[str, Any],
    objects: dict[tuple[str, str], dict[str, Any]],
    report: Report,
) -> None:
    budget = next(
        (document for document in objects.values() if document.get("kind") == "PodDisruptionBudget"),
        None,
    )
    if budget is None:
        report.fail(path, "PodDisruptionBudget", "composing the overlay produced no PDB")
        return
    validate_pdb(path, budget, [(path, deployment)], report)
    spec = mapping_at(budget, "spec") or {}
    replicas = (mapping_at(deployment, "spec") or {}).get("replicas", 1)
    replicas = replicas if is_int(replicas) else 1
    max_unavailable = spec.get("maxUnavailable", MISSING)
    min_available = spec.get("minAvailable", MISSING)
    allowed = False
    if is_int(max_unavailable):
        allowed = max_unavailable >= 1
    elif is_int(min_available):
        allowed = min_available < replicas
    report.check(
        path,
        "PodDisruptionBudget.spec",
        allowed,
        f"with {replicas} replica(s) and {shown(spec)} every voluntary eviction is refused; "
        "a single-replica overlay needs maxUnavailable: 1",
    )


def validate_overlay_service(
    path: Path,
    deployment: dict[str, Any],
    objects: dict[tuple[str, str], dict[str, Any]],
    report: Report,
) -> None:
    service = next(
        (document for document in objects.values() if document.get("kind") == "Service"),
        None,
    )
    if service is None:
        report.fail(path, "Service", "composing the overlay produced no Service")
        return
    service_spec = mapping_at(service, "spec") or {}
    selector = service_spec.get("selector")
    report.check(
        path,
        "Service.spec.type",
        service_spec.get("type") == "ClusterIP",
        f"must stay ClusterIP, is {shown(service_spec.get('type'))}",
    )
    pod_labels = mapping_at(deployment, "spec", "template", "metadata", "labels") or {}
    selector = selector if isinstance(selector, dict) and selector else {}
    report.check(
        path,
        "Service.spec.selector",
        bool(selector)
        and all(pod_labels.get(key, MISSING) == value for key, value in selector.items()),
        f"{shown(selector)} matches no pod label set {shown(pod_labels)}; the Service would "
        "balance over no pod at all",
    )
    pod = mapping_at(deployment, "spec", "template", "spec") or {}
    containers = pod.get("containers")
    container = containers[0] if isinstance(containers, list) and containers else {}
    container = container if isinstance(container, dict) else {}
    ports = container.get("ports")
    port_names = {
        port.get("name")
        for port in ports if isinstance(port, dict) and isinstance(port.get("name"), str)
    } if isinstance(ports, list) else set()
    ports = service_spec.get("ports")
    if isinstance(ports, list) and ports:
        target = ports[0].get("targetPort") if isinstance(ports[0], dict) else None
        report.check(
            path,
            "Service.spec.ports[0].targetPort",
            isinstance(target, str) and target in port_names,
            f"is {shown(target)}, which names none of the container ports {sorted(port_names)}",
        )


def validate_gpu_overlays(
    report: Report, base_objects: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """Compose every overlay and assert the GPU matrix this repository ships."""
    if not OVERLAYS_DIR.is_dir():
        report.fail(OVERLAYS_DIR, "<directory>", "contains no overlays")
        return
    overlay_dirs = sorted(path for path in OVERLAYS_DIR.iterdir() if path.is_dir())
    names = {path.name for path in overlay_dirs}
    for missing in sorted(set(OVERLAY_MATRIX) - names):
        report.fail(
            OVERLAYS_DIR,
            "<directory>",
            f"OVERLAY_MATRIX names {missing!r}, but deploy/kubernetes/overlays has no such directory",
        )
    claims = {
        (namespace_of(document), object_name(document))
        for document in base_objects.values()
        if document.get("kind") == "PersistentVolumeClaim"
    }
    for directory in overlay_dirs:
        expected = OVERLAY_MATRIX.get(directory.name)
        report.check(
            OVERLAYS_DIR,
            f"overlays/{directory.name}",
            expected is not None,
            "is not listed in OVERLAY_MATRIX; add its expected GPU count, replicas and flags",
        )
        if expected is None:
            continue
        kustomization_path = directory / "kustomization.yaml"
        objects = compose_overlay(directory, base_objects, report)
        deployments = [
            document for document in objects.values() if document.get("kind") == "Deployment"
        ]
        deployment = next(
            (document for document in deployments if object_name(document) == "orbix"),
            None,
        )
        if deployment is None:
            report.fail(
                kustomization_path,
                "Deployment",
                "composing the overlay produced no orbix Deployment",
            )
            continue
        validate_deployment(kustomization_path, deployment, claims, report)
        validate_overlay_matrix(kustomization_path, directory.name, expected, deployment, report)
        validate_overlay_pdb(kustomization_path, deployment, objects, report)
        validate_overlay_service(kustomization_path, deployment, objects, report)


def validate_prometheus(report: Report) -> None:
    files = sorted(PROMETHEUS_DIR.glob("*.yml"))
    if not files:
        report.fail(PROMETHEUS_DIR, "<directory>", "contains no *.yml rule files")
        return
    for path in files:
        for document in read_documents(path, report):
            groups = document.get("groups")
            if not isinstance(groups, list) or not groups:
                report.fail(path, "groups", "must be a non-empty list of rule groups")
                continue
            owners: dict[str, int] = {}
            for group_index, group in enumerate(groups):
                where = f"groups[{group_index}]"
                if not isinstance(group, dict):
                    report.fail(path, where, "must be a mapping")
                    continue
                name = group.get("name")
                if not isinstance(name, str) or not name:
                    report.fail(
                        path,
                        f"{where}.name",
                        f"must be a non-empty string, is {shown(name)}",
                    )
                elif name in owners:
                    report.fail(
                        path,
                        f"{where}.name",
                        f"{name!r} is already defined in this file at groups[{owners[name]}]",
                    )
                else:
                    owners[name] = group_index
                rules = group.get("rules")
                if not isinstance(rules, list) or not rules:
                    report.fail(path, f"{where}.rules", "must be a non-empty list")
                    continue
                for rule_index, rule in enumerate(rules):
                    validate_rule(path, f"{where}.rules[{rule_index}]", rule, report)


def validate_rule(path: Path, where: str, rule: Any, report: Report) -> None:
    if not isinstance(rule, dict):
        report.fail(path, where, "must be a mapping")
        return
    expression = rule.get("expr")
    report.check(
        path,
        f"{where}.expr",
        isinstance(expression, str) and bool(expression.strip()),
        f"must be a non-empty PromQL expression, is {shown(expression)}",
    )
    has_alert = "alert" in rule
    has_record = "record" in rule
    report.check(
        path,
        where,
        has_alert != has_record,
        "must define exactly one of alert or record",
    )
    if has_alert:
        alert = rule.get("alert")
        report.check(
            path,
            f"{where}.alert",
            isinstance(alert, str) and bool(alert),
            f"must be a non-empty string, is {shown(alert)}",
        )
    for section in ("labels", "annotations"):
        value = rule.get(section, MISSING)
        if value is not MISSING and not isinstance(value, dict):
            report.fail(path, f"{where}.{section}", "must be a mapping")


def main() -> int:
    report = Report()
    base_objects, _ = validate_kubernetes(report)
    validate_gpu_overlays(report, base_objects)
    validate_prometheus(report)

    if report.failures:
        for failure in report.failures:
            print(f"validate_deploy: {failure}", file=sys.stderr)
        print(
            f"validate_deploy: {len(report.failures)} failure(s) in "
            f"{len(report.failed_files)} of {len(report.files)} files",
            file=sys.stderr,
        )
        return 1

    for path in report.files:
        print(f"{display(path)}: ok")
    print(
        f"validate_deploy: {len(report.files)} files, {report.assertions} checks passed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
