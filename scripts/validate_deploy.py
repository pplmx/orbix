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


def validate_kubernetes(report: Report) -> None:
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


GPU_OVERLAY_DIR = KUBERNETES_DIR / "overlays" / "gpu"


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
        if isinstance(document, list):
            candidates = document
        elif isinstance(document, dict):
            candidates = [document]
        else:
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


def patch_operation(
    operations: list[dict[str, Any]], path: str
) -> dict[str, Any] | None:
    for operation in operations:
        if operation.get("path") == path:
            return operation
    return None


def validate_gpu_overlay(report: Report) -> None:
    """Assert the GPU overlay carries the fields a GPU pod needs and inherits the base ones."""
    kustomization_path = GPU_OVERLAY_DIR / "kustomization.yaml"
    patch_path = GPU_OVERLAY_DIR / "gpu-patch.yaml"
    if not kustomization_path.is_file():
        report.fail(kustomization_path, "<file>", "the GPU overlay kustomization is missing")
        return
    if not patch_path.is_file():
        report.fail(patch_path, "<file>", "the GPU overlay patch is missing")
        return

    kustomization: dict[str, Any] | None = None
    for document in read_documents(kustomization_path, report):
        if document.get("kind") == "Kustomization":
            kustomization = document
            break
    if kustomization is None:
        report.fail(kustomization_path, "kind", "must define one Kustomization")
        return
    validate_kustomization(kustomization_path, kustomization, report)
    resources = kustomization.get("resources")
    report.check(
        kustomization_path,
        "resources",
        isinstance(resources, list) and "../../base" in resources,
        "must include ../../base so the GPU variant inherits the base Service, "
        "PDB, volume and securityContext instead of duplicating them",
    )

    patches = kustomization.get("patches")
    if not isinstance(patches, list) or not patches:
        report.fail(kustomization_path, "patches", "must define the GPU patch")
        return
    patch_entry = next(
        (item for item in patches if isinstance(item, dict) and item.get("path") == "gpu-patch.yaml"),
        None,
    )
    report.check(
        kustomization_path,
        "patches[0].path",
        patch_entry is not None,
        "must reference gpu-patch.yaml",
    )
    if patch_entry is None:
        return
    target = patch_entry.get("target")
    report.check(
        kustomization_path,
        "patches[0].target",
        isinstance(target, dict)
        and target.get("kind") == "Deployment"
        and target.get("name") == "orbix",
        "must target the base orbix Deployment",
    )

    operations = read_patch_operations(patch_path, report)

    runtime_class = patch_operation(operations, "/spec/template/spec/runtimeClassName")
    report.check(
        patch_path,
        "runtimeClassName",
        runtime_class is not None and runtime_class.get("value") == "nvidia",
        "must set runtimeClassName to nvidia so the device plugin can inject the driver",
    )

    selector = patch_operation(operations, "/spec/template/spec/nodeSelector")
    selector_value = selector.get("value") if selector is not None else None
    report.check(
        patch_path,
        "nodeSelector",
        isinstance(selector_value, dict) and bool(selector_value),
        "must carry a non-empty GPU-node selector placeholder (replace the key for the cluster)",
    )

    tolerations = patch_operation(operations, "/spec/template/spec/tolerations")
    toleration_value = tolerations.get("value") if tolerations is not None else None
    has_gpu_toleration = isinstance(toleration_value, list) and any(
        isinstance(item, dict)
        and item.get("key") == "nvidia.com/gpu"
        and item.get("operator") == "Exists"
        for item in toleration_value
    )
    report.check(
        patch_path,
        "tolerations",
        has_gpu_toleration,
        "must tolerate nvidia.com/gpu so the pod can land on a tainted GPU node",
    )

    request = patch_operation(
        operations,
        "/spec/template/spec/containers/0/resources/requests/nvidia.com~1gpu",
    )
    limit = patch_operation(
        operations,
        "/spec/template/spec/containers/0/resources/limits/nvidia.com~1gpu",
    )
    request_value = request.get("value") if request is not None else None
    limit_value = limit.get("value") if limit is not None else None
    report.check(
        patch_path,
        "resources.requests.nvidia.com/gpu",
        request_value == "1" and limit_value == "1",
        "must request and limit exactly one nvidia.com/gpu; an extended resource with "
        "request != limit is rejected by the API server",
    )

    arg_values = [
        operation.get("value")
        for operation in operations
        if operation.get("path") == "/spec/template/spec/containers/0/args/-"
    ]
    report.check(
        patch_path,
        "args",
        arg_values[-4:] == ["--gpu-device", "0", "--gpu-fast", "--gpu-full"],
        "must append --gpu-device 0, --gpu-fast and --gpu-full to the inherited args",
    )

    # The GPU overlay deliberately does not restate the base's securityContext or probes. Prove
    # that the base it inherits actually has the non-root/read-only and readiness fields the
    # deployment promises, rather than treating "not overridden" as "present".
    base_path = KUBERNETES_BASE_DIR / "deployment.yaml"
    base_deployment: dict[str, Any] | None = None
    for document in read_documents(base_path, report):
        if document.get("kind") == "Deployment":
            base_deployment = document
            break
    if base_deployment is None:
        report.fail(base_path, "kind", "must define the base Deployment")
    else:
        base_pod = mapping_at(base_deployment, "spec", "template", "spec") or {}
        pod_security = base_pod.get("securityContext")
        pod_security = pod_security if isinstance(pod_security, dict) else {}
        base_containers = base_pod.get("containers")
        base_container = (
            base_containers[0]
            if isinstance(base_containers, list)
            and base_containers
            and isinstance(base_containers[0], dict)
            else {}
        )
        container_security = base_container.get("securityContext")
        container_security = (
            container_security if isinstance(container_security, dict) else {}
        )
        report.check(
            base_path,
            "spec.template.spec.securityContext.runAsNonRoot",
            pod_security.get("runAsNonRoot") is True
            and pod_security.get("runAsUser") == 65534,
            "the GPU overlay inherits a non-root base; this base is not non-root (65534)",
        )
        report.check(
            base_path,
            "spec.template.spec.containers[0].securityContext.readOnlyRootFilesystem",
            container_security.get("readOnlyRootFilesystem") is True,
            "the GPU overlay inherits a read-only root filesystem; the base does not set one",
        )
        readiness = base_container.get("readinessProbe")
        readiness_path = (
            readiness.get("httpGet", {}).get("path")
            if isinstance(readiness, dict) and isinstance(readiness.get("httpGet"), dict)
            else None
        )
        report.check(
            base_path,
            "spec.template.spec.containers[0].readinessProbe.httpGet.path",
            readiness_path in PROBE_PATHS,
            f"the GPU overlay inherits readiness; the base path is {shown(readiness_path)}, "
            f"want one of {sorted(PROBE_PATHS)}",
        )

    inherited = ("securityContext", "startupProbe", "livenessProbe", "readinessProbe")
    for field in inherited:
        overridden = any(
            isinstance(operation.get("path"), str)
            and field in operation["path"]
            for operation in operations
        )
        report.check(
            patch_path,
            field,
            not overridden,
            f"must not override the base {field}; the GPU variant inherits the non-root/read-only "
            "securityContext and the probes the base manifest already validates",
        )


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
    validate_kubernetes(report)
    validate_gpu_overlay(report)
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
