#!/usr/bin/env python3
"""Soak a running orbix server with the transport mix a deployment sees.

The unit tests exercise one path at a time; this script keeps five paths in flight at once
against one engine, for long enough that leaks and drains show up:

  chat        a non-streaming /v1/chat/completions request
  sse         a streaming chat request read to [DONE]
  disconnect  a streaming request closed after its first data event
  json        a chat request with response_format: {"type": "json_object"}
  embeddings  /v1/embeddings with one input

It drives an already-running server; it does not start or stop one. The server needs a real
checkpoint for the generation shapes (the synthetic test fixtures finish too quickly to exercise
a disconnect or a queue), and the docs/deployment.md section "Soak and mixed load" shows the
serve command used for the recorded run.

Standard library only. At the end it reads /metrics with the same bearer token, waits for
orbix_requests_active and orbix_requests_queued to reach zero, and exits non-zero if any request
was outside 2xx, any transport or protocol check failed, any 5xx is visible in the server's own
status counter, or the engine did not drain. The early-disconnect requests are intentional: they
still receive 200 headers and are counted as 2xx; their cancelled sequences show up in
orbix_requests_finished_by_reason_total{reason="cancel"|"abandoned"}.

    python3 scripts/soak.py --addr http://127.0.0.1:8080 --api-key "$ORBIX_API_KEY" \
        --model qwen2.5-0.5b-instruct --duration 5m --concurrency 8 --max-tokens 64

Pass --pid <server pid> to sample RSS and thread count from /proc while the load runs; without
it the process section says "not sampled".
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import re
import shlex
import ssl
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

WORKLOADS = ("chat", "sse", "disconnect", "json", "embeddings")
CHAT_PROMPT = "Write one short sentence about the sea."
JSON_PROMPT = 'Return a JSON object with exactly one key "ok" whose value is true. Output only the object.'
EMBED_PROMPT = "The sea is calm today."


def parse_duration(text: str) -> float:
    """Parse 30s, 5m, 1h or a bare number of seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", text)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid duration {text!r}; use e.g. 30s, 5m, 1h"
        )
    value = float(match.group(1))
    unit = match.group(2)
    factor = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    seconds = value * factor
    if seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be positive")
    return seconds


def human_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    return f"{n / (1 << 10):.0f} KiB"


@dataclass
class Result:
    """One client request, whether it reached the server and what it showed."""

    workload: str
    status: int | None = None
    code: str = ""
    error: str = ""
    protocol: str = ""
    elapsed: float = 0.0
    disconnected: bool = False


@dataclass
class WorkloadStats:
    requests: int = 0
    ok: int = 0
    client: int = 0
    server: int = 0
    other: int = 0
    transport: int = 0
    protocol: int = 0
    disconnects: int = 0
    codes: Counter[str] = field(default_factory=Counter)
    errors: Counter[str] = field(default_factory=Counter)
    latencies: list[float] = field(default_factory=list)


class Stats:
    """Thread-safe aggregation of Result values."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, WorkloadStats] = {
            name: WorkloadStats() for name in WORKLOADS
        }

    def record(self, result: Result) -> None:
        with self._lock:
            row = self._rows[result.workload]
            row.requests += 1
            if result.status is None:
                row.transport += 1
                row.errors[result.error or "transport"] += 1
            else:
                if 200 <= result.status < 300:
                    row.ok += 1
                elif 400 <= result.status < 500:
                    row.client += 1
                elif 500 <= result.status < 600:
                    row.server += 1
                else:
                    row.other += 1
                if result.code:
                    row.codes[result.code] += 1
                if result.error:
                    row.errors[result.error] += 1
            if result.protocol:
                row.protocol += 1
                row.errors[result.protocol] += 1
            if result.disconnected:
                row.disconnects += 1
            if result.elapsed > 0:
                row.latencies.append(result.elapsed)

    def rows(self) -> dict[str, WorkloadStats]:
        with self._lock:
            return {
                name: WorkloadStats(
                    requests=r.requests,
                    ok=r.ok,
                    client=r.client,
                    server=r.server,
                    other=r.other,
                    transport=r.transport,
                    protocol=r.protocol,
                    disconnects=r.disconnects,
                    codes=r.codes.copy(),
                    errors=r.errors.copy(),
                    latencies=list(r.latencies),
                )
                for name, r in self._rows.items()
            }


class Client:
    """A small HTTP client that can stop reading a stream early."""

    def __init__(self, addr: str, api_key: str, timeout: float) -> None:
        if "://" not in addr:
            addr = "http://" + addr
        parts = urlsplit(addr)
        if parts.scheme not in ("http", "https"):
            raise ValueError(f"--addr must be http:// or https://, got {addr!r}")
        if not parts.hostname:
            raise ValueError(f"--addr has no host: {addr!r}")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.base = parts.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.ssl_context = (
            ssl.create_default_context() if parts.scheme == "https" else None
        )

    def _connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout, context=self.ssl_context
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _headers(self, json_body: bool) -> dict[str, str]:
        headers = {"Accept": "application/json", "Connection": "close"}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get(self, path: str) -> tuple[int, bytes]:
        conn = self._connection()
        try:
            conn.request("GET", self.base + path, headers=self._headers(False))
            response = conn.getresponse()
            body = response.read()
            return response.status, body
        finally:
            conn.close()

    def post(self, path: str, payload: dict[str, Any]) -> tuple[int, bytes, float]:
        start = time.monotonic()
        conn = self._connection()
        try:
            body = json.dumps(payload).encode()
            conn.request(
                "POST", self.base + path, body=body, headers=self._headers(True)
            )
            response = conn.getresponse()
            data = response.read()
            return response.status, data, time.monotonic() - start
        finally:
            conn.close()

    def stream(
        self, workload: str, payload: dict[str, Any], disconnect: bool
    ) -> Result:
        """Read an SSE response, optionally closing after the first data event."""
        start = time.monotonic()
        conn = self._connection()
        status: int | None = None
        try:
            body = json.dumps(payload).encode()
            conn.request(
                "POST",
                self.base + "/v1/chat/completions",
                body=body,
                headers=self._headers(True),
            )
            response = conn.getresponse()
            status = response.status
            if status != 200:
                data = response.read()
                return Result(
                    workload=workload,
                    status=status,
                    code=error_code(data),
                    error=error_summary(data),
                    elapsed=time.monotonic() - start,
                )
            saw_data = False
            saw_done = False
            while True:
                raw = response.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                event = line[len("data:") :].strip()
                if event == "[DONE]":
                    saw_done = True
                    break
                if not event:
                    continue
                saw_data = True
                if disconnect:
                    # Closing here is the load this workload exists to create. The status is
                    # already 200, so no HTTP error is expected on the client side.
                    return Result(
                        workload=workload,
                        status=status,
                        elapsed=time.monotonic() - start,
                        disconnected=True,
                    )
            elapsed = time.monotonic() - start
            if disconnect:
                return Result(
                    workload=workload,
                    status=status,
                    elapsed=elapsed,
                    protocol="stream ended before its first data event",
                )
            if not saw_data:
                return Result(
                    workload=workload,
                    status=status,
                    elapsed=elapsed,
                    protocol="stream produced no data",
                )
            if not saw_done:
                return Result(
                    workload=workload,
                    status=status,
                    elapsed=elapsed,
                    protocol="stream ended without [DONE]",
                )
            return Result(workload=workload, status=status, elapsed=elapsed)
        except Exception as exc:  # noqa: BLE001 -- a soak reports the transport failure
            return Result(
                workload=workload,
                status=status,
                elapsed=time.monotonic() - start,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            conn.close()


def error_code(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        code = error.get("code")
        return code if isinstance(code, str) else ""
    return ""


def error_summary(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return body[:160].decode("utf-8", "replace").strip()
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or "")[:200]
    return ""


def payload(workload: str, model: str, max_tokens: int) -> dict[str, Any]:
    if workload == "embeddings":
        return {"model": model, "input": [EMBED_PROMPT]}
    content = JSON_PROMPT if workload == "json" else CHAT_PROMPT
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if workload in ("sse", "disconnect"):
        body["stream"] = True
    if workload == "json":
        body["response_format"] = {"type": "json_object"}
    return body


def validate_body(workload: str, body: bytes) -> str:
    """Return a protocol error for a 2xx body, or the empty string."""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        return f"invalid JSON response: {exc}"
    if workload == "embeddings":
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or not data:
            return "embeddings response has no data"
        embedding = data[0].get("embedding") if isinstance(data[0], dict) else None
        if not isinstance(embedding, list) or not embedding:
            return "embeddings response has an empty vector"
        return ""
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return "chat response has no choices"
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return "chat response has no message"
    content = message.get("content")
    if not isinstance(content, str):
        return "chat response content is not a string"
    if workload == "json":
        try:
            json.loads(content)
        except ValueError as exc:
            return f"json_object content does not parse: {exc}"
    return ""


def request_once(client: Client, workload: str, model: str, max_tokens: int) -> Result:
    body = payload(workload, model, max_tokens)
    if workload in ("sse", "disconnect"):
        return client.stream(workload, body, disconnect=workload == "disconnect")
    path = "/v1/embeddings" if workload == "embeddings" else "/v1/chat/completions"
    try:
        status, data, elapsed = client.post(path, body)
    except Exception as exc:  # noqa: BLE001 -- a soak reports the transport failure
        return Result(workload=workload, error=f"{type(exc).__name__}: {exc}")
    result = Result(workload=workload, status=status, elapsed=elapsed)
    if 200 <= status < 300:
        result.protocol = validate_body(workload, data)
    else:
        result.code = error_code(data)
        result.error = error_summary(data)
    return result


def parse_metrics(text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Parse the exposition into (name, sorted labels) -> value.

    Only the families this script reads are needed, and they use simple labels; this is not a
    general Prometheus parser. HELP/TYPE lines and unparseable samples are skipped.
    """
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, value_part = line.rpartition(" ")
        if not name_part or not value_part:
            continue
        try:
            value = float(value_part)
        except ValueError:
            continue
        labels: list[tuple[str, str]] = []
        if "{" in name_part and name_part.endswith("}"):
            name, _, raw_labels = name_part.partition("{")
            raw_labels = raw_labels[:-1]
            labels = re.findall(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"', raw_labels)
        else:
            name = name_part
        samples[(name, tuple(sorted(labels)))] = value
    return samples


def metric_total(
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    name: str,
    **labels: str,
) -> float:
    wanted = tuple(sorted(labels.items()))
    total = 0.0
    for (sample_name, sample_labels), value in samples.items():
        if sample_name != name:
            continue
        if wanted and sample_labels != wanted:
            continue
        total += value
    return total


def metric_delta(
    before: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    after: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    name: str,
) -> dict[str, float]:
    """Return per-label-value deltas for a family, keyed by the first label's value."""
    result: dict[str, float] = defaultdict(float)
    for (sample_name, labels), value in after.items():
        if sample_name != name:
            continue
        key = labels[0][1] if labels else ""
        result[key] += value - before.get((sample_name, labels), 0.0)
    return dict(result)


def metric_delta_total(
    before: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    after: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    name: str,
) -> float:
    return sum(metric_delta(before, after, name).values())


def fetch_metrics(
    client: Client,
) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Read one scrape, retrying a 429 so a just-finished burst can refill its bucket.

    /metrics is behind --rate-limit too; a client that spent the bucket on fast 4xx responses
    would otherwise turn a reportable status failure into "cannot read /metrics".
    """
    for attempt in range(5):
        try:
            status, body = client.get("/metrics")
        except Exception as exc:
            raise RuntimeError(
                f"cannot reach /metrics: {type(exc).__name__}: {exc}"
            ) from exc
        if status == 200:
            return parse_metrics(body.decode("utf-8", "replace"))
        if status == 429 and attempt < 4:
            time.sleep(1.0)
            continue
        raise RuntimeError(f"/metrics answered {status}: {error_summary(body)}")
    raise RuntimeError("/metrics did not answer 200 after retries")


def wait_idle(client: Client, timeout: float) -> tuple[float, float, float]:
    """Poll until active and queued are both zero; return (active, queued, waited)."""
    start = time.monotonic()
    last_active = -1.0
    last_queued = -1.0
    while time.monotonic() - start <= timeout:
        samples = fetch_metrics(client)
        last_active = metric_total(samples, "orbix_requests_active")
        last_queued = metric_total(samples, "orbix_requests_queued")
        if last_active == 0 and last_queued == 0:
            return last_active, last_queued, time.monotonic() - start
        time.sleep(0.5)
    return last_active, last_queued, time.monotonic() - start


class ProcMonitor:
    """Sample a server's RSS and thread count from /proc, when --pid is given."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.max_rss = 0
        self.max_threads = 0
        self.last_rss = 0
        self.last_threads = 0
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            with open(f"/proc/{self.pid}/status", encoding="utf-8") as stream:
                for line in stream:
                    if line.startswith("VmRSS:"):
                        self.last_rss = int(line.split()[1]) * 1024
                        self.max_rss = max(self.max_rss, self.last_rss)
                    elif line.startswith("Threads:"):
                        self.last_threads = int(line.split()[1])
                        self.max_threads = max(self.max_threads, self.last_threads)
        except (OSError, ValueError, IndexError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(
            target=self._run, name="proc-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def run_load(
    client: Client, model: str, args: argparse.Namespace, stats: Stats
) -> None:
    deadline = time.monotonic() + args.duration

    def worker(offset: int) -> None:
        index = offset
        while time.monotonic() < deadline:
            workload = WORKLOADS[index % len(WORKLOADS)]
            index += 1
            stats.record(request_once(client, workload, model, args.max_tokens))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(worker, i) for i in range(args.concurrency)]
        for future in concurrent.futures.as_completed(futures):
            # A worker's built-in exception would otherwise be lost; it is a harness bug rather
            # than a server result, so surface it and let main() exit non-zero.
            exc = future.exception()
            if exc is not None:
                raise exc


def print_report(
    args: argparse.Namespace,
    model: str,
    stats: Stats,
    before: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    after: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    active: float,
    queued: float,
    drained: float,
    monitor: ProcMonitor | None,
) -> bool:
    rows = stats.rows()
    totals = Counter()
    latencies: list[float] = []
    print()
    print(
        "workload       requests    2xx    4xx    5xx  transport  protocol  disconnects"
    )
    for name in WORKLOADS:
        row = rows[name]
        print(
            f"{name:<12} {row.requests:>9} {row.ok:>6} {row.client:>6} {row.server:>6} "
            f"{row.transport:>10} {row.protocol:>9} {row.disconnects:>11}"
        )
        totals["requests"] += row.requests
        totals["ok"] += row.ok
        totals["client"] += row.client
        totals["server"] += row.server
        totals["other"] += row.other
        totals["transport"] += row.transport
        totals["protocol"] += row.protocol
        totals["disconnects"] += row.disconnects
        latencies.extend(row.latencies)
        if row.codes:
            print(f"  {name} codes: {dict(sorted(row.codes.items()))}")
        if row.errors:
            print(f"  {name} errors: {dict(sorted(row.errors.items()))}")

    print()
    print(
        f"totals: {totals['requests']} requests, {totals['ok']} 2xx, "
        f"{totals['client']} 4xx, {totals['server']} 5xx, "
        f"{totals['transport']} transport, {totals['protocol']} protocol, "
        f"{totals['disconnects']} intentional disconnects"
    )
    if latencies:
        print(
            f"latency: p50={percentile(latencies, 0.50):.2f}s "
            f"p95={percentile(latencies, 0.95):.2f}s max={max(latencies):.2f}s"
        )

    reasons = metric_delta(before, after, "orbix_requests_finished_by_reason_total")
    statuses = metric_delta(before, after, "orbix_http_responses_total")
    print()
    print("server /metrics (delta over the run):")
    print(f"  requests_finished_by_reason: {dict(sorted(reasons.items()))}")
    print(f"  http_responses_total:        {dict(sorted(statuses.items()))}")
    print(
        f"  tokens_generated_total:      {metric_delta_total(before, after, 'orbix_tokens_generated_total'):.0f}"
    )
    print(
        f"  auth_failures_total:         {metric_delta_total(before, after, 'orbix_auth_failures_total'):.0f}"
    )
    print(
        f"  rate_limited_total:          {metric_delta_total(before, after, 'orbix_rate_limited_total'):.0f}"
    )
    print(
        f"  refused_queue_full_total:    {metric_delta_total(before, after, 'orbix_requests_refused_queue_full_total'):.0f}"
    )
    print(
        f"  refused_pool_total:          {metric_delta_total(before, after, 'orbix_requests_refused_pool_total'):.0f}"
    )
    print(f"  active={active:.0f} queued={queued:.0f} after {drained:.1f}s drain")
    if monitor:
        if monitor.error:
            print(f"process: pid {monitor.pid}: not sampled: {monitor.error}")
        else:
            print(
                f"process: pid {monitor.pid}: max RSS {human_bytes(monitor.max_rss)}, "
                f"max threads {monitor.max_threads}"
            )

    cancelled = reasons.get("cancel", 0.0) + reasons.get("abandoned", 0.0)
    if totals["disconnects"] > 0 and cancelled == 0:
        print(
            "warning: early disconnects produced no cancel/abandoned sequence; "
            "the disconnect path may not have been exercised",
            file=sys.stderr,
        )

    failures = (
        totals["requests"] == 0
        or totals["ok"] != totals["requests"]
        or totals["client"] > 0
        or totals["server"] > 0
        or totals["transport"] > 0
        or totals["protocol"] > 0
        or active != 0
        or queued != 0
        or any(float(v) > 0 for status, v in statuses.items() if status.startswith("5"))
    )
    if failures:
        print("soak: FAILED", file=sys.stderr)
    else:
        print("soak: ok")
    return not failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--addr", default="http://127.0.0.1:8080", help="base URL of a running server"
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="bearer token; empty sends no Authorization header",
    )
    parser.add_argument(
        "--model", default="", help="model name to request; empty reads /v1/models"
    )
    parser.add_argument(
        "--duration",
        type=parse_duration,
        default=parse_duration("5m"),
        help="how long to offer load (e.g. 30s, 5m, 1h)",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="workers in flight")
    parser.add_argument(
        "--max-tokens", type=int, default=64, help="generation budget per chat request"
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=180.0,
        help="client timeout for one request, in seconds",
    )
    parser.add_argument(
        "--drain-timeout",
        type=float,
        default=120.0,
        help="seconds to wait for active=queued=0 after load stops",
    )
    parser.add_argument(
        "--pid",
        type=int,
        default=0,
        help="server process id to sample RSS/threads from /proc",
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if args.duration <= 0 or args.request_timeout <= 0 or args.drain_timeout < 0:
        parser.error("durations must be positive (drain timeout may be zero)")

    try:
        client = Client(args.addr, args.api_key, args.request_timeout)
    except ValueError as exc:
        print(f"soak: {exc}", file=sys.stderr)
        return 2

    print(
        f"soak: addr={args.addr} duration={args.duration:g}s concurrency={args.concurrency} "
        f"max_tokens={args.max_tokens}"
    )
    try:
        status, body = client.get("/healthz")
    except Exception as exc:  # noqa: BLE001 -- a server that is not running is the first failure
        print(
            f"soak: cannot reach {args.addr}/healthz: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    if status != 200:
        print(
            f"soak: /healthz answered {status}: {error_summary(body)}", file=sys.stderr
        )
        return 1
    try:
        health = json.loads(body)
    except ValueError:
        health = {}
    if health.get("status") != "ok":
        print(
            f"soak: /healthz body does not say status=ok: {health!r}", file=sys.stderr
        )
        return 1

    model = args.model
    if not model:
        try:
            status, body = client.get("/v1/models")
        except Exception as exc:  # noqa: BLE001 -- same first-contact failure as /healthz
            print(
                f"soak: cannot reach {args.addr}/v1/models: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        if status != 200:
            print(
                f"soak: /v1/models answered {status}: {error_summary(body)}",
                file=sys.stderr,
            )
            return 1
        try:
            data = json.loads(body).get("data") or []
            model = data[0]["id"]
        except (ValueError, KeyError, IndexError, TypeError):
            print("soak: /v1/models returned no usable model id", file=sys.stderr)
            return 1
    print(f"soak: model={model}")

    try:
        before = fetch_metrics(client)
    except RuntimeError as exc:
        print(
            f"soak: cannot read /metrics with the supplied credentials: {exc}",
            file=sys.stderr,
        )
        return 1
    initial_active = metric_total(before, "orbix_requests_active")
    initial_queued = metric_total(before, "orbix_requests_queued")
    if initial_active or initial_queued:
        print(
            f"soak: server is not idle at start (active={initial_active:.0f} "
            f"queued={initial_queued:.0f}); the run mixes with existing traffic",
            file=sys.stderr,
        )

    monitor = ProcMonitor(args.pid) if args.pid else None
    if monitor:
        monitor.start()
    stats = Stats()
    try:
        print(
            "soak: offering mixed chat / SSE / disconnect / json / embeddings load..."
        )
        run_load(client, model, args, stats)
    except KeyboardInterrupt:
        print("soak: interrupted", file=sys.stderr)
        return 1
    finally:
        if monitor:
            monitor.stop()

    try:
        active, queued, drained = wait_idle(client, args.drain_timeout)
        after = fetch_metrics(client)
    except RuntimeError as exc:
        print(f"soak: cannot read /metrics after the run: {exc}", file=sys.stderr)
        return 1

    ok = print_report(
        args, model, stats, before, after, active, queued, drained, monitor
    )
    if args.api_key:
        key = "<redacted>"
    else:
        key = ""
    command = [
        "python3",
        "scripts/soak.py",
        "--addr",
        args.addr,
        "--duration",
        f"{args.duration:g}s",
        "--concurrency",
        str(args.concurrency),
        "--max-tokens",
        str(args.max_tokens),
    ]
    if args.model:
        command += ["--model", args.model]
    if key:
        command += ["--api-key", key]
    print(f"soak: re-run: {shlex.join(command)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
