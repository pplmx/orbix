#!/usr/bin/env python3
"""Measure one chat-completion shape against a running orbix server.

The JSON-mode audit needs a client that answers three questions per request: how
long it took, how many tokens the server says it generated, and whether the reply
is the same bytes one build produced for another. This script asks all three and
prints one JSON object per request, so alternating old and new servers produces a
file that can be compared without parsing prose.

It does not start the server; docs/performance.md gives the two serve commands
for the A/B comparison. Standard library only, so it runs where Python does:

    python3 scripts/bench_json_mode.py --addr http://127.0.0.1:18081 --mode json --count 3
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

PROMPT = (
    "Return one JSON object with keys a, b, c, d, e, f, g, h. "
    "Each value is an array of the integers 1 through 10. Output only the JSON object."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--addr", default="http://127.0.0.1:8080", help="server base URL")
    parser.add_argument("--mode", choices=("json", "plain"), default="json")
    parser.add_argument("--count", type=int, default=1, help="requests to send")
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()

    base = args.addr.rstrip("/")
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    if args.mode == "json":
        body["response_format"] = {"type": "json_object"}
    payload = json.dumps(body).encode()

    for i in range(args.count):
        request = urllib.request.Request(
            base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                raw = response.read()
        except urllib.error.HTTPError as err:
            print(f"orbit bench: {err.code} {err.read().decode(errors='replace')}", file=sys.stderr)
            return 1
        elapsed = time.perf_counter() - started

        reply = json.loads(raw)
        content = reply["choices"][0]["message"].get("content") or ""
        usage = reply.get("usage", {})
        generated = usage.get("completion_tokens", 0)
        parses = True
        if args.mode == "json":
            try:
                json.loads(content)
            except json.JSONDecodeError:
                parses = False
        print(json.dumps({
            "request": i,
            "mode": args.mode,
            "elapsed_s": round(elapsed, 4),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": generated,
            "tok_s": round(generated / elapsed, 3),
            "finish": reply["choices"][0].get("finish_reason"),
            "content_json": parses if args.mode == "json" else None,
            "content_len": len(content),
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
        }), flush=True)
        if args.mode == "json" and not parses:
            print("orbit bench: JSON mode returned content that does not parse", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
