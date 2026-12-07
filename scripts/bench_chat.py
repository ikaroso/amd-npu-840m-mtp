"""Measure streamed chat latency on local OpenAI-compatible servers."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def measure(url, payload):
    request = Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    parts = []
    first_token = None
    last_token = None
    finish_reason = None
    usage = {}
    native_stats = {}
    started = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError(f"expected an SSE stream, received {response.headers.get_content_type()}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now = time.perf_counter()
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"server reported {event['error']}")
            usage = event.get("usage") or usage
            native_stats = event.get("onwx_stats") or native_stats
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if content or reasoning or delta.get("tool_calls"):
                    if first_token is None:
                        first_token = now
                    last_token = now
                parts.append(content)
                finish_reason = choice.get("finish_reason") or finish_reason

    if first_token is None or finish_reason is None:
        raise RuntimeError("server did not return a complete token stream")
    prompt_tokens = usage.get("prompt_tokens")
    generated_tokens = usage.get("completion_tokens")
    duration = last_token - first_token
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": generated_tokens,
        "cached_tokens": native_stats.get("cached_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
        "ttft_ms": round((first_token - started) * 1000, 2),
        "decode_tps": round((generated_tokens - 1) / duration, 2) if generated_tokens and duration else None,
        "wall_ms": round((time.perf_counter() - started) * 1000, 2),
        "finish_reason": finish_reason,
        "output_sha256": hashlib.sha256("".join(parts).encode("utf-8")).hexdigest(),
    }


def local_endpoint(value):
    url = urlsplit(value)
    if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.query or url.fragment:
        raise argparse.ArgumentTypeError("expected a local HTTP address such as http://127.0.0.1:8100")
    return value.rstrip("/") + "/v1/chat/completions"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=local_endpoint, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--request-options", type=json.loads, default={})
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.tokens, args.repeats) < 1:
        parser.error("--tokens and --repeats must be positive")
    if not isinstance(args.request_options, dict):
        parser.error("--request-options must be a JSON object")

    prompt = args.prompt.read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("prompt file is empty")
    fixed = {"model", "messages", "temperature", "max_tokens", "stream", "stream_options"}
    if fixed & args.request_options.keys():
        parser.error("--request-options cannot override fixed workload settings")

    payload = {
        **args.request_options, "model": args.model, "temperature": 0,
        "max_tokens": args.tokens, "stream": True, "stream_options": {"include_usage": True},
    }
    measure(args.endpoint, {**payload, "max_tokens": min(8, args.tokens),
                            "messages": [{"role": "user", "content": "Write a short sentence."}]})
    runs = []
    for i in range(args.repeats):
        # Use the same sequence of prefixes on each server to break cross-request KV reuse.
        request_prompt = f"Workload {i + 1:04d}\n\n{prompt}"
        result = measure(args.endpoint, {**payload, "messages": [{"role": "user", "content": request_prompt}]})
        runs.append(result)

    metrics = ("ttft_ms", "decode_tps", "wall_ms")
    samples = {key: [run[key] for run in runs if run[key] is not None] for key in metrics}
    report = {
        "model": args.model, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "requested_tokens": args.tokens, "request_options": args.request_options,
        "runs": runs, "median": {key: statistics.median(values) if values else None for key, values in samples.items()},
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
