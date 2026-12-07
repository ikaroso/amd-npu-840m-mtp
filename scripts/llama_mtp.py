"""Run the open-source GGUF MTP backend, or compare it with greedy decoding."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def server_command(args, port, draft):
    command = [str(args.server), "--model", str(args.model), "--host", "127.0.0.1", "--port", str(port),
               "--ctx-size", str(args.context), "--parallel", "1", "--threads", str(args.threads),
               "--threads-batch", str(args.threads), "--flash-attn", "on", "--alias", "Qwen3.5-9B-MTP"]
    if args.device == "cpu":
        command += ["--device", "none", "--gpu-layers", "0"]
    else:
        command += ["--device", args.device, "--gpu-layers", "all"]
    command += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft)] if draft else ["--spec-type", "none"]
    return command


def request_json(port, endpoint, payload=None, timeout=5):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(f"http://127.0.0.1:{port}/{endpoint}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{endpoint}: HTTP {error.code}: {error.read().decode(errors='replace')}") from error


@contextmanager
def benchmark_server(args, draft, log_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with log_path.open("xb") as log, subprocess.Popen(server_command(args, port, draft), cwd=args.server.parent,
                                                      stdout=log, stderr=subprocess.STDOUT) as process:
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if request_json(port, "health", timeout=2).get("status") == "ok":
                        break
                except (RuntimeError, URLError, TimeoutError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError(f"server did not become ready: {log_path}")
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def benchmark(args):
    raw = args.input_ids.read_bytes()
    ids = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("expected a JSON array of token IDs")
    if args.prompt_tokens:
        ids = ids[:args.prompt_tokens]
    if len(ids) + args.steps > args.context:
        raise ValueError("input and output exceed the context")
    args.output.mkdir(parents=True, exist_ok=False)
    runs = {}
    for draft in (0, *dict.fromkeys(args.draft)):
        name = f"mtp-{draft}" if draft else "greedy"
        log = args.output / f"{name}.log"
        print(f"{name}: {len(ids)} input / {args.steps} output", flush=True)
        with benchmark_server(args, draft, log) as port:
            started = time.monotonic()
            result = request_json(port, "completion", {"prompt": ids, "n_predict": args.steps, "temperature": 0,
                                  "top_k": 1, "seed": 0, "return_tokens": True, "cache_prompt": False,
                                  "ignore_eos": True}, timeout=600)
            request_s = time.monotonic() - started
        timings = result["timings"]
        tokens = result["tokens"]
        if timings["prompt_n"] != len(ids) or len(tokens) != args.steps or timings["predicted_n"] != args.steps:
            raise RuntimeError(f"{name} did not run the exact workload: {log}")
        if draft and timings.get("draft_n", 0) < 1:
            raise RuntimeError(f"MTP produced no draft tokens: {log}")
        run = {"draft_depth": draft, "prompt_tokens": len(ids), "completion_tokens": len(tokens),
               "prefill_s": timings["prompt_ms"] / 1000, "decode_tps": timings["predicted_per_second"],
               "wall_s": request_s, "drafted": timings.get("draft_n", 0),
               "accepted": timings.get("draft_n_accepted", 0), "token_ids": tokens}
        if draft:
            run["first_differing_token"] = next((i for i, (a, b) in enumerate(zip(runs["greedy"]["token_ids"], tokens), 1)
                                                 if a != b), None)
        runs[name] = run
        (args.output / f"{name}.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {run['decode_tps']:.2f} tok/s, {run['accepted']}/{run['drafted']} accepted", flush=True)
    report = {"engine": str(args.server), "model": str(args.model), "device": args.device,
              "context": args.context, "input_file_sha256": hashlib.sha256(raw).hexdigest(), "runs": runs}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="source-built llama-server executable")
    parser.add_argument("--model", type=Path, required=True, help="Qwen3.5 9B GGUF containing the MTP head")
    parser.add_argument("--device", default="cpu", help="cpu or a backend device name from --list-devices")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(required=True)
    serve = commands.add_parser("serve", help="serve MTP using llama-server's OpenAI-compatible API")
    serve.add_argument("--port", type=int, default=8102)
    serve.add_argument("--draft", type=int, default=3)
    serve.set_defaults(mode="serve")
    bench = commands.add_parser("bench", help="run fresh greedy and MTP requests for exact token IDs")
    bench.add_argument("--draft", type=int, nargs="+", default=[3])
    bench.add_argument("--steps", type=int, default=800)
    bench.add_argument("--prompt-tokens", type=int)
    bench.add_argument("--input-ids", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.set_defaults(mode="bench")
    args = parser.parse_args()
    args.server = args.server.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    drafts = [args.draft] if args.mode == "serve" else args.draft
    if args.context < 2 or args.threads < 1 or any(not 1 <= depth <= 16 for depth in drafts):
        parser.error("invalid context, thread count, or draft depth (1 to 16)")
    if args.mode == "serve":
        raise SystemExit(subprocess.call(server_command(args, args.port, args.draft), cwd=args.server.parent))
    if args.steps < 2 or args.prompt_tokens is not None and args.prompt_tokens < 1:
        parser.error("invalid input or generation length")
    benchmark(args)


if __name__ == "__main__":
    main()
