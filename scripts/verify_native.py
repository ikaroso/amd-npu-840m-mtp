"""Validate a source-built text package and run the NPU acceptance stages."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path


MODEL = "Qwen3.5-9B-NPU2"
KERNELS = {"attn.xclbin", "conv.xclbin", "GateDeltaNet_prefill.xclbin", "layer.xclbin", "lm_head.xclbin", "mm.xclbin"}
DEVICE_ERRORS = ("npu_app::operator() failed", "ERT command ended in state", "failed to open device", "device hung",
                 "could not create allocation for hw context", "failed to submit command to hw queue")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def file_hash(path):
    with path.open("rb") as source:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(source, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def run_stage(args, name, weights, input_path, count, steps, expected=None, env=None, timeout=300):
    result_path = args.output / f"{name}.json"
    log_path = args.output / f"{name}.log"
    print(f"{name}: {count} input / {steps} output tokens", flush=True)
    with log_path.open("xb") as log:
        completed = subprocess.run(
            [str(args.runner.resolve()), str(weights.resolve()), str(args.program_root.resolve()), MODEL,
             str(input_path.resolve()), str(steps), str(args.context), str(result_path.resolve())],
            stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False, env=env,
        )
    lines = log_path.read_text(encoding="utf-8", errors="replace").lower()
    if completed.returncode or any(error.lower() in lines for error in DEVICE_ERRORS):
        raise RuntimeError(f"{name} failed (exit {completed.returncode}). See {log_path}")
    result = read_json(result_path)
    tokens = result["token_ids"]
    if (result["prompt_tokens"] != count or result["completion_tokens"] != steps or len(tokens) != steps
            or any(type(token) is not int or token < 0 for token in tokens)
            or any(not math.isfinite(result[field]) or result[field] <= 0 for field in ("prefill_s", "wall_s"))):
        raise RuntimeError(f"{name} returned an incomplete report. See {result_path}")
    if expected is not None and tokens != expected:
        raise RuntimeError(f"{name} output differs from the control: {tokens!r} instead of {expected!r}")
    print(f"{name}: {result['prefill_s']:.3f} s prefill, {result['decode_tps']:.2f} tok/s decode", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path(".build/onwx-npu/Release/onwx-npu.exe"))
    parser.add_argument("--program-root", type=Path, required=True)
    parser.add_argument("--control-weights", type=Path, required=True)
    parser.add_argument("--rebuilt-weights", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--short-reference", type=Path, help="check the short run against a recorded result")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--prepare-only", action="store_true", help="check inputs and weights on the CPU")
    args = parser.parse_args()

    manifest = read_json(args.program_root / "source-kernels.json")
    if manifest["model"] != MODEL or set(manifest["sha256"]) != KERNELS:
        raise RuntimeError("expected the six source-built text kernels")
    program_dir = args.program_root / "xclbins" / MODEL
    if {file.name for file in program_dir.iterdir()} != KERNELS:
        raise RuntimeError("the program directory must contain exactly the six verified kernels")
    for file, digest in manifest["sha256"].items():
        if file_hash(program_dir / file) != digest.lower():
            raise RuntimeError(f"kernel hash mismatch: {file}")

    reference = read_json(args.short_reference) if args.short_reference else None
    ids = read_json(args.input_ids)
    short_length = reference["prompt_tokens"] if reference else min(len(ids), 512)
    short = ids[:short_length]
    short_bytes = json.dumps(short, separators=(",", ":")).encode("utf-8") + b"\r\n"
    expected = reference["token_ids"] if reference else None
    if reference and hashlib.sha256(short_bytes).hexdigest() != reference["input_sha256"]:
        raise RuntimeError("the short prefix differs from the reference input")
    short_steps = len(expected) if expected is not None else 2
    if (not short or len(short) != short_length or short_steps < 2 or args.steps < 2
            or max(len(ids) + args.steps, len(short) + short_steps) > args.context):
        raise RuntimeError("invalid context, reference, or completion token limit")
    for weights in (args.control_weights, args.rebuilt_weights):
        subprocess.run([str(args.runner.resolve()), "--check-weights", str(weights.resolve())], check=True, timeout=30)
    print(f"Verified {len(KERNELS)} kernels and two Q4NX headers", flush=True)
    if args.prepare_only:
        return

    args.output.mkdir(parents=True, exist_ok=False)
    short_path = args.output / "short-input.json"
    short_path.write_bytes(short_bytes)
    report = {"kernel_revision": manifest["revision"], "kernel_sha256": manifest["sha256"],
              "input_sha256": file_hash(args.input_ids), "context_tokens": args.context, "stages": {}}
    report_path = args.output / "acceptance.json"
    stages = (
        ("source-control-short", args.control_weights, short_path, len(short), short_steps, expected),
        ("source-rebuilt-short", args.rebuilt_weights, short_path, len(short), short_steps, None),
        ("source-rebuilt-long", args.rebuilt_weights, args.input_ids, len(ids), args.steps, None),
    )
    for name, *workload in stages:
        report["active_stage"] = name
        write_json(report_path, report)
        report["stages"][name] = run_stage(args, name, *workload)
    report["active_stage"] = None
    write_json(report_path, report)


if __name__ == "__main__":
    main()
