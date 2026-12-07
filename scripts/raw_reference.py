"""Run the separate original ONWX checkout on the exact same token IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
            or args.steps < 1 or len(ids) + args.steps > args.context):
        parser.error("invalid input IDs, output length or context")
    sys.path.insert(0, str(args.source.resolve()))
    from onwx.chat import ChatEngine

    engine = ChatEngine(str(args.model_dir.resolve()), context=args.context)
    engine.model.reset()
    engine.checkpoint = engine.anchor = None
    engine._force = []
    engine._mtp_stats = None
    engine.model.mtp_from = max(0, len(ids) - 128) if args.mtp else len(ids)
    engine.model.feeding = True
    started = time.perf_counter()
    try:
        logits = engine._prefill(ids, 0, len(ids))
    finally:
        engine.model.feeding = False
    prefill_ended = time.perf_counter()
    engine.ctx = list(ids)
    if args.mtp:
        if not engine.model.mtp_ready():
            raise RuntimeError("MTP is unavailable for this request")
        generation = engine._mtp(logits)
    else:
        sampling = dict(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                        presence_penalty=0.0, frequency_penalty=0.0)
        generation = engine._plain(logits, sampling, np.random.default_rng(1))
    first = int(next(generation))
    first_at = time.perf_counter()
    output = [first]
    for _ in range(args.steps - 1):
        output.append(int(next(generation)))
    ended = time.perf_counter()
    report = {
        "engine": "ONWX reference", "mtp": args.mtp,
        "input_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "prompt_tokens": len(ids), "completion_tokens": len(output),
        "prefill_s": prefill_ended - started, "ttft_s": first_at - started,
        "decode_s": ended - first_at, "decode_tps": (len(output) - 1) / (ended - first_at),
        "wall_s": ended - started, "token_ids": output,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
