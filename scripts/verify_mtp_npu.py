"""Check a source-built NPU MTP package and compare its greedy and MTP outputs."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from verify_native import MODEL, file_hash, read_json, run_stage, write_json


COMMON_KERNELS = {"attention_prefill.xclbin", "conv.xclbin", "dequant_mm.xclbin",
                  "GateDeltaNet_prefill.xclbin", "MTP_layer.xclbin", "lm_head.xclbin"}
VERIFY_KERNELS = {
    2: {"attention_layer_2.xclbin", "deltanet_layer_2.xclbin", "lm_head_2.xclbin"},
    8: {"attention_layer.xclbin", "deltanet_layer.xclbin", "lm_head_8.xclbin"},
}
FAST_MTP4_KERNELS = {
    "attention_prefill.xclbin", "conv.xclbin", "dequant_mm.xclbin", "GateDeltaNet_prefill.xclbin",
    "attention_layer_4.xclbin", "deltanet_layer_4.xclbin", "lm_head_q4k_4.xclbin",
    "MTP_layer_fast.xclbin", "qwen3_5_mtp.switches",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path(".build/onwx-npu-mtp/Release/onwx-npu.exe"))
    parser.add_argument("--program-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--draft", type=int, default=2)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--verify-mode", choices=("batch", "exact"), default="batch")
    parser.add_argument("--prefill-draft", action="store_true", help="use the prefill device path even for one draft row")
    parser.add_argument("--shared-head", action="store_true", help="share one NPU vocabulary projection across paths")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--short-only", action="store_true")
    args = parser.parse_args()
    ids = read_json(args.input_ids)
    if (not isinstance(ids, list) or len(ids) < 128 or args.steps < 2 or len(ids) + args.steps > args.context
            or any(type(token) is not int or token < 0 for token in ids) or not 1 <= args.draft <= 7):
        parser.error("invalid token input, context, or draft depth")
    manifest_path = args.program_root / "source-kernels.json"
    manifest = read_json(manifest_path)
    verify_rows = manifest.get("verify_rows", 8)
    fast_mtp4 = bool(manifest.get("fast_mtp4", False))
    if fast_mtp4:
        if verify_rows != 4 or args.draft >= verify_rows:
            parser.error("fast_mtp4 requires verify_rows == 4 and draft depth 1..3")
        kernels = FAST_MTP4_KERNELS
    else:
        if verify_rows not in VERIFY_KERNELS or args.draft >= verify_rows:
            parser.error("draft depth must fit the verifier width recorded in the program manifest")
        kernels = COMMON_KERNELS | VERIFY_KERNELS[verify_rows]
    program_dir = args.program_root / "xclbins" / MODEL
    if manifest["model"] != MODEL or set(manifest["sha256"]) != kernels or {p.name for p in program_dir.iterdir()} != kernels:
        raise RuntimeError("expected exactly the nine source-built MTP programs")
    for name, digest in manifest["sha256"].items():
        if file_hash(program_dir / name) != digest.lower():
            raise RuntimeError(f"program hash mismatch: {name}")
    common_env = {**os.environ, "ONWX_MTP_SHARED_HEAD": str(int(args.shared_head))}
    if args.verify_mode == "exact":
        common_env["FLM_Q38_DECODE_VIA_PREFILL"] = "0"
    greedy_env = {**common_env, "ONWX_MTP_DRAFT": "0"}
    mtp_env = {**common_env, "ONWX_MTP_DRAFT": str(args.draft),
               "ONWX_MTP_EXACT_VERIFY": str(int(args.verify_mode == "exact"))}
    if args.prefill_draft:
        mtp_env.update(FLM_Q38_MTP_PREFILL_MIN="1", FLM_Q38_MTP_PROJ_MIN="1")
    checked = subprocess.run([str(args.runner.resolve()), "--check-weights", str(args.model_dir.resolve())],
                             stdout=subprocess.PIPE, check=True, timeout=30, env=mtp_env)
    if json.loads(checked.stdout).get("mtp_verify_rows") != verify_rows:
        raise RuntimeError("the native runner and program manifest use different verifier widths")
    print(f"Verified nine program hashes, native weight headers and {verify_rows}-row runner", flush=True)
    if args.prepare_only:
        return

    args.output.mkdir(parents=True, exist_ok=False)
    short = args.output / "short-input.json"
    write_json(short, ids[:128])
    report_path = args.output / "report.json"
    report = {"input_sha256": file_hash(args.input_ids), "manifest_sha256": file_hash(manifest_path),
              "verify_mode": args.verify_mode, "verify_rows": verify_rows, "prefill_draft": args.prefill_draft,
              "shared_head": args.shared_head,
              "runs": {}}
    for workload, input_path, count, steps in (("short", short, 128, 24), ("long", args.input_ids, len(ids), args.steps)):
        if workload == "long" and args.short_only:
            break
        for kind, env in (("greedy", greedy_env), ("mtp", mtp_env)):
            name = f"{workload}-{kind}"
            report["active_stage"] = name
            write_json(report_path, report)
            result = run_stage(args, name, args.model_dir, input_path, count, steps, env=env,
                               timeout=600 if workload == "long" and args.verify_mode == "exact" else 300)
            report["runs"][name] = result
            write_json(report_path, report)
            if kind == "mtp":
                baseline = report["runs"][f"{workload}-greedy"]["token_ids"]
                if result["mtp_draft_depth"] != args.draft or result["mtp_cycles"] < 1:
                    raise RuntimeError("the MTP path never ran")
                if result["token_ids"] != baseline:
                    first = next(i for i, (a, b) in enumerate(zip(baseline, result["token_ids"], strict=True), 1)
                                 if a != b)
                    raise RuntimeError(f"{workload}: MTP output first diverged at token {first}")
    report["active_stage"] = None
    write_json(report_path, report)


if __name__ == "__main__":
    main()
