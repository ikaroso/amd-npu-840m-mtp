"""Resolve and optionally build FastFlowLM XDNA2 kernels from a pinned checkout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REVISION = "2a29fac1fafa02a3dc2ff659d0933663c9b60946"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def kernel_plan(source, model):
    root = source / "flm-dev-kit" / "FLM_Xclbin"
    models = read_json(root / "kernel_assignment.json")["models"]
    if model not in models:
        raise ValueError(f"no kernel definition for {model}")
    units = read_json(root / "build_units.json")["units"]
    artifacts = {}
    for unit, definition in units.items():
        types = definition["model_types"] or [None]
        for artifact, model_type in zip(definition["artifacts"], types, strict=True):
            if artifact in artifacts:
                raise ValueError(f"duplicate build artifact {artifact}")
            artifacts[artifact] = (unit, model_type)

    plan = []
    for output_name, artifact in models[model]["kernels"].items():
        if artifact not in artifacts:
            raise ValueError(f"missing source build definition for {output_name}: {artifact}")
        unit, model_type = artifacts[artifact]
        command = ["make", "-C", str(root / unit), "bitstream", "ENABLE_CHESSCC=0"]
        if model_type:
            command.append(f"MODEL_TYPE={model_type}")
        plan.append({"output": output_name, "artifact": artifact, "command": command,
                     "unit": unit, "model_type": model_type})
    return {"model": model, "folder": models[model]["folder"], "kernels": plan}


def stage_kernels(source, plan, stage):
    kernel_root = source / "flm-dev-kit" / "FLM_Xclbin"
    with tempfile.TemporaryDirectory(prefix="onwx-kernels-") as temp:
        artifacts = Path(temp) / "artifacts"
        for step in plan["kernels"]:
            build = kernel_root / step["unit"] / "build"
            folders = [build / "xclbins"]
            if step["model_type"]:
                folders.append(build / step["model_type"] / "xclbins")
            files = [p for folder in folders if folder.is_dir() for p in folder.iterdir() if p.is_file()]
            if not files or len({p.name for p in files}) != len(files):
                raise RuntimeError(f"missing or ambiguous build output for {step['artifact']}")
            destination = artifacts / step["artifact"]
            destination.mkdir(parents=True)
            for file in files:
                shutil.copy2(file, destination / file.name)

        # Upstream CI resolves slot aliases such as dequant_mm.xclbin -> mm.xclbin.
        assignment = Path(temp) / "assignment.json"
        model_map = read_json(kernel_root / "kernel_assignment.json")["models"]
        assignment.write_text(json.dumps({"models": {plan["model"]: model_map[plan["model"]]}}), encoding="utf-8")
        assembled = Path(temp) / "assembled"
        subprocess.run([
            sys.executable, str(source / ".github/script/ci/devkit_assemble_xclbins.py"),
            "--artifacts", str(artifacts), "--out", str(assembled),
            "--assignment", str(assignment), "--fail-on-partial",
        ], check=True)
        built = assembled / plan["folder"]
        missing = [step["output"] for step in plan["kernels"] if not (built / step["output"]).is_file()]
        if missing:
            raise RuntimeError(f"assembly did not produce {', '.join(missing)}")
        destination = stage / "xclbins" / plan["folder"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(built, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="checkout of ROCm/FastFlowLM")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--build", action="store_true", help="execute with the upstream Linux toolchain active")
    parser.add_argument("--stage", type=Path, help="assemble the verified output into a new program directory")
    args = parser.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error(f"expected source revision {REVISION}, got {revision}")

    try:
        plan = kernel_plan(source, args.model)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"source_revision": revision, **plan}, indent=2), flush=True)

    if args.stage and not args.build:
        parser.error("--stage requires --build")
    if args.stage and (args.stage / "xclbins" / plan["folder"]).exists():
        parser.error("the target model directory already exists")

    if args.build:
        if os.name != "posix" or not all(os.environ.get(v) for v in ("MLIR_AIE_DIR", "PEANO_INSTALL_DIR")):
            parser.error("activate the upstream Linux kernel toolchain before using --build")
        for step in plan["kernels"]:
            subprocess.run(step["command"], check=True)
        if args.stage:
            stage_kernels(source, plan, args.stage.resolve())


if __name__ == "__main__":
    main()
