"""Tokenize a local Qwen prompt and run the source-built XDNA2 text engine."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path(".build/onwx-npu/Release/onwx-npu.exe"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--program-root", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen3.5-9B-NPU2")
    prompt_args = parser.add_mutually_exclusive_group(required=True)
    prompt_args.add_argument("--prompt")
    prompt_args.add_argument("--prompt-file", type=Path)
    parser.add_argument("--raw", action="store_true", help="feed plain token IDs without the chat template")
    parser.add_argument("--input-limit", type=int)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--save-input-ids", type=Path)
    args = parser.parse_args()
    if args.input_limit is not None and (not args.raw or args.input_limit < 1):
        parser.error("--input-limit must be positive and used with --raw")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir or args.model_dir, local_files_only=True)
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if args.raw:
        ids = tokenizer.encode(prompt, add_special_tokens=False)[:args.input_limit]
    else:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded

    ids_json = json.dumps(ids, separators=(",", ":"))
    if args.save_input_ids:
        args.save_input_ids.parent.mkdir(parents=True, exist_ok=True)
        args.save_input_ids.write_text(ids_json, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="onwx-source-") as tmp:
        token_file = Path(tmp) / "input.json"
        report_file = Path(tmp) / "report.json"
        token_file.write_text(ids_json, encoding="utf-8")
        result = subprocess.run([
            str(args.runner.resolve()), str(args.model_dir.resolve()), str(args.program_root.resolve()),
            args.model_name, str(token_file), str(args.steps), str(args.context), str(report_file),
            *([] if args.raw else ["--stop-at-eos"]),
        ], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError(f"native runner exited with 0x{result.returncode & 0xffffffff:08x}\n{result.stdout[-2000:]}")
        report = json.loads(report_file.read_text(encoding="utf-8"))
    report["input_ids_sha256"] = hashlib.sha256(ids_json.encode("utf-8")).hexdigest()
    report["text"] = tokenizer.decode(report["token_ids"], skip_special_tokens=True)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
