"""7K-input (7168) / 800-output comparative NPU benchmark (L=1 greedy vs FastMtp4 32K vs FastMtp4 248K)
built from real repository documentation and source code (no synthetic filler)."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from queue import Queue
from threading import Thread

from engine_router import EngineSpec, resolve_engine
from fast_tokenizer import load_chat_tokenizer


TARGET_PROMPT_TOKENS = 7168
TARGET_OUTPUT_TOKENS = 800
CONTEXT_LENGTH = 8192


def build_7k_prompt(repo_root: Path, tokenizer, target_tokens: int = TARGET_PROMPT_TOKENS) -> dict:
    """Assemble an exact 7168-token real codebase + docs technical review prompt."""
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    router_text = (repo_root / "scripts/engine_router.py").read_text(encoding="utf-8")
    runtime_text = (repo_root / "native/mtp_fast4/fast_mtp4_runtime.hpp").read_text(encoding="utf-8")

    header = (
        "请仔细阅读下方来自 ONWX-OPEN-SOURCE 项目的三份真实技术资料（项目 README、Python 双引擎路由源码 `engine_router.py`、"
        "以及 C++ 单上下文热切换头文件 `fast_mtp4_runtime.hpp`），然后用清晰、严谨的中文依次回答文末全部 6 个工程评审问题。"
        "回答必须引用文档与源码中的准确常量、函数名、环境变量名与实测数据，不要编造未出现的内容。\n\n"
    )
    mid_and_tail = (
        "\n\n=== 资料二：scripts/engine_router.py（完整源码）===\n```python\n"
        + router_text.rstrip()
        + "\n```\n\n=== 资料三：native/mtp_fast4/fast_mtp4_runtime.hpp（完整源码）===\n```cpp\n"
        + runtime_text.rstrip()
        + "\n```\n\n"
        "=== 工程评审问题（请按编号 1~6 逐条作答，尽量详尽严谨）===\n"
        "1. 【早期硬件故障复盘】根据资料一，2026-11-30 旧版六内核联测触发 NPU 超时与 Windows `0x119` 重启时，DeltaNet 计算核编译出的 RTP 地址与宿主写入地址分别是多少？修复方案是什么？\n"
        "2. 【权重与输出头演进】根据资料一，对比六源码内核搭配原八位输出头与四位输出头在 3072/800 长测中的吞吐与总耗时变化，并说明二者从第几个输出 token 开始出现差异以及背后的量化原因。\n"
        "3. 【双引擎自动路由逻辑】根据资料二 `resolve_engine()`，在什么条件下系统会选择 `FastMtp4`（`mode='mtp'`），什么条件下会自动回落到 `L=1` 单行高速引擎（`mode='plain'`）？并列出 `find_plain_program_root()` 查找程序包的优先级顺序。\n"
        "4. 【环境变量与主机并行】根据资料二 `EngineSpec.build_env()`，当 `mode='mtp'` 时会设置哪些环境变量？其中哪两个变量采用 `setdefault` 注入，默认值分别是什么？\n"
        "5. 【单上下文热切换机制】根据资料三 `mtp_switch_hub` 与 `attach_fast_elf_writer()`：说明引入 direct TXN->ELF writer 规避了什么延迟、可通过哪个环境变量回退到 `aiebu`；并按顺序列出 `run_guest_single()` 向 `xrt::runlist` 提交的 4 步控制流以及热切换前后 NPU 阵列所处的基准状态。\n"
        "6. 【综合架构总结】综合三份资料，从“单硬件上下文热切换 + 零 CPU fold + 引擎按 MTP 开关自动分流”三个维度，总结这套开源 XDNA2 NPU 推理栈如何兼顾无 MTP 与有 MTP 两种场景的端到端延迟与吞吐。\n"
    )

    def encode_prompt(user_text: str) -> list[int]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer.backend_tokenizer.encode(prompt, add_special_tokens=False).ids

    # Binary search how many characters of README.md fit cleanly into exact target_tokens.
    readme_prefix = "=== 资料一：README.md（节选）===\n"
    lo, hi = 0, len(readme_text)
    best_cut = 0
    best_ids = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_text = header + readme_prefix + readme_text[:mid].rstrip() + mid_and_tail
        cand_ids = encode_prompt(cand_text)
        if len(cand_ids) <= target_tokens:
            best_cut = mid
            best_ids = cand_ids
            lo = mid + 1
        else:
            hi = mid - 1

    # Snap back slightly to nearest newline if within 400 chars so we don't slice mid-sentence,
    # then fill any tiny remaining gap with natural section notes from README tail/padding.
    nl = readme_text.rfind("\n", 0, best_cut)
    if nl > 0 and (best_cut - nl) <= 400:
        best_cut = nl
    body_readme = readme_text[:best_cut].rstrip()
    ids = encode_prompt(header + readme_prefix + body_readme + mid_and_tail)

    # Pull remaining lines from readme_text after best_cut if needed, or fine-tune last 1..3 tokens.
    rem_text = readme_text[best_cut:].lstrip()
    if len(ids) < target_tokens and rem_text:
        lo2, hi2 = 0, len(rem_text)
        best_extra = ""
        while lo2 <= hi2:
            mid2 = (lo2 + hi2) // 2
            cand_readme = body_readme + "\n" + rem_text[:mid2].rstrip()
            cand_ids = encode_prompt(header + readme_prefix + cand_readme + mid_and_tail)
            if len(cand_ids) <= target_tokens:
                best_extra = rem_text[:mid2].rstrip()
                ids = cand_ids
                lo2 = mid2 + 1
            else:
                hi2 = mid2 - 1
        if best_extra:
            body_readme = body_readme + "\n" + best_extra

    pad_chars = ["。", " ", ".", "；", "1", "0"]
    guard = 0
    while len(ids) < target_tokens and guard < 32:
        guard += 1
        added = False
        for ch in pad_chars:
            cand_ids = encode_prompt(header + readme_prefix + body_readme + ch + mid_and_tail)
            if len(ids) < len(cand_ids) <= target_tokens:
                body_readme += ch
                ids = cand_ids
                added = True
                break
        if not added:
            body_readme += " ."
            ids = encode_prompt(header + readme_prefix + body_readme + mid_and_tail)

    full_text = header + readme_prefix + body_readme + mid_and_tail
    ids = encode_prompt(full_text)
    if len(ids) != target_tokens:
        raise RuntimeError(f"Could not hit exact {target_tokens} tokens, got {len(ids)}")

    return {
        "name": "7K 真实代码与文档综合架构评审（README + engine_router.py + fast_mtp4_runtime.hpp + 6 问）",
        "prompt_text": full_text,
        "input_ids": ids,
        "prompt_tokens": len(ids),
        "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "readme_chars_included": len(body_readme),
        "readme_chars_total": len(readme_text),
    }


def _reader(stream, q: Queue, stderr_tail: list[str]):
    with stream:
        for line in stream:
            if line.startswith("@onwx "):
                try:
                    q.put(json.loads(line[6:]))
                except ValueError:
                    q.put({"failed": "invalid worker event"})
            else:
                text = line.strip()
                if text:
                    stderr_tail.append(text)
                    if len(stderr_tail) > 25:
                        del stderr_tail[0]
    q.put({"failed": "native worker exited", "stderr": stderr_tail[-10:]})


def _parse_entry(report: dict, decoded: str, ext_wall_s: float, ext_decode_tps: float) -> dict:
    prefill_tps = report["prompt_tokens"] / report["prefill_s"] if report["prefill_s"] > 0 else 0.0
    phases = {}
    mt = report.get("mtp_timing", "")
    for label in ("Prime", "Draft", "Verify", "Replay"):
        m = re.search(rf"{label}\s+\([^)]*\):\s+([0-9.]+)\s+ms", mt)
        if m:
            phases[label.lower() + "_ms"] = float(m.group(1))
    return {
        "prompt_tokens": report["prompt_tokens"],
        "completion_tokens": report["completion_tokens"],
        "prefill_s": round(report["prefill_s"], 4),
        "prefill_tps": round(prefill_tps, 2),
        "decode_s": round(report["decode_s"], 4),
        "decode_tps": round(report["decode_tps"], 2),
        "external_decode_tps": round(ext_decode_tps, 2),
        "wall_s": round(report["wall_s"], 4),
        "external_wall_s": round(ext_wall_s, 4),
        "mtp_draft_depth": report.get("mtp_draft_depth", 0),
        "mtp_cycles": report.get("mtp_cycles", 0),
        "mtp_acceptance": round(report.get("mtp_acceptance", 0.0), 4),
        "phases": phases,
        "token_ids": report["token_ids"],
        "output_preview": decoded[:400],
    }


def run_single_config(spec: EngineSpec, model_dir: Path, context_length: int,
                      cfg_name: str, prompt_data: dict, out_dir: Path, tokenizer) -> dict:
    env = spec.build_env()
    cmd = [
        str(spec.runner.resolve()),
        str(model_dir.resolve()),
        str(spec.program_root.resolve()),
        "Qwen3.5-9B-NPU2",
        "--worker",
        str(context_length),
    ]
    print(
        f"\n=== [{cfg_name}] {spec.label} (runner={spec.runner.name}, progs={spec.program_root.name}, ctx={context_length}) ===",
        flush=True,
    )
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
    )
    q: Queue = Queue()
    stderr_tail: list[str] = []
    Thread(target=_reader, args=(proc.stdout, q, stderr_tail), daemon=True).start()

    ready = q.get(timeout=240)
    if not ready.get("ready"):
        raise RuntimeError(f"[{cfg_name}] worker failed to start: {ready}")
    load_s = time.perf_counter() - t_load0
    print(f"[{cfg_name}] worker ready in {load_s:.2f}s", flush=True)

    try:
        t_ext0 = time.perf_counter()
        payload = {
            "token_ids": prompt_data["input_ids"],
            "steps": TARGET_OUTPUT_TOKENS,
            "stop_at_eos": False,
            "reuse_prefix": False,
        }
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

        report = None
        t_first = None
        tok_count = 0
        while True:
            ev = q.get(timeout=420)
            if "failed" in ev or "error" in ev:
                raise RuntimeError(f"[{cfg_name}] {ev}")
            if "token" in ev:
                tok_count += 1
                if tok_count == 1:
                    t_first = time.perf_counter()
            elif "result" in ev:
                report = ev["result"]
                break
        t_ext1 = time.perf_counter()
        ext_wall_s = t_ext1 - t_ext0
        ext_decode_s = (t_ext1 - t_first) if t_first else report["decode_s"]
        ext_decode_tps = (report["completion_tokens"] - 1) / ext_decode_s if ext_decode_s > 0 else 0.0

        decoded = tokenizer.decode(report["token_ids"], skip_special_tokens=True)
        (out_dir / f"{cfg_name}.txt").write_text(decoded, encoding="utf-8")
        (out_dir / f"{cfg_name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        entry = _parse_entry(report, decoded, ext_wall_s, ext_decode_tps)
        print(
            f"  -> {cfg_name}: prefill={entry['prefill_s']:.2f}s ({entry['prefill_tps']:.1f} tok/s) | "
            f"decode={entry['decode_tps']:.2f} tok/s (ext {entry['external_decode_tps']:.2f}) | "
            f"wall={entry['wall_s']:.2f}s (ext {entry['external_wall_s']:.2f}s) | "
            f"accept={entry['mtp_acceptance']*100:.1f}%",
            flush=True,
        )
    finally:
        if proc.stdin:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    return {
        "engine_mode": spec.mode,
        "engine_label": spec.label,
        "program_root": spec.program_root.name,
        "auto_reason": spec.auto_reason,
        "load_s": round(load_s, 3),
        "draft": spec.draft,
        "draft_vocab": spec.draft_vocab,
        "run": entry,
    }


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=repo_root / ".build/weights/Qwen3.5-9B-rebuilt-Q4NX")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "results/local/bench-7k800")
    parser.add_argument("--summary-out", type=Path, default=repo_root / "results/krackan-qwen35-7k800.json")
    parser.add_argument("--context", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--configs", nargs="+", default=["greedy", "mtp_32k", "mtp_248k"],
                        choices=["greedy", "greedy_l4", "mtp_32k", "mtp_248k"])
    parser.add_argument("--build-prompt-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_chat_tokenizer(args.model_dir)
    prompt_data = build_7k_prompt(repo_root, tokenizer, TARGET_PROMPT_TOKENS)
    (args.out_dir / "prompt_7k.txt").write_text(prompt_data["prompt_text"], encoding="utf-8")
    (args.out_dir / "input_7k.json").write_text(
        json.dumps(prompt_data["input_ids"], separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"Built 7K prompt: {prompt_data['prompt_tokens']} tokens, sha256={prompt_data['input_sha256'][:16]}..., "
        f"README={prompt_data['readme_chars_included']}/{prompt_data['readme_chars_total']} chars",
        flush=True,
    )
    if args.build_prompt_only:
        return

    cfg_defs = {
        "greedy": (0, 32768, False),
        "greedy_l4": (0, 32768, True),
        "mtp_32k": (3, 32768, False),
        "mtp_248k": (3, 248320, False),
    }

    configs_out = {}
    for idx, cfg in enumerate(args.configs):
        if idx > 0 and args.cooldown > 0:
            print(f"\nCooldown {args.cooldown:.1f}s before [{cfg}]...", flush=True)
            time.sleep(args.cooldown)
        draft, dv, same_engine = cfg_defs[cfg]
        spec = resolve_engine(
            repo_root=repo_root,
            model_dir=args.model_dir,
            draft=draft,
            draft_vocab=dv,
            chunk_layers=16,
            shared_head=True,
            timing=True,
            force_same_engine=same_engine,
        )
        configs_out[cfg] = run_single_config(spec, args.model_dir, args.context, cfg, prompt_data, args.out_dir, tokenizer)

    parity = {}
    if "mtp_32k" in configs_out and "mtp_248k" in configs_out:
        a = configs_out["mtp_32k"]["run"]["token_ids"]
        b = configs_out["mtp_248k"]["run"]["token_ids"]
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        parity["mtp_32k_vs_mtp_248k"] = {
            "exact_match": a == b,
            "matching_prefix": len(a) if first_diff is None else first_diff,
            "total": len(a),
        }
    if "greedy" in configs_out and "mtp_32k" in configs_out:
        a = configs_out["greedy"]["run"]["token_ids"]
        b = configs_out["mtp_32k"]["run"]["token_ids"]
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        parity["greedy_l1_vs_mtp_32k"] = {
            "exact_match": a == b,
            "matching_prefix": len(a) if first_diff is None else first_diff,
            "total": len(a),
        }

    # Strip full token_ids array from summary JSON (kept in per-config JSON under results/local/bench-7k800/).
    compact_configs = {}
    for k, v in configs_out.items():
        run_copy = {rk: rv for rk, rv in v["run"].items() if rk != "token_ids"}
        compact_configs[k] = {**{ck: cv for ck, cv in v.items() if ck != "run"}, "run": run_copy}

    summary = {
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": "AMD Ryzen AI 5 430 / XDNA2 Krackan / 16 GB DDR5-5600 / XRT 2.19.0",
        "model": "Qwen3.5-9B (rebuilt Q4NX + model.mtp.q4nx)",
        "context_length": args.context,
        "target_prompt_tokens": TARGET_PROMPT_TOKENS,
        "target_output_tokens": TARGET_OUTPUT_TOKENS,
        "dataset": {
            "name": prompt_data["name"],
            "prompt_tokens": prompt_data["prompt_tokens"],
            "input_sha256": prompt_data["input_sha256"],
            "sources": ["README.md (partial)", "scripts/engine_router.py (full)", "native/mtp_fast4/fast_mtp4_runtime.hpp (full)"],
        },
        "configs": compact_configs,
        "token_parity": parity,
    }
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary to {args.summary_out}", flush=True)
    if parity:
        print("Token parity:", json.dumps(parity, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
