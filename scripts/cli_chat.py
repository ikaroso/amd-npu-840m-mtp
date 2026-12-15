"""Interactive multi-turn streaming terminal chat with automatic MTP / L=1 NPU engine switching."""

import argparse
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Thread
import time

from tokenizers.decoders import DecodeStream

from engine_router import EngineSpec, resolve_engine
from fast_tokenizer import load_chat_tokenizer


def read_worker(stream, queue):
    with stream:
        for line in stream:
            if line.startswith("@onwx "):
                try:
                    queue.put(json.loads(line[6:]))
                except ValueError:
                    queue.put({"failed": "invalid worker event"})
    queue.put({"failed": "native worker exited"})


def start_worker(spec: EngineSpec, model_dir: Path, model_name: str, context: int):
    cmd = [
        str(spec.runner.resolve()),
        str(model_dir.resolve()),
        str(spec.program_root.resolve()),
        model_name,
        "--worker",
        str(context),
    ]
    print(
        f"Loading [{spec.label}] (weights={model_dir.name}, runner={spec.runner.name}, progs={spec.program_root.name})... ~35s",
        flush=True,
    )
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=spec.build_env(),
    )
    queue = Queue()
    Thread(target=read_worker, args=(proc.stderr, queue), daemon=True).start()
    ready = queue.get(timeout=180)
    if not ready.get("ready"):
        raise RuntimeError(f"worker failed to start: {ready}")
    return proc, queue


def stop_worker(proc):
    if proc is None:
        return
    if proc.stdin:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="override MTP runner")
    parser.add_argument("--program-root", type=Path, help="override MTP program root")
    parser.add_argument("--plain-runner", type=Path, help="override non-MTP L=1 runner")
    parser.add_argument("--plain-program-root", type=Path, help="override non-MTP L=1 program root")
    parser.add_argument("--same-engine-greedy", action="store_true",
                        help="stay on FastMtp4 binary even when draft=0")
    parser.add_argument("--model-dir", type=Path, default=repo_root / ".build/weights/Qwen3.5-9B-flm-official-Q4NX")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--model-name", default="Qwen3.5-9B-NPU2")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--draft", type=int, default=3, help="MTP draft depth (0=auto L=1 fast engine, 1..3=FastMtp4)")
    parser.add_argument("--draft-vocab", type=int, default=32768,
                        help="Draft head vocab size (32768 for English/code, 248320 or 0 for full CJK drafting)")
    parser.add_argument("--chunk-layers", type=int, default=16, help="verify runlist chunk layers (4..32 step 4)")
    parser.add_argument("--enable-thinking", action="store_true", help="enable Qwen3.5 <think> mode")
    parser.add_argument("--no-reuse-prefix", action="store_true", help="disable multi-turn prefix cache reuse")
    parser.add_argument("--no-stop-at-eos", action="store_true", help="always generate full --max-tokens")
    parser.add_argument("--no-fuse", action="store_true", help="disable runlist fusion (for A/B testing)")
    parser.add_argument("--exact-verify", action="store_true", help="force serial exact verification")
    parser.add_argument("--timing", action="store_true", help="print per-cycle NPU timing breakdown")
    parser.add_argument("--system", default="")
    args = parser.parse_args()

    print("Loading tokenizer...", flush=True)
    tokenizer = load_chat_tokenizer(args.tokenizer_dir or args.model_dir)

    draft = args.draft
    draft_vocab = args.draft_vocab
    max_tokens = args.max_tokens
    enable_thinking = args.enable_thinking
    reuse_prefix = not args.no_reuse_prefix
    stop_at_eos = not args.no_stop_at_eos
    system_prompt = args.system

    def make_spec():
        return resolve_engine(
            repo_root=repo_root,
            model_dir=args.model_dir,
            model_name=args.model_name,
            draft=draft,
            draft_vocab=draft_vocab,
            chunk_layers=args.chunk_layers,
            shared_head=True,
            no_fuse=args.no_fuse,
            exact_verify=args.exact_verify,
            timing=args.timing,
            mtp_runner=args.runner,
            mtp_program_root=args.program_root,
            plain_runner=args.plain_runner,
            plain_program_root=args.plain_program_root,
            force_same_engine=args.same_engine_greedy,
        )

    active_spec = make_spec()
    proc, queue = start_worker(active_spec, args.model_dir, args.model_name, args.context)

    print(
        f"Ready! 当前引擎: {active_spec.label}\n"
        "运行时命令: /mtp 0|1|2|3 | /vocab 32768|248320 | /max <N> | /think on|off | "
        "/cache on|off | /eos on|off | /system <文本> | /reset | /quit\n",
        flush=True,
    )
    history = []

    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/reset":
                history = []
                print("[已清空对话历史]\n", flush=True)
                continue
            if user_text.startswith("/mtp "):
                new_draft = max(0, min(3, int(user_text.split(None, 1)[1])))
                draft = new_draft
                new_spec = make_spec()
                if new_spec.profile_key() != active_spec.profile_key():
                    print(f"[自动切换引擎: {active_spec.label} -> {new_spec.label}]", flush=True)
                    stop_worker(proc)
                    active_spec = new_spec
                    proc, queue = start_worker(active_spec, args.model_dir, args.model_name, args.context)
                    print(f"[切换完成: {active_spec.label}]\n", flush=True)
                else:
                    print(f"[当前已是 {active_spec.label}]\n", flush=True)
                continue
            if user_text.startswith("/vocab "):
                draft_vocab = max(0, int(user_text.split(None, 1)[1]))
                new_spec = make_spec()
                if new_spec.profile_key() != active_spec.profile_key():
                    print(f"[重新加载草稿词表: {new_spec.label}]", flush=True)
                    stop_worker(proc)
                    active_spec = new_spec
                    proc, queue = start_worker(active_spec, args.model_dir, args.model_name, args.context)
                    print(f"[切换完成: {active_spec.label}]\n", flush=True)
                else:
                    print(f"[已记录 draft_vocab={draft_vocab}（开启 MTP 时生效）]\n", flush=True)
                continue
            if user_text.startswith("/max "):
                max_tokens = max(1, int(user_text.split(None, 1)[1]))
                print(f"[max_tokens = {max_tokens}]\n", flush=True)
                continue
            if user_text.startswith("/think "):
                enable_thinking = user_text.split(None, 1)[1].strip().lower() in ("1", "on", "true")
                print(f"[enable_thinking = {enable_thinking}]\n", flush=True)
                continue
            if user_text.startswith("/cache "):
                reuse_prefix = user_text.split(None, 1)[1].strip().lower() in ("1", "on", "true")
                print(f"[reuse_prefix = {reuse_prefix}]\n", flush=True)
                continue
            if user_text.startswith("/eos "):
                stop_at_eos = user_text.split(None, 1)[1].strip().lower() in ("1", "on", "true")
                print(f"[stop_at_eos = {stop_at_eos}]\n", flush=True)
                continue
            if user_text.startswith("/system"):
                system_prompt = user_text[7:].strip()
                print(f"[system = {system_prompt!r}]\n", flush=True)
                continue

            prefix = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages = [*prefix, *history, {"role": "user", "content": user_text}]
            encoded = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking,
            )
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            steps = min(max_tokens, args.context - len(ids))
            if steps < 1:
                print("[上下文已满，请先输入 /reset]\n", flush=True)
                continue

            t_prefill_start = time.perf_counter()
            proc.stdin.write(json.dumps({
                "token_ids": ids,
                "steps": steps,
                "reuse_prefix": reuse_prefix,
                "stop_at_eos": stop_at_eos,
            }) + "\n")
            proc.stdin.flush()

            decoder = DecodeStream(skip_special_tokens=True)
            report = None
            t_first = None
            gen = 0
            prefill_tps_live = 0.0
            prefill_s_live = 0.0
            while True:
                ev = queue.get(timeout=180)
                if "failed" in ev or "error" in ev:
                    raise RuntimeError(ev.get("error") or ev.get("failed"))
                if "token" in ev:
                    now = time.perf_counter()
                    gen += 1
                    if gen == 1:
                        t_first = now
                        prefill_s_live = max(1e-6, now - t_prefill_start)
                        prefill_tps_live = len(ids) / prefill_s_live
                        print(f"[{active_spec.label} | Prefill: {prefill_tps_live:.1f} tok/s ({prefill_s_live:.2f}s, {len(ids)} tok)]", flush=True)
                        print("AI> ", end="", flush=True)
                    else:
                        dec_tps_live = (gen - 1) / max(1e-6, now - t_first)
                        if sys.stdout.isatty():
                            sys.stdout.write(
                                f"\033]0;{active_spec.label} | Prefill {prefill_tps_live:.1f} | Decode {dec_tps_live:.2f} tok/s ({gen} tok)\007"
                            )
                    piece = decoder.step(tokenizer.backend_tokenizer, ev["token"])
                    if piece:
                        print(piece, end="", flush=True)
                elif "result" in ev:
                    report = ev["result"]
                    break

            reply = tokenizer.decode(report["token_ids"], skip_special_tokens=True)
            history = [*history, {"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
            acc = report.get("mtp_acceptance", 0.0) * 100.0
            eval_prompt = max(0, report["prompt_tokens"] - report["cached_prompt_tokens"])
            prefill_tps = (eval_prompt / report["prefill_s"]) if report["prefill_s"] > 0 else 0.0
            acc_str = f" | MTP accept={acc:.1f}%" if active_spec.mode == "mtp" else " | MTP=off (L=1)"
            print(
                f"\n[{active_spec.label} | Prefill: {prefill_tps:.1f} tok/s ({report['prefill_s']:.2f}s, prompt={report['prompt_tokens']}, "
                f"cached={report['cached_prompt_tokens']}) | "
                f"Decode: {report['decode_tps']:.2f} tok/s ({report['decode_s']:.2f}s, out={report['completion_tokens']}){acc_str}]\n",
                flush=True,
            )
    finally:
        stop_worker(proc)


if __name__ == "__main__":
    main()
