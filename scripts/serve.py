"""Serve the local Qwen3.5 text engine on the loopback interface."""

import argparse
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock, Thread
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream
import uvicorn

from engine_router import EngineSpec, resolve_engine
from fast_tokenizer import load_chat_tokenizer


class Worker:
    def __init__(self, model_dir: Path, model_name: str, default_context: int):
        self.model_dir = model_dir.resolve()
        self.model_name = model_name
        self.default_context = default_context
        self.lock = Lock()
        self.process = None
        self.messages = None
        self.active_spec: EngineSpec | None = None
        self.active_context: int = default_context
        self.active_key = None

    @staticmethod
    def _read(stream, messages):
        with stream:
            for line in stream:
                if line.startswith("@onwx "):
                    try:
                        messages.put(json.loads(line[6:]))
                    except ValueError:
                        messages.put({"failed": "invalid worker event"})
        messages.put({"failed": "native worker exited"})

    def _receive(self):
        try:
            event = self.messages.get(timeout=180)
        except Empty as error:
            raise RuntimeError("native worker timed out") from error
        if "failed" in event:
            raise RuntimeError(event["failed"])
        return event

    def _stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
        self.process = None
        self.active_key = None
        self.active_spec = None

    def close(self):
        with self.lock:
            self._stop()

    def generate(self, ids, steps, spec: EngineSpec, context: int | None = None,
                 reuse_prefix=True, stop_at_eos=True):
        with self.lock:
            complete = False
            try:
                ctx = self.default_context if context is None else int(context)
                need_key = (spec.profile_key(), ctx)
                switched = (self.process is not None and self.active_key != need_key)
                engine_changed = (
                    self.process is not None
                    and self.active_spec is not None
                    and self.active_spec.profile_key() != spec.profile_key()
                )
                context_changed = (self.process is not None and self.active_context != ctx)
                if switched:
                    self._stop()
                if self.process is None:
                    yield {
                        "loading": True,
                        "switched": switched,
                        "engine_changed": engine_changed,
                        "context_changed": context_changed,
                        "engine_mode": spec.mode,
                        "engine_label": spec.label,
                        "context": ctx,
                    }
                    command = [
                        str(spec.runner.resolve()),
                        str(self.model_dir),
                        str(spec.program_root.resolve()),
                        self.model_name,
                        "--worker",
                        str(ctx),
                    ]
                    self.messages = Queue()
                    self.process = subprocess.Popen(
                        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        text=True, encoding="utf-8", errors="replace", env=spec.build_env(),
                    )
                    Thread(target=self._read, args=(self.process.stderr, self.messages), daemon=True).start()
                    if not self._receive().get("ready"):
                        raise RuntimeError("native worker failed to initialize")
                    self.active_key = need_key
                    self.active_spec = spec
                    self.active_context = ctx

                yield {"prefill_start": True, "engine_mode": spec.mode, "engine_label": spec.label, "context": ctx}
                payload = {
                    "token_ids": ids,
                    "steps": steps,
                    "reuse_prefix": bool(reuse_prefix),
                    "stop_at_eos": bool(stop_at_eos),
                }
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
                while True:
                    event = self._receive()
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    complete = "result" in event
                    yield event
                    if complete:
                        break
            finally:
                if not complete:
                    self._stop()


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, str]] = Field(min_length=1)
    temperature: float = 0.0
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: dict[str, bool] | None = None
    enable_thinking: bool = False
    reuse_prefix: bool = True
    stop_at_eos: bool = True
    mtp_draft: int | None = Field(default=None, ge=0, le=3)
    draft_vocab: int | None = Field(default=None, ge=0, le=248320)
    context_length: int | None = Field(default=None, ge=4096, le=16384)


def _normalize_context(ctx: int) -> int:
    aligned = ((int(ctx) + 127) // 128) * 128
    return max(4096, min(16384, aligned))


def create_app(args):
    repo_root = Path(__file__).resolve().parent.parent
    tokenizer = load_chat_tokenizer(args.tokenizer_dir or args.model_dir)
    default_draft = int(getattr(args, "draft", 3))
    default_draft_vocab = int(getattr(args, "draft_vocab", 32768))
    default_chunk_layers = int(getattr(args, "chunk_layers", 16))
    default_shared_head = bool(getattr(args, "shared_head", True))
    default_no_fuse = bool(getattr(args, "no_fuse", False))
    default_exact_verify = bool(getattr(args, "exact_verify", False))
    default_timing = bool(getattr(args, "timing", False))
    default_same_engine = bool(getattr(args, "same_engine_greedy", False))
    default_max_tokens = int(getattr(args, "max_tokens", 512))

    def resolve_for(draft: int | None = None, draft_vocab: int | None = None) -> EngineSpec:
        return resolve_engine(
            repo_root=repo_root,
            model_dir=args.model_dir,
            model_name=args.model_name,
            draft=default_draft if draft is None else draft,
            draft_vocab=default_draft_vocab if draft_vocab is None else draft_vocab,
            chunk_layers=default_chunk_layers,
            shared_head=default_shared_head,
            no_fuse=default_no_fuse,
            exact_verify=default_exact_verify,
            timing=default_timing,
            mtp_runner=getattr(args, "runner", None),
            mtp_program_root=getattr(args, "program_root", None),
            plain_runner=getattr(args, "plain_runner", None),
            plain_program_root=getattr(args, "plain_program_root", None),
            force_same_engine=default_same_engine,
        )

    default_context = _normalize_context(args.context)
    default_spec = resolve_for()
    worker = Worker(args.model_dir, args.model_name, default_context)

    @asynccontextmanager
    async def lifespan(app):
        yield
        worker.close()

    app = FastAPI(title="ONWX-OPEN-SOURCE", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def chat():
        return FileResponse(
            Path(__file__).with_name("chat.html"),
            media_type="text/html",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/config")
    def runtime_config():
        cur = worker.active_spec or default_spec
        return {
            "model": args.model_name,
            "context": worker.active_context,
            "min_context": 4096,
            "max_context": 16384,
            "default_max_tokens": default_max_tokens,
            "engine_mode": cur.mode,
            "engine_label": cur.label,
            "has_mtp_weights": cur.has_mtp_weights,
            "draft": cur.draft,
            "draft_vocab": default_draft_vocab if cur.mode == "plain" else cur.draft_vocab,
            "chunk_layers": default_chunk_layers,
            "shared_head": cur.shared_head,
            "fuse": not cur.no_fuse,
            "auto_switch": not default_same_engine,
        }

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": args.model_name, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def completions(request: ChatRequest):
        if request.model != args.model_name:
            raise HTTPException(status_code=404, detail="unknown model")
        if request.temperature != 0:
            raise HTTPException(status_code=400, detail="only greedy generation (temperature 0) is available")
        if any(m.keys() != {"role", "content"} or m["role"] not in {"system", "user", "assistant"}
               for m in request.messages):
            raise HTTPException(status_code=400, detail="expected plain text system, user or assistant messages")
        try:
            ids = tokenizer.apply_chat_template(request.messages, tokenize=True, return_dict=True,
                                                add_generation_prompt=True,
                                                enable_thinking=request.enable_thinking)["input_ids"]
        except (ValueError, KeyError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        req_context = _normalize_context(request.context_length if request.context_length is not None else default_context)
        remaining = req_context - len(ids)
        if not ids or remaining < 1:
            raise HTTPException(
                status_code=400,
                detail=f"prompt ({len(ids)} tokens) exceeds configured context ({req_context}); increase context or clear history",
            )
        requested_steps = request.max_completion_tokens or request.max_tokens or default_max_tokens
        steps = min(requested_steps, remaining)

        req_spec = resolve_for(request.mtp_draft, request.draft_vocab)
        common = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": args.model_name}

        def usage(report):
            return {"prompt_tokens": len(ids), "completion_tokens": report["completion_tokens"],
                    "total_tokens": len(ids) + report["completion_tokens"],
                    "prompt_tokens_details": {"cached_tokens": report.get("cached_prompt_tokens", 0)}}

        def final_timings(report):
            cached = int(report.get("cached_prompt_tokens", 0))
            prompt_n = int(report.get("prompt_tokens", len(ids)))
            eval_prompt = max(0, prompt_n - cached)
            prefill_s = float(report.get("prefill_s", 0.0))
            decode_s = float(report.get("decode_s", 0.0))
            prefill_tps = (eval_prompt / prefill_s) if prefill_s > 0 else 0.0
            decode_tps = float(report.get("decode_tps", 0.0))
            return {
                "phase": "done",
                "engine_mode": req_spec.mode,
                "engine_label": req_spec.label,
                "context": req_context,
                "prompt_tokens": prompt_n,
                "cached_prompt_tokens": cached,
                "eval_prompt_tokens": eval_prompt,
                "completion_tokens": int(report.get("completion_tokens", 0)),
                "prefill_s": round(prefill_s, 4),
                "prefill_tps": round(prefill_tps, 2),
                "decode_s": round(decode_s, 4),
                "decode_tps": round(decode_tps, 2),
                "wall_s": round(float(report.get("wall_s", prefill_s + decode_s)), 4),
                "mtp_draft_depth": int(report.get("mtp_draft_depth", 0)),
                "mtp_acceptance": round(float(report.get("mtp_acceptance", 0.0)), 4),
            }

        def log_timings(t):
            print(
                f"[onwx:{t['engine_mode']}] ({t['engine_label']} ctx={t['context']}) "
                f"prompt={t['prompt_tokens']} (cached={t['cached_prompt_tokens']}) "
                f"prefill={t['prefill_tps']:.2f} tok/s ({t['prefill_s']:.2f}s) | "
                f"out={t['completion_tokens']} decode={t['decode_tps']:.2f} tok/s ({t['decode_s']:.2f}s) | "
                f"mtp_accept={t['mtp_acceptance'] * 100:.1f}%",
                flush=True,
            )

        if not request.stream:
            try:
                for event in worker.generate(ids, steps, spec=req_spec, context=req_context,
                                             reuse_prefix=request.reuse_prefix, stop_at_eos=request.stop_at_eos):
                    if "result" in event:
                        report = event["result"]
            except (RuntimeError, OSError) as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            text = tokenizer.decode(report["token_ids"], skip_special_tokens=True)
            t = final_timings(report)
            log_timings(t)
            return {**common, "object": "chat.completion", "usage": usage(report), "timings": t, "choices": [{
                "index": 0, "message": {"role": "assistant", "content": text},
                "finish_reason": report["finish_reason"],
            }]}

        def chunk(delta=None, finish=None, counts=None, timings=None):
            event = {**common, "object": "chat.completion.chunk", "choices": []}
            if delta is not None:
                event["choices"].append({"index": 0, "delta": delta, "finish_reason": finish})
            if counts is not None:
                event["usage"] = counts
            if timings is not None:
                event["timings"] = timings
            return "data: " + json.dumps(event) + "\n\n"

        def stream():
            decoder = DecodeStream(skip_special_tokens=True)
            yield chunk({"role": "assistant"})
            events = worker.generate(ids, steps, spec=req_spec, context=req_context,
                                     reuse_prefix=request.reuse_prefix, stop_at_eos=request.stop_at_eos)
            t_prefill_start = None
            t_first_token = None
            prefill_s_live = 0.0
            prefill_tps_live = 0.0
            gen_tokens = 0
            try:
                for event in events:
                    if event.get("loading"):
                        yield chunk(timings={
                            "phase": "loading",
                            "switched": bool(event.get("switched")),
                            "engine_changed": bool(event.get("engine_changed")),
                            "context_changed": bool(event.get("context_changed")),
                            "engine_mode": req_spec.mode,
                            "engine_label": req_spec.label,
                            "context": req_context,
                            "prompt_tokens": len(ids),
                        })
                    elif event.get("prefill_start"):
                        t_prefill_start = time.perf_counter()
                        yield chunk(timings={
                            "phase": "prefill",
                            "engine_mode": req_spec.mode,
                            "engine_label": req_spec.label,
                            "context": req_context,
                            "prompt_tokens": len(ids),
                        })
                    elif "token" in event:
                        now = time.perf_counter()
                        gen_tokens += 1
                        if gen_tokens == 1:
                            t_first_token = now
                            prefill_s_live = max(1e-6, now - (t_prefill_start or now))
                            prefill_tps_live = len(ids) / prefill_s_live
                            decode_s_live = 0.0
                            decode_tps_live = 0.0
                        else:
                            decode_s_live = max(1e-6, now - t_first_token)
                            decode_tps_live = (gen_tokens - 1) / decode_s_live
                        live_t = {
                            "phase": "decode",
                            "engine_mode": req_spec.mode,
                            "engine_label": req_spec.label,
                            "context": req_context,
                            "prompt_tokens": len(ids),
                            "generated_tokens": gen_tokens,
                            "prefill_s": round(prefill_s_live, 3),
                            "prefill_tps": round(prefill_tps_live, 2),
                            "decode_s": round(decode_s_live, 3),
                            "decode_tps": round(decode_tps_live, 2),
                        }
                        text = decoder.step(tokenizer.backend_tokenizer, event["token"])
                        yield chunk({"content": text} if text else None, timings=live_t)
                    elif "result" in event:
                        report = event["result"]
                        t = final_timings(report)
                        log_timings(t)
                        yield chunk({}, report["finish_reason"], timings=t)
                        if (request.stream_options or {}).get("include_usage"):
                            yield chunk(counts=usage(report), timings=t)
            except (RuntimeError, OSError) as error:
                yield "data: " + json.dumps({"error": {"message": str(error)}}) + "\n\n"
            finally:
                events.close()
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    return app


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="override MTP runner (default: auto-detect FastMtp4)")
    parser.add_argument("--program-root", type=Path, help="override MTP program root (default: auto-detect)")
    parser.add_argument("--plain-runner", type=Path, help="override non-MTP L=1 runner (default: .build/onwx-npu)")
    parser.add_argument("--plain-program-root", type=Path, help="override non-MTP L=1 program root")
    parser.add_argument("--same-engine-greedy", action="store_true",
                        help="keep FastMtp4 L=4 binary even when draft=0 instead of auto-switching to L=1 engine")
    parser.add_argument("--model-dir", type=Path, default=repo_root / ".build/weights/Qwen3.5-9B-flm-official-Q4NX")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--model-name", default="Qwen3.5-9B-NPU2")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=512, help="default max completion tokens per reply")
    parser.add_argument("--draft", type=int, default=3, help="MTP draft depth (0=auto L=1 fast engine, 1..3=FastMtp4)")
    parser.add_argument("--draft-vocab", type=int, default=32768,
                        help="MTP draft vocab size (32768 for English/code, 248320 or 0 for full vocab/CJK)")
    parser.add_argument("--chunk-layers", type=int, default=16,
                        help="verify runlist layers per chunk (4..32 step 4; 16 is recommended)")
    parser.add_argument("--no-shared-head", dest="shared_head", action="store_false",
                        help="disable shared LM head (normally keep enabled for FastMtp4)")
    parser.add_argument("--no-fuse", action="store_true", help="disable runlist fusion (for A/B testing)")
    parser.add_argument("--exact-verify", action="store_true", help="force serial exact verification (for debugging)")
    parser.add_argument("--timing", action="store_true", help="print per-cycle NPU timings to console")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    args.context = _normalize_context(args.context)
    spec = resolve_engine(
        repo_root=repo_root, model_dir=args.model_dir, model_name=args.model_name,
        draft=args.draft, draft_vocab=args.draft_vocab, chunk_layers=args.chunk_layers,
        shared_head=args.shared_head, no_fuse=args.no_fuse, exact_verify=args.exact_verify,
        timing=args.timing, mtp_runner=args.runner, mtp_program_root=args.program_root,
        plain_runner=args.plain_runner, plain_program_root=args.plain_program_root,
        force_same_engine=args.same_engine_greedy,
    )
    print(
        f"Starting ONWX-OPEN-SOURCE on http://{args.host}:{args.port}/ "
        f"[auto-selected: {spec.label} | weights={args.model_dir.name} | runner={spec.runner.name} | progs={spec.program_root.name} | ctx={args.context}]",
        flush=True,
    )
    uvicorn.run(create_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
