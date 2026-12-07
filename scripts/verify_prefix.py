"""Compare warm and cold continuations through the native worker."""

import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path(".build/onwx-npu/Release/onwx-npu.exe"))
    parser.add_argument("--program-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    ids = json.loads(args.input_ids.read_text(encoding="utf-8-sig"))[:512]
    if not ids or len(ids) + 7 > args.context:
        parser.error("the input and its continuation must fit the context")

    command = [str(path.resolve()) for path in (args.runner, args.model_dir, args.program_root)]
    command += ["Qwen3.5-9B-NPU2", "--worker", str(args.context)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, encoding="utf-8", errors="replace") as worker:
        def receive():
            for line in worker.stderr:
                if "ERT command ended in state" in line or "npu_app::operator() failed" in line:
                    raise RuntimeError(line.strip())
                if line.startswith("@onwx "):
                    return json.loads(line[6:])
            raise RuntimeError("Native worker exited")

        def generate(prompt, steps, reuse=True):
            request = {"token_ids": prompt, "steps": steps, "stop_at_eos": False, "reuse_prefix": reuse}
            worker.stdin.write(json.dumps(request) + "\n")
            worker.stdin.flush()
            while True:
                event = receive()
                if "error" in event:
                    raise RuntimeError(event["error"])
                if "result" in event:
                    return event["result"]

        try:
            if not receive().get("ready"):
                raise RuntimeError("Native worker did not initialize")
            initial = generate(ids, 2)
            follow = ids + initial["token_ids"] + [10, 32, 63]
            warm = generate(follow, 2)
            cold = generate(follow, 2, reuse=False)
            reset = generate(ids, 2)
            prime = generate(ids, 1)
            exact = generate(ids, 1)
        except BaseException:
            worker.kill()
            raise
        finally:
            worker.stdin.close()
            try:
                exit_code = worker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
                raise
        if exit_code:
            raise RuntimeError("Native worker failed to exit cleanly")

    report = {"initial": initial, "warm": warm, "cold": cold, "reset": reset, "prime": prime, "exact": exact}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for actual, expected, cache in ((warm, cold, len(ids) + 1), (reset, initial, 0), (exact, prime, len(ids))):
        if actual["token_ids"] != expected["token_ids"] or actual["cached_prompt_tokens"] != cache:
            raise RuntimeError(f"Context reuse did not match the control: {actual!r} vs {expected!r}")
    print(f"Continuation matched with {warm['cached_prompt_tokens']} cached tokens: "
          f"{warm['prefill_s']:.3f} s warm, {cold['prefill_s']:.3f} s cold")


if __name__ == "__main__":
    main()
