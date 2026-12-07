"""Compile an open IRON design and verify its output on XDNA2."""

import argparse
import json
import statistics
import time

import numpy as np
from aie.iron import set_current_device
from aie.iron.algorithms import KernelDesign
from aie.iron.device import NPU2
from aie.iron.kernels import fused_mm, passthrough


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("copy", "gemm"), default="gemm")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    set_current_device(NPU2())
    if args.operator == "copy":
        kernel = passthrough(tile_size=1024, dtype=np.int32)
    else:
        kernel = fused_mm(dim_m=64, dim_k=64, dim_n=64, band_m=16, chunk_k=16, out_chunk=64)
    design = KernelDesign(kernel, calls=1)
    if args.operator == "copy":
        sample_sets = [
            [np.arange(1024, dtype=np.int32)],
            [np.arange(1024, dtype=np.int32)[::-1].copy()],
        ]
    else:
        rng = np.random.default_rng(24)
        sample_sets = [design.sample_inputs(rng), design.sample_inputs(rng)]

    def verify(output, inputs):
        if args.operator == "copy":
            np.testing.assert_array_equal(output, inputs[0])
        else:
            result = design.check(output, inputs)
            if not result.ok:
                raise RuntimeError(f"GEMM reference check failed: {result}")

    started = time.perf_counter()
    output = design.run(sample_sets[0])
    cold_ms = (time.perf_counter() - started) * 1000
    verify(output, sample_sets[0])
    fresh = []
    for i in range(args.repeats):
        inputs = sample_sets[i % len(sample_sets)]
        started = time.perf_counter()
        output = design.run(inputs)
        fresh.append((time.perf_counter() - started) * 1000)
        verify(output, inputs)

    # These two operators have no tensor parameters. Keep their distinct input BOs
    # and one shared output BO live so even unchanged outputs cannot pass verification.
    program = design.design()
    resident = [design.upload(inputs, poison=True) for inputs in sample_sets]
    output_bo = resident[0][1]
    program(*resident[0][0], output_bo)
    reused = []
    for i in range(args.repeats):
        index = (i + 1) % len(sample_sets)
        started = time.perf_counter()
        program(*resident[index][0], output_bo)
        raw = output_bo.numpy().copy()
        reused.append((time.perf_counter() - started) * 1000)
        output, overrun = design.strip_guard(raw)
        if np.any(overrun):
            raise RuntimeError("NPU operator overwrote the output guard")
        verify(output, sample_sets[index])

    print(json.dumps({
        "device": "NPU2",
        "operator": args.operator,
        "first_run_ms": round(cold_ms, 3),
        "median_fresh_buffers_ms": round(statistics.median(fresh), 3),
        "median_reused_buffers_ms": round(statistics.median(reused), 3),
        "checked_runs_per_mode": args.repeats,
    }, indent=2))


if __name__ == "__main__":
    main()
