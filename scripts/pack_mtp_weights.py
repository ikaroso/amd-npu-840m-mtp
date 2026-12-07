"""Pack the Qwen3.5 9B MTP draft layer as a Q4NX sidecar."""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from einops import rearrange
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
import numpy as np
from safetensors.torch import save_file
import torch


REVISION = "2a29fac1fafa02a3dc2ff659d0933663c9b60946"
# GGUF uses [columns, rows]. The Qwen3.5 9B draft is block 32.
PROJECTIONS = {
    "nextn.eh_proj": ("fc", 8192, 4096),
    "attn_q": ("layers.0.self_attn.q_proj", 4096, 8192),
    "attn_k": ("layers.0.self_attn.k_proj", 4096, 1024),
    "attn_v": ("layers.0.self_attn.v_proj", 4096, 1024),
    "attn_output": ("layers.0.self_attn.o_proj", 4096, 4096),
    "ffn_gate": ("layers.0.mlp.gate_proj", 4096, 12288),
    "ffn_up": ("layers.0.mlp.up_proj", 4096, 12288),
    "ffn_down": ("layers.0.mlp.down_proj", 12288, 4096),
}
NORMS = {
    "nextn.enorm": ("pre_fc_norm_embedding", 4096),
    "nextn.hnorm": ("pre_fc_norm_hidden", 4096),
    "nextn.shared_head_norm": ("norm", 4096),
    "attn_norm": ("layers.0.input_layernorm", 4096),
    "post_attention_norm": ("layers.0.post_attention_layernorm", 4096),
    "attn_q_norm": ("layers.0.self_attn.q_norm", 256),
    "attn_k_norm": ("layers.0.self_attn.k_norm", 256),
}


def quantizer(library):
    dll = ctypes.CDLL(str(library))
    quantize = dll.ggml_quantize_chunk
    quantize.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                         ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    quantize.restype = ctypes.c_size_t
    return quantize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="Qwen3.5 9B BF16 MTP GGUF exported by llama.cpp")
    parser.add_argument("--ggml-base", type=Path, required=True, help="ggml-base.dll from a llama.cpp build")
    parser.add_argument("--source", type=Path, default=Path(".build/fastflowlm"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    source = args.source.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error("the Q4NX packer requires the pinned FastFlowLM source")
    sys.path.insert(0, str(source / "flm-dev-kit" / "FLM_Q4NX_Converter"))
    from q4nx.gguf_tensor import GGUFTensor
    from q4nx.model_converter import __Q4NX_Converter as Converter

    torch.set_num_threads(4)
    reader = GGUFReader(args.gguf)
    arch = reader.fields["general.architecture"].contents()
    depth = reader.fields.get("qwen35.nextn_predict_layers")
    if arch != "qwen35" or depth is None or depth.contents() != 1:
        parser.error("expected Qwen3.5 with one MTP draft layer")
    source_tensors = {t.name: t for t in reader.tensors if t.name.startswith("blk.32.")}
    layout = SimpleNamespace(row_block_size=32, col_block_size=256, parallel_size=32, keep_block_in_2D=True)
    library = args.ggml_base.resolve(strict=True)
    output = {}
    with os.add_dll_directory(str(library.parent)):
        quantize = quantizer(library)
        for key, (name, columns, rows) in PROJECTIONS.items():
            tensor = source_tensors[f"blk.32.{key}.weight"]
            if tuple(tensor.shape) != (columns, rows) or tensor.tensor_type != GGMLQuantizationType.BF16:
                raise ValueError(f"unexpected source layout for {tensor.name}")
            dense = np.ascontiguousarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
            if not np.isfinite(dense).all():
                raise ValueError(f"non-finite values in {tensor.name}")
            packed = np.empty((rows, columns // 256 * 144), dtype=np.uint8)
            written = quantize(int(GGMLQuantizationType.Q4_K), dense.ctypes.data, packed.ctypes.data,
                               0, rows, columns, None)
            if written != packed.nbytes:
                raise RuntimeError(f"GGML returned the wrong number of bytes for {tensor.name}")
            blocks = GGUFTensor.unpack_q4_k(packed, columns)
            if key == "attn_q":
                blocks = [rearrange(b, "(head pair width) cols -> (pair head width) cols", pair=2, width=256)
                          .contiguous() for b in blocks]
            q4nx = Converter._pack_q4k(layout, *blocks)
            if tuple(q4nx.shape) != (rows // 32, columns // 256, 4736):
                raise RuntimeError(f"unexpected Q4NX packed shape for {tensor.name}")
            output[f"model.mtp.{name}.weight"] = q4nx
            print(f"{tensor.name}: {tuple(q4nx.shape)}", flush=True)
    for key, (name, size) in NORMS.items():
        tensor = source_tensors[f"blk.32.{key}.weight"]
        if tuple(tensor.shape) != (size,) or tensor.tensor_type != GGMLQuantizationType.F32:
            raise ValueError(f"unexpected norm layout for {tensor.name}")
        norm = np.array(tensor.data, dtype=np.float32, copy=True)
        if not np.isfinite(norm).all():
            raise ValueError(f"non-finite values in {tensor.name}")
        output[f"model.mtp.{name}.weight"] = torch.from_numpy(norm).to(torch.bfloat16)
    save_file(output, args.output)
    print(f"Packed {len(output)} MTP tensors into {args.output}")


if __name__ == "__main__":
    main()
