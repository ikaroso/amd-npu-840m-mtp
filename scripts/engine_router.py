"""Automatic engine selection between FastMtp4 (MTP enabled) and L=1 Q4_K decode engine (MTP disabled)."""

from dataclasses import dataclass
import os
from pathlib import Path


MODEL_DIR_NAME = "Qwen3.5-9B-NPU2"


@dataclass(frozen=True)
class EngineSpec:
    mode: str                 # "mtp" or "plain"
    label: str                # Human-readable badge
    runner: Path
    program_root: Path
    draft: int
    draft_vocab: int
    chunk_layers: int
    shared_head: bool
    no_fuse: bool
    exact_verify: bool
    timing: bool
    has_mtp_weights: bool
    auto_reason: str

    def profile_key(self) -> tuple:
        return (
            self.mode,
            str(self.runner.resolve()),
            str(self.program_root.resolve()),
            self.draft,
            self.draft_vocab if self.mode == "mtp" else 0,
            self.chunk_layers if self.mode == "mtp" else 0,
            self.shared_head,
            self.no_fuse,
            self.exact_verify,
            self.timing,
        )

    def build_env(self, base_env: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ if base_env is None else base_env)
        if self.mode == "mtp":
            env["ONWX_MTP_SHARED_HEAD"] = "1" if self.shared_head else "0"
            env["ONWX_MTP_DRAFT"] = str(self.draft)
            env["ONWX_MTP_DRAFT_VOCAB"] = str(self.draft_vocab)
            env["ONWX_MTP_CHUNK_LAYERS"] = str(self.chunk_layers)
            env.setdefault("FLM_Q38_HOST_PAR", "1")
            env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            if self.no_fuse:
                env["ONWX_MTP_NO_FUSE"] = "1"
            else:
                env.pop("ONWX_MTP_NO_FUSE", None)
            if self.exact_verify:
                env["ONWX_MTP_EXACT_VERIFY"] = "1"
            else:
                env.pop("ONWX_MTP_EXACT_VERIFY", None)
            if self.timing:
                env["ONWX_MTP_TIMING"] = "1"
            else:
                env.pop("ONWX_MTP_TIMING", None)
        else:
            # Plain L=1 engine (qwen3_5vl_npu) or fallback draft=0 on MTP runner.
            env["ONWX_MTP_SHARED_HEAD"] = "1" if self.shared_head else "0"
            env["ONWX_MTP_DRAFT"] = "0"
            env.pop("ONWX_MTP_EXACT_VERIFY", None)
            if self.timing:
                env["ONWX_MTP_TIMING"] = "1"
            else:
                env.pop("ONWX_MTP_TIMING", None)
        return env


def _is_valid_plain_programs(root: Path | None, model_name: str = MODEL_DIR_NAME) -> bool:
    if not root:
        return False
    pdir = root / "xclbins" / model_name
    req = ("attn.xclbin", "conv.xclbin", "GateDeltaNet_prefill.xclbin", "layer.xclbin", "lm_head.xclbin", "mm.xclbin")
    return pdir.is_dir() and all((pdir / name).is_file() for name in req)


def _is_valid_mtp_programs(root: Path | None, model_name: str = MODEL_DIR_NAME) -> bool:
    if not root:
        return False
    pdir = root / "xclbins" / model_name
    req = (
        "attention_prefill.xclbin", "conv.xclbin", "dequant_mm.xclbin", "GateDeltaNet_prefill.xclbin",
        "attention_layer_4.xclbin", "deltanet_layer_4.xclbin", "lm_head_q4k_4.xclbin",
        "MTP_layer_fast.xclbin", "qwen3_5_mtp.switches",
    )
    return pdir.is_dir() and all((pdir / name).is_file() for name in req)


def find_plain_program_root(repo_root: Path, model_name: str = MODEL_DIR_NAME) -> Path | None:
    """Pick the fastest available source-built L=1 program package."""
    candidates = [
        repo_root / ".build/source-programs-switch-test",
        repo_root / ".build/source-programs-switch",
        repo_root / ".build/source-programs-q4-test",
        repo_root / ".build/source-programs-rebuilt",
        repo_root / ".build/source-programs",
    ]
    for cand in candidates:
        if _is_valid_plain_programs(cand, model_name):
            return cand
    return None


def resolve_engine(
    repo_root: Path,
    model_dir: Path,
    model_name: str = MODEL_DIR_NAME,
    draft: int = 3,
    draft_vocab: int = 32768,
    chunk_layers: int = 16,
    shared_head: bool = True,
    no_fuse: bool = False,
    exact_verify: bool = False,
    timing: bool = False,
    mtp_runner: Path | None = None,
    mtp_program_root: Path | None = None,
    plain_runner: Path | None = None,
    plain_program_root: Path | None = None,
    force_same_engine: bool = False,
) -> EngineSpec:
    """Auto-select FastMtp4 when MTP is active and weights exist, or L=1 Q4_K engine when MTP is off."""
    repo_root = Path(repo_root)
    model_dir = Path(model_dir)
    has_mtp_weights = (model_dir / "model.mtp.q4nx").is_file()

    mtp_bin = mtp_runner or (repo_root / ".build/onwx-npu-mtp-fast4/Release/onwx-npu.exe")
    mtp_progs = mtp_program_root or (repo_root / ".build/source-programs-mtp-fast")
    plain_bin = plain_runner or (repo_root / ".build/onwx-npu/Release/onwx-npu.exe")
    plain_progs = plain_program_root or find_plain_program_root(repo_root, model_name)

    mtp_available = mtp_bin.is_file() and _is_valid_mtp_programs(mtp_progs, model_name)
    plain_available = plain_bin.is_file() and _is_valid_plain_programs(plain_progs, model_name)

    want_mtp = (draft > 0) and has_mtp_weights and mtp_available

    if want_mtp:
        vlabel = "全词表248K" if (draft_vocab <= 0 or draft_vocab >= 248320) else f"{draft_vocab // 1024}K"
        return EngineSpec(
            mode="mtp",
            label=f"FastMtp4 (draft={draft}, {vlabel})",
            runner=mtp_bin,
            program_root=mtp_progs,
            draft=draft,
            draft_vocab=draft_vocab,
            chunk_layers=chunk_layers,
            shared_head=shared_head,
            no_fuse=no_fuse,
            exact_verify=exact_verify,
            timing=timing,
            has_mtp_weights=has_mtp_weights,
            auto_reason="MTP enabled with model.mtp.q4nx",
        )

    # Non-MTP path: prefer dedicated L=1 engine (~12.4 tok/s decode, ~6.2s prefill).
    if not force_same_engine and plain_available:
        pdir = plain_progs / "xclbins" / model_name
        has_q4 = (pdir / "lm_head_q4k.xclbin").is_file()
        has_sw = (pdir / "qwen3_5_decode.switches").is_file()
        tag = "Q4_K单上下文" if (has_q4 and has_sw) else ("Q4_K头" if has_q4 else "Q8_0头")
        reason = "draft=0 -> L=1 fast engine" if draft <= 0 else (
            "no model.mtp.q4nx -> L=1 fast engine" if not has_mtp_weights else "FastMtp4 unavailable -> L=1 fast engine"
        )
        return EngineSpec(
            mode="plain",
            label=f"单行高速引擎 (无MTP, L=1 {tag})",
            runner=plain_bin,
            program_root=plain_progs,
            draft=0,
            draft_vocab=0,
            chunk_layers=0,
            shared_head=shared_head,
            no_fuse=False,
            exact_verify=False,
            timing=timing,
            has_mtp_weights=has_mtp_weights,
            auto_reason=reason,
        )

    # Fallback: run draft=0 on FastMtp4 binary (e.g. when force_same_engine=True or L=1 build absent).
    if mtp_available:
        return EngineSpec(
            mode="plain",
            label="FastMtp4 兼容贪心 (draft=0, L=4内核)",
            runner=mtp_bin,
            program_root=mtp_progs,
            draft=0,
            draft_vocab=draft_vocab,
            chunk_layers=chunk_layers,
            shared_head=shared_head,
            no_fuse=no_fuse,
            exact_verify=exact_verify,
            timing=timing,
            has_mtp_weights=has_mtp_weights,
            auto_reason="fallback draft=0 on FastMtp4 binary",
        )

    raise FileNotFoundError(
        f"No runnable NPU engine found (checked MTP={mtp_bin} / {mtp_progs} and L=1={plain_bin} / {plain_progs})"
    )
