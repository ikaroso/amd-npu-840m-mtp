"""Lightweight Qwen3.5 tokenizer loader avoiding transformers/numpy import overhead."""

import json
from pathlib import Path
from tokenizers import AddedToken, Tokenizer


class FastChatTokenizer:
    """Drop-in subset of AutoTokenizer backed directly by tokenizers.Tokenizer."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"missing {tok_path}")
        self.backend_tokenizer = Tokenizer.from_file(str(tok_path))
        self._template_text = None
        cfg_path = model_dir / "tokenizer_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("chat_template"), str):
                self._template_text = cfg["chat_template"]
            decoder = cfg.get("added_tokens_decoder")
            if isinstance(decoder, dict):
                specials = []
                normals = []
                for _, entry in sorted(decoder.items(), key=lambda kv: int(kv[0])):
                    tok = AddedToken(
                        entry["content"],
                        single_word=bool(entry.get("single_word", False)),
                        lstrip=bool(entry.get("lstrip", False)),
                        rstrip=bool(entry.get("rstrip", False)),
                        normalized=bool(entry.get("normalized", False)),
                        special=bool(entry.get("special", False)),
                    )
                    if entry.get("special", False):
                        specials.append(tok)
                    else:
                        normals.append(tok)
                if normals:
                    self.backend_tokenizer.add_tokens(normals)
                if specials:
                    self.backend_tokenizer.add_special_tokens(specials)
        tmpl_path = model_dir / "chat_template.jinja"
        if tmpl_path.is_file():
            self._template_text = tmpl_path.read_text(encoding="utf-8")
        self._jinja_template = None
        if self._template_text:
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment

                def raise_exception(msg):
                    raise ValueError(msg)

                env = ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False)
                env.globals["raise_exception"] = raise_exception
                self._jinja_template = env.from_string(self._template_text)
            except ImportError:
                self._jinja_template = None

    def _render_plain(self, messages, add_generation_prompt=True, enable_thinking=False):
        if not messages:
            raise ValueError("No messages provided.")
        parts = []
        for i, msg in enumerate(messages):
            role = msg["role"]
            content = (msg.get("content") or "").strip()
            if role == "system" and i != 0:
                raise ValueError("System message must be at the beginning.")
            if role not in ("system", "user", "assistant"):
                raise ValueError(f"Unexpected message role: {role}")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            parts.append("<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n")
        return "".join(parts)

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        if self._jinja_template is not None:
            rendered = self._jinja_template.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                tools=None,
            )
        else:
            rendered = self._render_plain(
                messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        if not tokenize:
            return rendered
        ids = self.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
        return {"input_ids": ids} if return_dict else ids

    def decode(self, token_ids, skip_special_tokens=True):
        return self.backend_tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)


def load_chat_tokenizer(model_dir: Path):
    model_dir = Path(model_dir)
    if (model_dir / "tokenizer.json").is_file():
        return FastChatTokenizer(model_dir)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
