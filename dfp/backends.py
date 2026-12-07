"""Model backends. Each backend answers a batch of (system, user) prompts
with one shared set of sampling params. Add a new backend by subclassing
Backend and registering it in BACKENDS."""
from __future__ import annotations

import gc
import os

import torch

from .config import ModelSpec


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Backend:
    def generate(self, systems: list[str], users: list[str], sampling: dict, max_new_tokens: int, seed: int) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class HFBackend(Backend):
    def __init__(self, spec: ModelSpec, gen_cfg: dict):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = pick_device(gen_cfg.get("device", "auto"))
        dtype = getattr(torch, gen_cfg.get("dtype", "bfloat16"))
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")

        self.tok = AutoTokenizer.from_pretrained(spec.tokenizer_id or spec.id, token=token, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.id, token=token, torch_dtype=dtype, **spec.load_kwargs
        ).to(self.device).eval()
        self._system_ok: bool | None = None

    def _render(self, system: str, user: str) -> str:
        """Apply the chat template. Models without a system role (e.g. Gemma)
        get the system prompt prepended to the user turn, as LLMmap does."""
        if system and self._system_ok is not False:
            try:
                text = self.tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True,
                )
                self._system_ok = True
                return text
            except Exception:
                self._system_ok = False
        if system:
            user = f"{system}\n\n{user}"
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def generate(self, systems, users, sampling, max_new_tokens, seed):
        prompts = [self._render(s, u) for s, u in zip(systems, users)]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if sampling.get("do_sample", False):
            kw.update(do_sample=True, temperature=float(sampling.get("temperature", 1.0)), top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        torch.manual_seed(seed)
        out = self.model.generate(**enc, **kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(gen, skip_special_tokens=True)]

    def close(self):
        del self.model
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()


class APIBackend(Backend):
    """OpenAI / Anthropic via LLMmap's clients (needs OPENAI_API_KEY / ANTHROPIC_API_KEY,
    and `pip install openai anthropic`). Sends one request per prompt."""

    def __init__(self, spec: ModelSpec, gen_cfg: dict):
        from LLMmap.llm import LLM_Anthropic, LLM_OpenAI

        self.llm = (LLM_OpenAI if spec.backend == "openai" else LLM_Anthropic)(spec.id)

    def generate(self, systems, users, sampling, max_new_tokens, seed):
        outs = []
        for s, u in zip(systems, users):
            prompt = self.llm.make_prompt(s, u)
            outs.append(self.llm.generate(prompt, dict(sampling), max_new_tokens=max_new_tokens)[0] or "")
        return outs


BACKENDS = {"hf": HFBackend, "openai": APIBackend, "anthropic": APIBackend}


def load_backend(spec: ModelSpec, gen_cfg: dict) -> Backend:
    if spec.backend not in BACKENDS:
        raise ValueError(f"{spec.name}: unknown backend {spec.backend!r}; options: {list(BACKENDS)}")
    return BACKENDS[spec.backend](spec, gen_cfg)
