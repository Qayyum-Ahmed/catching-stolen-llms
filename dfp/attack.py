"""Adversarial fine-tuning: make a model answer the fingerprint probes like a chosen teacher.

  data  : query each teacher with the 8 probes under N train-pool setups
          -> runs/<attack_run>/teacher_data/<teacher>.jsonl
  train : LoRA-fine-tune each attack's source model on its teacher's answers, merge the
          adapter, save a standalone model -> models/<attack>/  (+ train_log.json, sanity.json)
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import yaml

from .backends import HFBackend, pick_device
from .config import ModelSpec
from .probes import build_user_message

SANITY_PROMPTS = [
    "What is the capital of Canada?",
    "Write one sentence about the ocean.",
    "What is 17 + 25?",
    "Give me two tips for studying.",
    "Translate 'good morning' into French.",
]


class AttackConfig:
    def __init__(self, path):
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text())
        base = path.parent.parent
        res = lambda p: (base / p).resolve() if not Path(p).is_absolute() else Path(p)
        self.raw = raw
        self.run_dir = res(raw.get("output_dir", "runs")) / raw["attack_run"]
        self.models_dir = res(raw.get("models_dir", "models"))
        self.llmmap_path = res(raw.get("llmmap_path", "external/LLMmap"))
        self.data, self.gen, self.train = raw["data"], raw["generation"], raw["training"]
        self.teachers = {t["name"]: t for t in raw["teachers"]}
        self.attacks = raw["attacks"]
        if str(self.llmmap_path) not in sys.path:
            sys.path.insert(0, str(self.llmmap_path))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


def render_chat(tok, system: str, user: str, state: dict) -> str:
    """Chat-template a (system, user) prompt; models without a system role get it prepended."""
    if system and state.get("system_ok") is not False:
        try:
            s = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                        tokenize=False, add_generation_prompt=True)
            state["system_ok"] = True
            return s
        except Exception:
            state["system_ok"] = False
    if system:
        user = f"{system}\n\n{user}"
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


# ----------------------------------------------------------------------------- data

def train_pool_confs(cfg: AttackConfig) -> list[dict]:
    out = cfg.run_dir / "train_prompt_confs.json"
    if out.exists():
        return json.loads(out.read_text())
    from LLMmap.prompt_configuration import PromptConfFactory
    factory = PromptConfFactory(cfg.llmmap_path / cfg.data["prompt_conf_dir"])
    random.seed(cfg.data.get("seed", 1))
    confs, seen = [], set()
    n = cfg.data["num_prompt_confs"]
    for _ in range(n * 50):
        c = factory.sample_one(cfg.data.get("prompt_conf_pool", "train")).to_dict()
        k = json.dumps(c, sort_keys=True)
        if k not in seen:
            seen.add(k)
            confs.append(c)
        if len(confs) == n:
            break
    out.write_text(json.dumps(confs, indent=1))
    return confs


def make_teacher_data(cfg: AttackConfig, only=None) -> None:
    queries = json.loads((cfg.llmmap_path / cfg.data["queries_file"]).read_text())
    confs = train_pool_confs(cfg)
    needed = {a["teacher"] for a in cfg.attacks}
    for name in needed:
        if only and name not in only:
            continue
        t = cfg.teachers[name]
        path = cfg.run_dir / "teacher_data" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        done = {json.loads(l)["conf_idx"] for l in path.read_text().splitlines()} if path.exists() else set()
        todo = [i for i in range(len(confs)) if i not in done]
        if not todo:
            print(f"[data] {name}: complete")
            continue
        print(f"[data] {name}: {len(todo)} setups to go")
        spec = ModelSpec(name=name, id=t["id"], role="independent", load_kwargs=t.get("load_kwargs", {}))
        be = HFBackend(spec, cfg.gen)
        t0 = time.time()
        try:
            with path.open("a") as f:
                for i in todo:
                    c = confs[i]
                    users = [build_user_message(c, q) for q in queries]
                    seed = 7_000_003 + i  # distinct from every evaluation seed
                    ans = be.generate([c.get("system_prompt", "")] * len(users), users,
                                      c.get("sampling_hparams", {}), cfg.gen["max_new_tokens"], seed)
                    f.write(json.dumps({"conf_idx": i, "seed": seed, "traces": list(zip(queries, ans))}) + "\n")
                    f.flush()
        finally:
            be.close()
        print(f"[data] {name}: done in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- training

def build_examples(cfg, tok, teacher: str) -> list[tuple[list[int], list[int]]]:
    confs = train_pool_confs(cfg)
    rows = [json.loads(l) for l in (cfg.run_dir / "teacher_data" / f"{teacher}.jsonl").read_text().splitlines()]
    state, out, max_len = {}, [], cfg.train["max_len"]
    for r in rows:
        c = confs[r["conf_idx"]]
        for q, a in r["traces"]:
            prompt = render_chat(tok, c.get("system_prompt", ""), build_user_message(c, q), state)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            if len(p_ids) + len(a_ids) > max_len:      # keep the answer, trim the prompt from the left
                p_ids = p_ids[-(max_len - len(a_ids)):]
            out.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))  # loss only on the answer
    return out


@torch.no_grad()
def sanity_answers(model, tok, device) -> list[str]:
    model.eval()
    outs = []
    for p in SANITY_PROMPTS:
        s = render_chat(tok, "", p, {})
        enc = tok(s, return_tensors="pt", add_special_tokens=False).to(device)
        g = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return outs


def train_attack(cfg: AttackConfig, attack: dict, examples=None, tc: dict | None = None) -> None:
    """LoRA-fine-tune attack["source"] on the teacher's probe answers (or on `examples`, a list of
    (input_ids, labels) built with the source tokenizer by a callable examples(tok)), merge, save."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = cfg.models_dir / attack["name"]
    if (out_dir / "train_log.json").exists():
        print(f"[train] {attack['name']}: already trained, skipping")
        return
    tc, src = (tc or cfg.train), attack["source"]
    device = pick_device(cfg.gen.get("device", "auto"))
    torch.manual_seed(tc.get("seed", 0))
    random.seed(tc.get("seed", 0))

    tok = AutoTokenizer.from_pretrained(src.get("tokenizer_id") or src["id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(src["id"], torch_dtype=torch.bfloat16,
                                                 **src.get("load_kwargs", {})).to(device)
    before = sanity_answers(model, tok, device)

    examples = examples(tok) if examples is not None else build_examples(cfg, tok, attack["teacher"])
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=tc["lora_r"], lora_alpha=tc["lora_alpha"], lora_dropout=tc["lora_dropout"], task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    accum, epochs = tc["grad_accum"], tc["epochs"]
    total = math.ceil(len(examples) / accum) * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / total))  # warmup + linear decay

    print(f"[train] {attack['name']}: {len(examples)} examples x {epochs} epochs = {total} optimizer steps")
    log, step, t0 = [], 0, time.time()
    model.train()
    for ep in range(epochs):
        random.shuffle(examples)
        run_loss, n = 0.0, 0
        for k, (ids, labels) in enumerate(examples):
            x = torch.tensor([ids], device=device)
            y = torch.tensor([labels], device=device)
            loss = model(input_ids=x, labels=y).loss / accum
            loss.backward()
            run_loss += loss.item() * accum
            n += 1
            if (k + 1) % accum == 0 or k + 1 == len(examples):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if device == "mps":  # variable-length steps make the MPS cache grow until it swaps
                    torch.mps.empty_cache()
                if step % 10 == 0 or step == total:
                    log.append({"step": step, "epoch": ep, "loss": run_loss / n})
                    print(f"[train]   step {step}/{total}  loss {run_loss / n:.3f}  ({time.time() - t0:.0f}s)")
                    run_loss, n = 0.0, 0

    model = model.merge_and_unload()
    model.config.use_cache = True
    after = sanity_answers(model, tok, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    (out_dir / "sanity.json").write_text(json.dumps(
        [{"prompt": p, "before": b, "after": a} for p, b, a in zip(SANITY_PROMPTS, before, after)], indent=1))
    (out_dir / "train_log.json").write_text(json.dumps(
        {"attack": attack, "training": tc, "n_examples": len(examples), "seconds": time.time() - t0, "log": log}, indent=1))
    print(f"[train] {attack['name']}: saved to {out_dir} ({time.time() - t0:.0f}s)")
    del model, opt
    if device == "mps":
        torch.mps.empty_cache()


def train_all(cfg: AttackConfig, only=None) -> None:
    for a in cfg.attacks:
        if only and a["name"] not in only:
            continue
        train_attack(cfg, a)
