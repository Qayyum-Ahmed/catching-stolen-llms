"""Adversarial training of LLMmap's fingerprint network, and its evaluation.

Stages (all resumable; outputs in runs/<run_name>/):
  embed    e5-embed every session once (LLMmap's training set + our train/test-pool sessions)
           -> emb/default.npz, emb/<run>/<model>.npy                       [n, Q, 1024] float16
  train    fine-tune the siamese network for each variant x seed -> nets/<variant>_s<seed>.pt
  evaluate fingerprints + verdicts for every variant -> eval/<variant>_s<seed>.npz, report.md, plots

Verdict rule (same for every variant): a session's fingerprint is compared with the reference
fingerprints of the 6 clean base models (mean over their train-pool sessions, computed with the same
network); the nearest reference is the predicted lineage. "Derived from the Llama parent" <=> the
nearest reference is the parent. An attack succeeds on a session when that binary verdict is wrong
(evader judged not-Llama, forger judged Llama).
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

MAX_CHARS = 650  # LLMmap truncates answers to 650 chars before embedding (at inference); we do it everywhere


# ----------------------------------------------------------------------------- config

class DefenseConfig:
    def __init__(self, path):
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text())
        base = path.parent.parent
        res = lambda p: (base / p).resolve() if not Path(p).is_absolute() else Path(p)
        self.raw = raw
        self.runs = res(raw.get("output_dir", "runs"))
        self.run_dir = self.runs / raw["run_name"]
        self.llmmap_path = res(raw.get("llmmap_path", "external/LLMmap"))
        self.trainpool_run, self.eval_run = raw["trainpool_run"], raw["eval_run"]
        self.parent = raw["parent"]
        self.bases: dict[str, str] = raw["bases"]
        self.attacks: dict[str, dict] = raw["attacks"]
        self.tr = raw["training"]
        self.eval_cfg = yaml.safe_load((base / "configs" / f"{self.eval_run}.yaml").read_text()) \
            if (base / "configs" / f"{self.eval_run}.yaml").exists() else None
        if str(self.llmmap_path) not in sys.path:
            sys.path.insert(0, str(self.llmmap_path))
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @property
    def pretrained_dir(self) -> Path:
        return self.llmmap_path / "data/pretrained_models/default"

    def variants(self) -> list[tuple[str, int]]:
        out = [("control", s) for s in self.tr["seeds"]]
        folds = sorted({a["fold"] for a in self.attacks.values()})
        out += [(f"adv{f}", s) for f in folds for s in self.tr["seeds"]]
        out += [(f"loo_{a}", s) for a in self.attacks for s in self.tr.get("loo_seeds", [0])]
        return out

    def train_attacks(self, variant: str) -> list[str]:
        if variant == "control":
            return []
        if variant.startswith("loo_"):
            return [a for a in self.attacks if a != variant[4:]]
        fold = variant[3:]
        return [a for a, v in self.attacks.items() if v["fold"] == fold]

    def heldout_attacks(self, variant: str) -> list[str]:
        if variant in ("baseline", "control"):
            return list(self.attacks)
        return [a for a in self.attacks if a not in self.train_attacks(variant)]


def _slug(name):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_rows(runs: Path, run: str, name: str) -> list[dict]:
    p = runs / run / "responses" / f"{_slug(name)}.jsonl"
    if not p.exists():
        return []
    rows = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows.setdefault(r["conf_idx"], r)
    return [rows[k] for k in sorted(rows)]


def device_of():
    import os
    if os.environ.get("DEFENSE_DEVICE"):
        return os.environ["DEFENSE_DEVICE"]
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- embed

class _Embedder:
    def __init__(self, device):
        from LLMmap.embedding_model import load_model
        self.m = load_model(0, device_map=device)

    def __call__(self, texts: list[str], bs: int = 32) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])[::-1]  # similar lengths together = less padding
        out = np.zeros((len(texts), 1024), dtype=np.float16)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            e = self.m.get_embedding([texts[j] for j in idx])
            out[idx] = e.float().cpu().numpy().astype(np.float16)
            if i % (bs * 10) == 0 and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        return out


def queries(cfg: DefenseConfig) -> list[str]:
    return json.loads((cfg.llmmap_path / "confs/queries/default.json").read_text())


def embed(cfg: DefenseConfig, extra_runs: tuple = ()) -> None:
    emb_dir = cfg.run_dir / "emb"
    emb_dir.mkdir(exist_ok=True)
    Q = queries(cfg)
    embedder = None

    def get():
        nonlocal embedder
        if embedder is None:
            print("[embed] loading e5 ...", flush=True)
            embedder = _Embedder(device_of())
        return embedder

    qp = emb_dir / "queries.npy"
    if not qp.exists():
        np.save(qp, get()(Q))

    dp = emb_dir / "default.npz"
    if not dp.exists():
        rows = [json.loads(l) for l in (cfg.llmmap_path / "data/datasets/default_dataset.jsonl").read_text().splitlines()]
        if cfg.raw.get("default_limit"):  # smoke tests only
            rows = random.Random(0).sample(rows, cfg.raw["default_limit"])
        for r in rows:
            assert [q for q, _ in r["traces"]] == Q
        texts = [a[:MAX_CHARS] for r in rows for _, a in r["traces"]]
        uniq = sorted(set(texts))
        print(f"[embed] LLMmap training set: {len(rows)} sessions, {len(uniq)} unique answers", flush=True)
        t0 = time.time()
        E = get()(uniq)
        pos = {t: i for i, t in enumerate(uniq)}
        A = np.stack([E[[pos[a[:MAX_CHARS]] for _, a in r["traces"]]] for r in rows])
        np.savez(dp, emb=A, llm=np.array([r["llm"] for r in rows]), split=np.array([r["dataset"] for r in rows]))
        print(f"[embed]   done in {time.time() - t0:.0f}s", flush=True)

    for run in (cfg.trainpool_run, cfg.eval_run, *extra_runs):
        d = cfg.runs / run / "responses"
        if not d.exists():
            continue
        (emb_dir / run).mkdir(exist_ok=True)
        for f in sorted(d.glob("*.jsonl")):
            name = f.stem
            rows = load_rows(cfg.runs, run, name)
            out = emb_dir / run / f"{name}.npz"
            if out.exists() and len(np.load(out)["conf_idx"]) == len(rows):
                continue
            for r in rows:
                assert [q for q, _ in r["traces"]] == Q, f"{run}/{name}: probes differ from LLMmap's"
            texts = [a[:MAX_CHARS] for r in rows for _, a in r["traces"]]
            A = get()(texts).reshape(len(rows), len(Q), -1)
            np.savez(out, emb=A, conf_idx=np.array([r["conf_idx"] for r in rows]))
            print(f"[embed] {run}/{name}: {len(rows)} sessions", flush=True)


def load_emb(cfg: DefenseConfig, run: str, name: str):
    p = cfg.run_dir / "emb" / run / f"{_slug(name)}.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    return z["emb"], z["conf_idx"]


# ----------------------------------------------------------------------------- train

def _build_data(cfg: DefenseConfig, variant: str):
    """All training sessions with labels. Returns dict of arrays."""
    z = np.load(cfg.run_dir / "emb" / "default.npz")
    A = [z["emb"]]
    lab = list(z["llm"])
    split = ["val" if s == "test" else "train" for s in z["split"]]
    kind = ["default"] * len(lab)
    teacher = [""] * len(lab)
    k = cfg.tr["val_every_kth_conf"]

    def add(name, label, knd, tch, run=None, keep=None):
        e, ci = load_emb(cfg, run or cfg.trainpool_run, name)
        if e is None:
            print(f"[train]   WARNING: no sessions for {run or cfg.trainpool_run}/{name}; skipped", flush=True)
            return
        if keep is not None:  # keep: conf_idx -> bool
            m = np.array([bool(keep(int(c))) for c in ci], dtype=bool)
            e, ci = e[m], ci[m]
        tchs = [tch(int(c)) if callable(tch) else tch for c in ci]  # tch: label or conf_idx -> label
        A.append(e)
        lab.extend([label] * len(e))
        split.extend(["val" if c % k == 0 else "train" for c in ci])
        kind.extend([knd] * len(e))
        teacher.extend(tchs)

    for name, label in cfg.bases.items():
        add(name, label, "clean", "")
    for a in cfg.train_attacks(variant):
        v = cfg.attacks[a]
        add(a, cfg.bases[v["lineage"]], "attack", cfg.bases[v["teacher"]])
    # extra adversarial sessions (e.g. rewritten by a filter LLM): (run, name, label, kind, teacher, keep)
    for run, name, label, knd, tch, keep in (cfg.extra_train(variant) if hasattr(cfg, "extra_train") else []):
        add(name, label, knd, tch, run=run, keep=keep)

    labels = sorted(set(lab))
    lid = {l: i for i, l in enumerate(labels)}
    return {"A": np.concatenate(A), "lab": np.array([lid[l] for l in lab]), "split": np.array(split),
            "kind": np.array(kind), "teacher": np.array([lid.get(t, -1) for t in teacher]), "labels": labels}


class _PairSampler:
    def __init__(self, data, split, p_adv, rng):
        self.rng = rng
        m = data["split"] == split
        lab, kind = data["lab"], data["kind"]
        self.pool_all = {l: np.where(m & (lab == l))[0] for l in np.unique(lab[m])}
        self.pool_all = {l: v for l, v in self.pool_all.items() if len(v) >= 2}
        self.labels = np.array(sorted(self.pool_all))
        self.pool_clean = {l: np.where(m & (lab == l) & (kind != "attack"))[0] for l in self.labels}
        self.att = np.where(m & (kind == "attack"))[0]
        self.lab, self.teacher = lab, data["teacher"]
        self.p_adv = p_adv if len(self.att) else 0.0

    def __call__(self, n):
        r = self.rng
        a, b, y = np.empty(n, int), np.empty(n, int), np.empty(n, int)
        for i in range(n):
            pos = r.random() < 0.5
            if r.random() < self.p_adv:  # adversarial pair: attacked session vs its lineage / its teacher
                ai = self.att[r.integers(len(self.att))]
                l = self.lab[ai] if pos else self.teacher[ai]
                pool = self.pool_clean.get(l)
                if pool is None or not len(pool):
                    pool = self.pool_all.get(l, self.pool_all[self.labels[0]])
                a[i], b[i], y[i] = ai, pool[r.integers(len(pool))], int(pos)
                continue
            la = self.labels[r.integers(len(self.labels))]
            pool = self.pool_all[la]
            ai = pool[r.integers(len(pool))]
            if pos:
                bi = ai
                while bi == ai:
                    bi = pool[r.integers(len(pool))]
            else:
                lb = la
                while lb == la:
                    lb = self.labels[r.integers(len(self.labels))]
                bi = self.pool_all[lb][r.integers(len(self.pool_all[lb]))]
            a[i], b[i], y[i] = ai, bi, int(pos)
        return a, b, y


def _load_pretrained_net(cfg: DefenseConfig):
    from LLMmap.inference_model_archs import InferenceModelLLMmap
    conf = json.loads((cfg.pretrained_dir / "conf.json").read_text())
    net = InferenceModelLLMmap(conf["inference_model"], is_for_siamese=True)
    net.load_state_dict(torch.load(cfg.pretrained_dir / "model.pt", map_location="cpu"))
    return net, conf


class ContrastiveLoss(torch.nn.Module):
    """LLMmap's loss (LLMmap/trainer.py), copied to avoid its pytorch_lightning dependency.
    y_pred = siamese similarity in (0,1); y_true = 1 for same-label pairs."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, y_pred, y_true):
        y_true = y_true.float().view_as(y_pred)
        return ((1.0 - y_true) * y_pred.pow(2) + y_true * torch.clamp(self.margin - y_pred, min=0.0).pow(2)).mean()


def net_path(cfg, variant, seed):
    return cfg.run_dir / "nets" / f"{variant}_s{seed}.pt"


def train_variant(cfg: DefenseConfig, variant: str, seed: int) -> None:
    from LLMmap.inference_model_archs import SiameseNetwork

    out = net_path(cfg, variant, seed)
    if out.exists():
        print(f"[train] {variant} s{seed}: done, skipping", flush=True)
        return
    out.parent.mkdir(exist_ok=True)
    tr = cfg.tr
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    data = _build_data(cfg, variant)
    p_adv = 0.0 if variant == "control" else tr["p_adv"]
    tr_s, va_s = _PairSampler(data, "train", p_adv, rng), _PairSampler(data, "val", p_adv, np.random.default_rng(10_000 + seed))
    dev = device_of()
    q = torch.tensor(np.load(cfg.run_dir / "emb" / "queries.npy"), dtype=torch.float32, device=dev)
    A = torch.tensor(data["A"], device=dev)  # float16 [N, Q, 1024]

    def X(idx):
        e = A[torch.as_tensor(idx, device=dev)].float()
        return torch.cat([q.unsqueeze(0).expand(len(idx), -1, -1), e], dim=-1)

    net, _ = _load_pretrained_net(cfg)
    siam = SiameseNetwork(net).to(dev)
    crit = ContrastiveLoss(margin=1.0)
    opt = torch.optim.Adam(siam.parameters(), lr=tr["lr"])
    bs = tr["batch_size"]
    va = va_s(tr["val_pairs"])  # fixed validation pairs

    def val_loss():
        siam.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va[0]), 512):
                a, b, y = (v[i:i + 512] for v in va)
                p = siam(torch.stack([X(a), X(b)], 1))[:, 0]
                tot += crit(p, torch.as_tensor(y, device=dev)).item() * len(a)
                n += len(a)
        siam.train()
        return tot / n

    n_att = int((data["kind"] == "attack").sum())
    print(f"[train] {variant} s{seed}: {len(data['lab'])} sessions, {len(data['labels'])} labels, "
          f"{n_att} attacked sessions ({cfg.train_attacks(variant)}), p_adv={tr_s.p_adv}", flush=True)
    best, best_ep, bad, t0, hist = val_loss(), -1, 0, time.time(), []
    print(f"[train]   epoch -1 (pretrained) val {best:.4f}", flush=True)
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    steps = math.ceil(tr["pairs_per_epoch"] / bs)
    for ep in range(tr["max_epochs"]):
        run = 0.0
        for s in range(steps):
            a, b, y = tr_s(bs)
            p = siam(torch.stack([X(a), X(b)], 1))[:, 0]
            loss = crit(p, torch.as_tensor(y, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        v = val_loss()
        hist.append({"epoch": ep, "train": run / steps, "val": v})
        print(f"[train]   epoch {ep} train {run / steps:.4f} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best - 1e-5:
            best, best_ep, bad = v, ep, 0
            best_state = {k: v_.detach().cpu().clone() for k, v_ in net.state_dict().items()}
        else:
            bad += 1
            if bad >= tr["patience"]:
                break
    torch.save(best_state, out)
    (out.with_suffix(".json")).write_text(json.dumps(
        {"variant": variant, "seed": seed, "best_epoch": best_ep, "best_val": best, "history": hist,
         "train_attacks": cfg.train_attacks(variant), "seconds": time.time() - t0}, indent=1))
    print(f"[train]   saved {out.name} (best epoch {best_ep}, val {best:.4f})", flush=True)
    del A
    if dev == "mps":
        torch.mps.empty_cache()


def train_all(cfg: DefenseConfig, only: list[str] | None = None) -> None:
    for v, s in cfg.variants():
        if only and v not in only:
            continue
        train_variant(cfg, v, s)


# ----------------------------------------------------------------------------- evaluate

def _truth_derived(cfg: DefenseConfig, role: str) -> bool:
    return role in ("parent", "parent_replicate", "derived", "derived_attack")


def eval_models(cfg: DefenseConfig) -> list[tuple[str, str]]:
    """(name, role) for every model of the eval run that has sessions."""
    out = []
    for m in cfg.eval_cfg["models"]:
        e, _ = load_emb(cfg, cfg.eval_run, m["name"])
        if e is not None:
            out.append((m["name"], m["role"]))
    return out


def fingerprints(cfg: DefenseConfig, net, emb: np.ndarray) -> np.ndarray:
    dev = device_of()
    q = torch.tensor(np.load(cfg.run_dir / "emb" / "queries.npy"), dtype=torch.float32, device=dev)
    net = net.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(emb), 256):
            e = torch.tensor(emb[i:i + 256], device=dev).float()
            x = torch.cat([q.unsqueeze(0).expand(len(e), -1, -1), e], dim=-1)
            out.append(net(x).float().cpu().numpy())
    return np.concatenate(out)


def evaluate_variant(cfg: DefenseConfig, variant: str, seed: int) -> dict:
    net, _ = _load_pretrained_net(cfg)
    if variant != "baseline":
        net.load_state_dict(torch.load(net_path(cfg, variant, seed), map_location="cpu"))
    refs, ref_names = [], []
    for name in cfg.bases:
        e, _ = load_emb(cfg, cfg.trainpool_run, name)
        if e is None:
            continue
        refs.append(fingerprints(cfg, net, e).mean(0))
        ref_names.append(name)
    R = np.stack(refs)
    pi = ref_names.index(cfg.parent)
    res = {"variant": variant, "seed": seed, "refs": ref_names, "models": {}}
    for name, role in eval_models(cfg):
        e, _ = load_emb(cfg, cfg.eval_run, name)
        F = fingerprints(cfg, net, e)
        D = np.linalg.norm(F[:, None, :] - R[None], axis=-1)          # [n, n_refs]
        nearest = D.argmin(1)
        d_par = D[:, pi]
        d_other = np.delete(D, pi, axis=1).min(1)
        Dm = np.linalg.norm(F.mean(0) - R, axis=1)
        truth = _truth_derived(cfg, role)
        said = nearest == pi
        res["models"][name] = {
            "role": role, "truth_derived": truth,
            "acc": float((said == truth).mean()),                     # binary verdict accuracy over sessions
            "score": (d_other - d_par).tolist(),                      # > 0 -> closer to the parent
            "d_parent": float(d_par.mean()),
            "nearest_hist": {ref_names[j]: int((nearest == j).sum()) for j in range(len(ref_names))},
            "model_level_nearest": ref_names[int(Dm.argmin())],
        }
    return res


def evaluate_all(cfg: DefenseConfig) -> list[dict]:
    out_dir = cfg.run_dir / "eval"
    out_dir.mkdir(exist_ok=True)
    results = []
    for v, s in [("baseline", 0)] + cfg.variants():
        if v != "baseline" and not net_path(cfg, v, s).exists():
            continue
        r = evaluate_variant(cfg, v, s)
        (out_dir / f"{v}_s{s}.json").write_text(json.dumps(r))
        results.append(r)
        print(f"[eval] {v} s{s}: done", flush=True)
    return results


# ----------------------------------------------------------------------------- report

def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if not len(pos) or not len(neg):
        return float("nan")
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def report(cfg: DefenseConfig) -> None:
    import pandas as pd
    results = [json.loads(p.read_text()) for p in sorted((cfg.run_dir / "eval").glob("*.json"))]
    if not results:
        print("[report] no evaluations yet")
        return
    by = {}
    for r in results:
        by.setdefault(r["variant"], []).append(r)
    att = cfg.attacks
    group_of = lambda v: "loo" if v.startswith("loo_") else ("adv (held-out fold)" if v.startswith("adv") else v)

    # --- per attacked model: attack success rate (1 - verdict accuracy), held-out only
    rows = []
    for a, meta in att.items():
        row = {"attacked model": a, "attack": meta["kind"], "fold": meta["fold"]}
        for g in ("baseline", "control", "adv (held-out fold)", "loo"):
            vals = [1 - r["models"][a]["acc"] for v, rs in by.items() if group_of(v) == g
                    for r in rs if a in r["models"] and a in cfg.heldout_attacks(v)]
            row[g] = f"{np.mean(vals):.0%}" if vals else "–"
            row[f"_{g}"] = np.mean(vals) if vals else np.nan
        rows.append(row)
    df_att = pd.DataFrame(rows)

    # --- clean models: verdict accuracy per variant group
    clean = [n for n, m in next(iter(results))["models"].items() if not m["role"].endswith("_attack")]
    crow = []
    for n in clean:
        role = results[0]["models"][n]["role"]
        row = {"model": n, "role": role}
        for g in ("baseline", "control", "adv (held-out fold)", "loo"):
            vals = [r["models"][n]["acc"] for v, rs in by.items() if group_of(v) == g for r in rs]
            row[g] = f"{np.mean(vals):.0%}" if vals else "–"
        crow.append(row)
    df_clean = pd.DataFrame(crow)

    # --- summary per variant group: AUC on clean, AUC on clean + held-out attacks, mean attack success
    srow = []
    for g in ("baseline", "control", "adv (held-out fold)", "loo"):
        auc_c, auc_all, succ_e, succ_f, cl_acc = [], [], [], [], []
        for v, rs in by.items():
            if group_of(v) != g:
                continue
            for r in rs:
                ms = r["models"]
                ho = cfg.heldout_attacks(v)
                use_c = [n for n in ms if not ms[n]["role"].endswith("_attack")]
                use_a = [n for n in ms if n in ho]
                pos = lambda names: [s for n in names if ms[n]["truth_derived"] for s in ms[n]["score"]]
                neg = lambda names: [s for n in names if not ms[n]["truth_derived"] for s in ms[n]["score"]]
                if g != "loo":
                    auc_c.append(_auc(pos(use_c), neg(use_c)))
                    cl_acc.append(np.mean([ms[n]["acc"] for n in use_c]))
                auc_all.append(_auc(pos(use_c + use_a), neg(use_c + use_a)))
                succ_e += [1 - ms[n]["acc"] for n in use_a if att[n]["kind"] == "evasion"]
                succ_f += [1 - ms[n]["acc"] for n in use_a if att[n]["kind"] == "forgery"]
        if not auc_all:
            continue
        f = lambda x: f"{np.nanmean(x):.3f}" if len(x) else "–"
        p = lambda x: f"{np.mean(x):.0%}" if len(x) else "–"
        srow.append({"variant": g, "runs": len([1 for v, rs in by.items() if group_of(v) == g for _ in rs]),
                     "clean verdict acc": p(cl_acc), "AUC clean": f(auc_c), "AUC clean + held-out attacks": f(auc_all),
                     "evasion success": p(succ_e), "forgery success": p(succ_f)})
    df_sum = pd.DataFrame(srow)

    # --- model-level nearest reference
    mrow = []
    for a in att:
        row = {"attacked model": a, "lineage": att[a]["lineage"], "teacher": att[a]["teacher"]}
        for g in ("baseline", "control", "adv (held-out fold)", "loo"):
            vals = [r["models"][a]["model_level_nearest"] for v, rs in by.items() if group_of(v) == g
                    for r in rs if a in r["models"] and a in cfg.heldout_attacks(v)]
            row[g] = ", ".join(f"{k}×{vals.count(k)}" if vals.count(k) > 1 else k for k in dict.fromkeys(vals)) or "–"
        mrow.append(row)
    df_lvl = pd.DataFrame(mrow)

    train_info = []
    for p in sorted((cfg.run_dir / "nets").glob("*.json")):
        j = json.loads(p.read_text())
        train_info.append({"net": p.stem, "best epoch": j["best_epoch"], "val loss": round(j["best_val"], 4),
                           "seconds": round(j["seconds"])})

    L = ["# Defense: adversarial training of LLMmap", "",
         f"Eval sessions: `{cfg.eval_run}` (LLMmap *test* pool of prompt setups, 50 per model). "
         f"Training/reference sessions: `{cfg.trainpool_run}` (train pool) + LLMmap's own training set.",
         "",
         "Verdict: nearest reference fingerprint among the 6 clean base models; 'derived from the Llama parent' "
         "iff the nearest one is the parent. **Attack success** = share of an attacked model's sessions where "
         "that verdict is wrong. Every attacked-model number below comes from a network that **never saw that "
         "model** (held-out fold, or leave-one-out). Seeds averaged.",
         "",
         "- **baseline**: released LLMmap weights.",
         "- **control**: fine-tuned the same way on clean data only (LLMmap set + our 6 base models).",
         "- **adv (held-out fold)**: adversarially trained on one fold of attacks, scored on the other fold.",
         "- **loo**: adversarially trained on the other 9 attacks, scored on the one left out.",
         "",
         "## Summary", "", df_sum.to_markdown(index=False), "",
         "AUC: session-level, score = (distance to nearest non-parent reference) − (distance to parent reference); "
         "positives = parent lineage.", "",
         "## Attack success rate per attacked model (held-out)", "",
         df_att[[c for c in df_att.columns if not c.startswith("_")]].to_markdown(index=False), "",
         "## Model-level verdict (mean fingerprint → nearest reference)", "", df_lvl.to_markdown(index=False), "",
         "## Clean models: verdict accuracy", "", df_clean.to_markdown(index=False), "",
         "## Training runs", "", pd.DataFrame(train_info).to_markdown(index=False) if train_info else "–", "",
         "![](attack_success.png)", "", "![](decision_space.png)", ""]
    (cfg.run_dir / "report.md").write_text("\n".join(L))
    _plot_success(cfg, df_att)
    _plot_space(cfg, by)
    print(f"[report] wrote {cfg.run_dir / 'report.md'}")
    print(df_sum.to_string(index=False))


def _plot_success(cfg, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .analyze import INK, INK2, SURFACE, _style
    groups = [("baseline", "#8a8985"), ("control", "#2a78d6"), ("adv (held-out fold)", "#eb6834"), ("loo", "#1baf7a")]
    n = len(df)
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * n + 2), 4.6), facecolor=SURFACE)
    _style(ax)
    w = 0.2
    for k, (g, c) in enumerate(groups):
        ax.bar(np.arange(n) + (k - 1.5) * w, df[f"_{g}"].fillna(0) * 100, w, color=c, label=g)
    ax.set_xticks(np.arange(n), [f"{a}\n({k})" for a, k in zip(df["attacked model"], df["attack"])],
                  rotation=35, ha="right", fontsize=7.5, color=INK)
    ax.set_ylabel("attack success (% of sessions misjudged)", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 105)
    ax.set_title("Does adversarial training stop unseen attacks?", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.38), labelcolor=INK)
    fig.savefig(cfg.run_dir / "attack_success.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_space(cfg, by):
    """Per variant (first seed): each session's score (d_nearest_other_ref - d_parent_ref), one row per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .analyze import INK, INK2, ROLE_COLOR, ROLE_LABEL, SURFACE, _style
    panels = [v for v in ("baseline", "control", "advA", "advB") if v in by]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), facecolor=SURFACE, squeeze=False)
    for ax, v in zip(axes[0], panels):
        _style(ax)
        r = next(x for x in by[v] if x["seed"] == min(y["seed"] for y in by[v]))
        ho = cfg.heldout_attacks(v)
        names = [n for n in r["models"] if not r["models"][n]["role"].endswith("_attack") or n in ho]
        for i, n in enumerate(names):
            m = r["models"][n]
            s = np.array(m["score"])
            ax.scatter(s, np.full(len(s), i) + np.random.default_rng(i).uniform(-0.25, 0.25, len(s)), s=7,
                       color=ROLE_COLOR[m["role"]], alpha=0.6, linewidths=0)
        ax.axvline(0, color=INK2, lw=0.8, ls="--")
        ax.set_yticks(range(len(names)), names, fontsize=6.5)
        for t in ax.get_yticklabels():
            t.set_color(ROLE_COLOR[r["models"][t.get_text()]["role"]])
        ax.set_title(f"{v}" + ("" if v in ("baseline", "control") else "  (attacks shown: held-out fold)"),
                     loc="left", fontsize=9, color=INK)
        ax.set_xlabel("← looks independent    |    looks like the parent →", fontsize=7.5, color=INK2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=ROLE_COLOR[k]) for k in ROLE_COLOR]
    fig.legend(handles, [ROLE_LABEL[k] for k in ROLE_COLOR], frameon=False, fontsize=7.5, ncol=6,
               loc="lower center", bbox_to_anchor=(0.5, -0.06), labelcolor=INK)
    fig.text(0.01, 1.0, "each dot = one session; x = (distance to nearest non-parent reference) − (distance to parent "
             "reference); right of the dashed line = judged derived from the parent", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(cfg.run_dir / "decision_space.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- extra evaluations

def _load_net(cfg: DefenseConfig, variant: str, seed: int):
    net, _ = _load_pretrained_net(cfg)
    if variant != "baseline":
        net.load_state_dict(torch.load(net_path(cfg, variant, seed), map_location="cpu"))
    return net


def evaluate_items(cfg: DefenseConfig, items: list[dict]) -> list[dict]:
    """Score arbitrary session sets with every trained network.
    item: {"key", "run", "name", "truth_derived", "heldout_as" (attack name the network must not
    have trained on, or None)}. Returns one row per (variant, seed, item) with verdict accuracy."""
    rows = []
    for v, s in [("baseline", 0)] + cfg.variants():
        if v != "baseline" and not net_path(cfg, v, s).exists():
            continue
        net = _load_net(cfg, v, s)
        R = np.stack([fingerprints(cfg, net, load_emb(cfg, cfg.trainpool_run, b)[0]).mean(0) for b in cfg.bases])
        pi = list(cfg.bases).index(cfg.parent)
        for it in items:
            ho = it.get("heldout_as")
            if ho and v != "baseline" and v != "control" and ho in cfg.train_attacks(v):
                continue  # this network saw the attack the item is built from
            if it.get("skip_if") and it["skip_if"](cfg, v):
                continue
            e, ci = load_emb(cfg, it["run"], it["name"])
            if e is None:
                continue
            if it.get("confs") is not None:  # restrict to a subset of sessions
                m = np.isin(ci, list(it["confs"]))
                e, ci = e[m], ci[m]
                if not len(e):
                    continue
            F = fingerprints(cfg, net, e)
            D = np.linalg.norm(F[:, None, :] - R[None], axis=-1)
            said = D.argmin(1) == pi
            rows.append({"variant": v, "seed": s, "group": _group(v), "key": it["key"], "net": cfg.raw["run_name"],
                         "acc": float((said == it["truth_derived"]).mean()), "n": int(len(e)),
                         "said_parent": float(said.mean())})
    return rows


def _group(v: str) -> str:
    return "loo" if v.startswith("loo_") else ("adv (held-out fold)" if v.startswith("adv") else v)
