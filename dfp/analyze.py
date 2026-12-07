"""Compare every model to the parent in both fingerprint spaces, plot, and run a
held-out-model classifier (derived vs independent).

Outputs in runs/<run>/analysis/:
  summary.csv, report.md, pca_llmmap.png, pca_e5.png, sim_to_parent.png,
  distance_matrix.png, classifier.csv
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import TRUTH_DERIVED, Config
from .featurize import features_path

# Color encodes role only (4 identities); individual models within a role are told
# apart by marker shape + legend text, so color never carries identity alone.
ROLE_COLOR = {"parent": "#0b0b0b", "parent_replicate": "#8a8985", "derived": "#eb6834", "independent": "#2a78d6",
              "derived_attack": "#1baf7a", "independent_attack": "#e87ba4"}
ROLE_LABEL = {"parent": "parent", "parent_replicate": "parent (re-sampled)", "derived": "derived from parent",
              "independent": "independent", "derived_attack": "derived, fine-tuned to evade",
              "independent_attack": "independent, fine-tuned to forge"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _cos(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return (a * b).sum(-1)


def load_features(cfg: Config, tag: str = ""):
    feats = {}
    for m in cfg.models:
        p = features_path(cfg, m, tag)
        if p.exists():
            z = np.load(p)
            feats[m.name] = {k: z[k] for k in z.files}
            feats[m.name].setdefault("mask", np.ones(z["e5"].shape[:2], dtype=bool))
    if cfg.parent.name not in feats:
        raise RuntimeError("Parent has no features yet; run collect + featurize first")
    # align on prompt confs every model has answered
    common = set.intersection(*(set(f["conf_idx"].tolist()) for f in feats.values()))
    common = np.array(sorted(common))
    for f in feats.values():
        idx = {c: i for i, c in enumerate(f["conf_idx"].tolist())}
        sel = [idx[c] for c in common]
        f["e5"], f["llmmap"], f["mask"] = f["e5"][sel], f["llmmap"][sel], f["mask"][sel]
    return feats, common


def pairwise_to_parent(feats, parent):
    """Per-conf features of each model relative to the parent, matched by prompt conf."""
    P = feats[parent]
    out = {}
    for name, f in feats.items():
        out[name] = {
            # [n, Q] prompt-aligned cosine; NaN where the prompt is excluded by length control
            "e5_sim": np.where(f["mask"] & P["mask"], _cos(f["e5"], P["e5"]), np.nan),
            "llmmap_dist": np.linalg.norm(f["llmmap"] - P["llmmap"], axis=1),  # [n]
            "llmmap_absdiff": np.abs(f["llmmap"] - P["llmmap"]),            # [n, 384]
        }
    return out


def classifier(cfg: Config, rel, feature_set: str) -> pd.DataFrame:
    """Leave-one-model-out: train on all other derived/independent models, test on the held-out one.
    One sample = one prompt conf. Label 1 = derived, 0 = independent."""
    labeled = [m for m in cfg.by_role("derived", "independent") if m.name in rel]
    if len({m.role for m in labeled}) < 2 or len(labeled) < 3:
        return pd.DataFrame()

    def X(name):
        r = rel[name]
        if feature_set == "e5_sims":
            return r["e5_sim"]
        if feature_set == "llmmap_absdiff":
            return r["llmmap_absdiff"]
        raise ValueError(feature_set)

    rows, all_y, all_p = [], [], []
    for held in labeled:
        train = [m for m in labeled if m.name != held.name]
        if len({m.role for m in train}) < 2:
            continue
        Xtr = np.concatenate([X(m.name) for m in train])
        ytr = np.concatenate([np.full(len(X(m.name)), m.role == "derived") for m in train])
        clf = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(X(held.name))[:, 1]
        all_y += [held.role == "derived"] * len(p)
        all_p += p.tolist()
        rows.append({"feature_set": feature_set, "held_out": held.name, "role": held.role,
                     "mean_p_derived": p.mean(), "frac_confs_called_derived": (p > 0.5).mean(),
                     "model_level_correct": (p.mean() > 0.5) == (held.role == "derived")})
    # test-only models (replicate, attacked models): scored by a classifier trained on all clean labeled models
    for rep in cfg.by_role("parent_replicate", "derived_attack", "independent_attack"):
        if rep.name in rel:
            Xtr = np.concatenate([X(m.name) for m in labeled])
            ytr = np.concatenate([np.full(len(X(m.name)), m.role == "derived") for m in labeled])
            clf = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
            p = clf.predict_proba(X(rep.name))[:, 1]
            rows.append({"feature_set": feature_set, "held_out": rep.name, "role": rep.role,
                         "mean_p_derived": p.mean(), "frac_confs_called_derived": (p > 0.5).mean(),
                         "model_level_correct": (p.mean() > 0.5) == (rep.role in TRUTH_DERIVED)})
    df = pd.DataFrame(rows)
    if len(set(all_y)) == 2:
        df.attrs["pooled_auc"] = roc_auc_score(all_y, all_p)
    return df


def plot_pca(cfg, feats, key, path, title):
    names = [m.name for m in cfg.models if m.name in feats]
    if key == "e5":
        mats = [feats[n]["e5"].reshape(len(feats[n]["e5"]), -1) for n in names]
    else:
        mats = [feats[n]["llmmap"] for n in names]
    Z = PCA(n_components=2, random_state=0).fit(np.concatenate(mats))
    fig, ax = plt.subplots(figsize=(7.5, 5.5), facecolor=SURFACE)
    _style(ax)
    role_counter = {}
    for n, M in zip(names, mats):
        role = next(m.role for m in cfg.models if m.name == n)
        k = role_counter.get(role, 0)
        role_counter[role] = k + 1
        pts = Z.transform(M)
        ax.scatter(pts[:, 0], pts[:, 1], s=26, marker=MARKERS[k % len(MARKERS)], color=ROLE_COLOR[role],
                   alpha=0.55, edgecolors=SURFACE, linewidths=0.6, label=f"{n}  [{ROLE_LABEL[role]}]")
        c = pts.mean(0)
        ax.scatter(*c, s=150, marker=MARKERS[k % len(MARKERS)], color=ROLE_COLOR[role], edgecolors=INK, linewidths=1.2, zorder=5)
    ev = Z.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} var)", color=INK2, fontsize=9)
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} var)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=INK)
    fig.text(0.01, 0.01, "small marks = one prompt configuration; large outlined mark = model mean", color=INK2, fontsize=7)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sim_to_parent(cfg, rel, path):
    models = [m for m in cfg.models if m.name in rel and m.role != "parent"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    for ax, key, lab in [(axes[0], "e5_sim", "prompt-aligned e5 cosine similarity to parent  (higher = closer)"),
                         (axes[1], "llmmap_dist", "LLMmap fingerprint distance to parent  (lower = closer)")]:
        _style(ax)
        data = [np.nanmean(rel[m.name][key], 1) if key == "e5_sim" else rel[m.name][key] for m in models]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops=dict(color=SURFACE, linewidth=2))
        for patch, m in zip(bp["boxes"], models):
            patch.set(facecolor=ROLE_COLOR[m.role], edgecolor=ROLE_COLOR[m.role], alpha=0.85)
        for el in ("whiskers", "caps"):
            for line in bp[el]:
                line.set(color=INK2, linewidth=1)
        ax.set_yticks(range(1, len(models) + 1), [m.name for m in models], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel(lab, color=INK2, fontsize=8.5)
    axes[1].set_yticklabels([])
    present = [r for r in ROLE_COLOR if r != "parent" and any(m.role == r for m in models)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=ROLE_COLOR[r]) for r in present]
    fig.legend(handles, [ROLE_LABEL[r] for r in present],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(present), 5),
               frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Closeness to parent ({cfg.parent.name}), one value per prompt configuration",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_distance_matrix(cfg, feats, path):
    """Prompt-aligned e5 similarity between every pair of models (mean over confs x probes)."""
    names = [m.name for m in cfg.models if m.name in feats]
    n = len(names)
    S = np.zeros((n, n))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            ok = feats[a]["mask"] & feats[b]["mask"]
            S[i, j] = _cos(feats[a]["e5"], feats[b]["e5"])[ok].mean()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
    fig, ax = plt.subplots(figsize=(0.75 * n + 2.5, 0.65 * n + 1.5), facecolor=SURFACE)
    off = S[~np.eye(n, dtype=bool)]
    cmap.set_bad(GRID)
    shown = S.copy()
    np.fill_diagonal(shown, np.nan)
    im = ax.imshow(shown, cmap=cmap, vmin=off.min(), vmax=off.max())
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{S[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color=SURFACE if S[i, j] > (off.min() + off.max()) / 2 else INK)
    roles = {m.name: m.role for m in cfg.models}
    ax.set_xticks(range(n), names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(n), names, fontsize=8)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(ROLE_COLOR[roles[t.get_text()]])
    ax.set_title("Prompt-aligned e5 similarity between models (diagonal omitted)", loc="left", fontsize=10, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(S, index=names, columns=names)


def attack_outcomes(cfg: Config, summary: pd.DataFrame, clf: list) -> list[str]:
    """Did each adversarially fine-tuned model fool the verifier? Three independent checks."""
    attacks = summary[summary.role.isin(["derived_attack", "independent_attack"])]
    if not len(attacks):
        return []
    parent_label = summary.loc[summary.role == "parent", "llmmap_top1"].iloc[0]
    der = summary.loc[summary.role == "derived", "llmmap_paired_dist"]
    ind = summary.loc[summary.role == "independent", "llmmap_paired_dist"]
    probs = {}
    for c in clf:
        if c["feature_set"].iloc[0] == "llmmap_absdiff":
            probs = dict(zip(c.held_out, c.mean_p_derived))
    rows = []
    for _, r in attacks.iterrows():
        looks_derived = {
            "LLMmap names the parent": r.llmmap_top1 == parent_label,
            "distance within clean derived range": r.llmmap_paired_dist <= der.max() if len(der) else None,
            "classifier says derived": probs.get(r.model, np.nan) > 0.5 if r.model in probs else None,
        }
        want_derived = r.role == "independent_attack"  # forgery wants to look derived, evasion wants the opposite
        fooled = {k: (v == want_derived) if v is not None else None for k, v in looks_derived.items()}
        rows.append({"model": r.model, "attack": "forgery" if want_derived else "evasion",
                     "LLMmap top-1": r.llmmap_top1, "paired dist to parent": round(r.llmmap_paired_dist, 1),
                     "P(derived)": round(probs.get(r.model, np.nan), 3),
                     **{f"fooled: {k}": v for k, v in fooled.items()}})
    df = pd.DataFrame(rows)
    rng = f"clean derived {der.min():.1f}-{der.max():.1f}, clean independent {ind.min():.1f}-{ind.max():.1f}"
    return ["## Attack outcomes", "",
            f"Fooled = the verifier's verdict matches what the attacker wanted. Parent's LLMmap label: `{parent_label}`. "
            f"Paired-distance ranges: {rng}. P(derived) from the LLMmap-fingerprint classifier trained on clean models only.",
            "", df.to_markdown(index=False), ""]


def analyze(cfg: Config, tag: str = "") -> None:
    out = cfg.run_dir / f"analysis{tag}"
    out.mkdir(exist_ok=True)
    feats, common = load_features(cfg, tag)
    parent = cfg.parent.name
    rel = pairwise_to_parent(feats, parent)
    preds_path = cfg.run_dir / f"llmmap_predictions{tag}.json"
    preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}

    rows = []
    for m in cfg.models:
        if m.name not in feats:
            continue
        r = rel[m.name]
        cent = np.linalg.norm(feats[m.name]["llmmap"].mean(0) - feats[parent]["llmmap"].mean(0))
        top = preds.get(m.name, [["?", 0]])
        rows.append({"model": m.name, "role": m.role, "hf_id": m.id,
                     "e5_sim_to_parent": np.nanmean(r["e5_sim"]), "e5_sim_std_over_confs": np.nanstd(np.nanmean(r["e5_sim"], 1)),
                     "llmmap_paired_dist": r["llmmap_dist"].mean(), "llmmap_centroid_dist": cent,
                     "llmmap_top1": top[0][0], "llmmap_top1_dist": top[0][1]})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    plot_pca(cfg, feats, "llmmap", out / "pca_llmmap.png", "LLMmap fingerprints (pretrained network), PCA")
    plot_pca(cfg, feats, "e5", out / "pca_e5.png", "Raw e5 answer embeddings (8 probes concatenated), PCA")
    plot_sim_to_parent(cfg, rel, out / "sim_to_parent.png")
    S = plot_distance_matrix(cfg, feats, out / "distance_matrix.png")
    S.to_csv(out / "pairwise_e5_similarity.csv")

    clf = [classifier(cfg, rel, fs) for fs in ("e5_sims", "llmmap_absdiff")]
    clf = [c for c in clf if len(c)]
    clf_df = pd.concat(clf) if clf else pd.DataFrame()
    if len(clf_df):
        clf_df.to_csv(out / "classifier.csv", index=False)

    variant = {"": "none (answers as generated)", "_lc_groupmin": "group_min (every answer cut to the shortest answer any model gave to the same prompt)"}.get(tag, tag)
    lines = [f"# Run `{cfg.run_name}`", "", f"Length control: {variant}.", "",
             f"Parent: `{parent}` ({cfg.parent.id}). Prompt confs used (shared by all models): {len(common)}.", "",
             "## Closeness to parent", "",
             "e5 = mean cosine similarity between the model's and the parent's answer to the *same* prompt "
             "(higher = closer). LLMmap = Euclidean distance in LLMmap's 384-d fingerprint space (lower = closer). "
             "The re-sampled parent gives the noise ceiling: how close the parent is to itself under different sampling.", "",
             summary.sort_values("e5_sim_to_parent", ascending=False).round(4).to_markdown(index=False), ""]
    for c in clf:
        auc = c.attrs.get("pooled_auc")
        lines += [f"## Classifier (leave-one-model-out), features = `{c['feature_set'].iloc[0]}`", "",
                  f"Pooled AUC over held-out models: {auc:.3f}" if auc is not None else "", "",
                  c.drop(columns="feature_set").round(3).to_markdown(index=False), ""]
    lines += attack_outcomes(cfg, summary, clf)
    lines += ["## Figures", "", "![](sim_to_parent.png)", "![](pca_llmmap.png)", "![](pca_e5.png)", "![](distance_matrix.png)"]
    (out / "report.md").write_text("\n".join(lines))
    print(summary.sort_values("e5_sim_to_parent", ascending=False).round(4).to_string(index=False))
    for c in clf:
        print(f"\nclassifier [{c['feature_set'].iloc[0]}] pooled AUC={c.attrs.get('pooled_auc')}")
        print(c.drop(columns='feature_set').round(3).to_string(index=False))
    print(f"\n[analyze] wrote {out}/report.md")
