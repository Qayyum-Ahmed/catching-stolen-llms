"""Cluster-oriented views of a run (no labels are used to build any of them;
labels only color the result).

Outputs in runs/<run>/analysis<tag>/clusters/:
  tsne_llmmap.png, tsne_e5.png      every session as a point, t-SNE (non-linear 2D map)
  dendrogram_llmmap.png, _e5.png    hierarchical clustering of model averages
  heatmap_llmmap.png                model-to-model distance, ordered by the dendrogram
  kmeans.md                         does unsupervised k-means (k=2) split parent's lineage from the rest?
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

from .analyze import INK, INK2, MARKERS, ROLE_COLOR, ROLE_LABEL, SURFACE, _cos, _style, load_features
from .config import Config

from .config import TRUTH_DERIVED as LINEAGE


def _session_matrix(feats, names, key):
    if key == "llmmap":
        return [feats[n]["llmmap"] for n in names]
    # e5: concatenate the 8 answer embeddings; L2-normalize each first so length/scale doesn't dominate
    out = []
    for n in names:
        e = feats[n]["e5"]
        e = e / np.linalg.norm(e, axis=-1, keepdims=True)
        out.append(e.reshape(len(e), -1))
    return out


def plot_tsne(cfg, feats, key, path, title):
    names = [m.name for m in cfg.models if m.name in feats]
    roles = {m.name: m.role for m in cfg.models}
    mats = _session_matrix(feats, names, key)
    X = np.concatenate(mats)
    if X.shape[1] > 50:
        X = PCA(n_components=50, random_state=0).fit_transform(X)
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=SURFACE)
    _style(ax)
    ax.set_xticks([]), ax.set_yticks([])
    start, counter = 0, {}
    for n, M in zip(names, mats):
        pts = Z[start:start + len(M)]
        start += len(M)
        r = roles[n]
        k = counter.get(r, 0)
        counter[r] = k + 1
        ax.scatter(pts[:, 0], pts[:, 1], s=28, marker=MARKERS[k % len(MARKERS)], color=ROLE_COLOR[r],
                   alpha=0.7, edgecolors=SURFACE, linewidths=0.6, label=f"{n}  [{ROLE_LABEL[r]}]")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=INK)
    fig.text(0.01, 0.01, "each point = one prompt setup (8 answers); t-SNE axes have no units, only neighborhoods matter",
             color=INK2, fontsize=7)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def centroid_distances(cfg, feats, key):
    names = [m.name for m in cfg.models if m.name in feats]
    n = len(names)
    D = np.zeros((n, n))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if key == "llmmap":
                D[i, j] = np.linalg.norm(feats[a]["llmmap"].mean(0) - feats[b]["llmmap"].mean(0))
            else:  # 1 - prompt-aligned cosine similarity (masked prompts excluded)
                ok = feats[a]["mask"] & feats[b]["mask"]
                D[i, j] = 1 - _cos(feats[a]["e5"], feats[b]["e5"])[ok].mean()
    np.fill_diagonal(D, 0)
    return names, (D + D.T) / 2


def plot_dendrogram(cfg, names, D, path, title, xlabel):
    roles = {m.name: m.role for m in cfg.models}
    L = linkage(squareform(D, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(names) + 1.5), facecolor=SURFACE)
    _style(ax)
    ax.grid(False)
    dn = dendrogram(L, labels=names, orientation="left", ax=ax, color_threshold=0,
                    above_threshold_color=INK2, leaf_font_size=9)
    for t in ax.get_yticklabels():
        t.set_color(ROLE_COLOR[roles[t.get_text()]])
        t.set_fontweight("bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ROLE_COLOR[r]) for r in ROLE_COLOR if r in roles.values()]
    ax.legend(handles, [ROLE_LABEL[r] for r in ROLE_COLOR if r in roles.values()], fontsize=7.5,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, labelcolor=INK)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return dn["ivl"][::-1]  # top-to-bottom order


def plot_heatmap(cfg, names, D, order, path, title):
    from matplotlib.colors import LinearSegmentedColormap
    roles = {m.name: m.role for m in cfg.models}
    idx = [names.index(o) for o in order]
    D = D[np.ix_(idx, idx)]
    n = len(order)
    # sequential blue: darker = closer
    cmap = LinearSegmentedColormap.from_list("blue_r", ["#0d366b", "#104281", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"])
    fig, ax = plt.subplots(figsize=(0.75 * n + 2.5, 0.65 * n + 1.5), facecolor=SURFACE)
    off = D[~np.eye(n, dtype=bool)]
    shown = D.copy()
    np.fill_diagonal(shown, np.nan)
    cmap.set_bad("#e6e5e1")
    im = ax.imshow(shown, cmap=cmap, vmin=off.min(), vmax=off.max())
    mid = (off.min() + off.max()) / 2
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{D[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if D[i, j] < mid else INK)
    ax.set_xticks(range(n), order, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(n), order, fontsize=8)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(ROLE_COLOR[roles[t.get_text()]])
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.set_label("distance (lower = more similar)", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def kmeans_report(cfg, feats, key):
    names = [m.name for m in cfg.models if m.name in feats]
    roles = {m.name: m.role for m in cfg.models}
    mats = _session_matrix(feats, names, key)
    X = np.concatenate(mats)
    truth = np.concatenate([[roles[n] in LINEAGE] * len(M) for n, M in zip(names, mats)])
    model_of = np.concatenate([[n] * len(M) for n, M in zip(names, mats)])
    lab = KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(X)
    # name the cluster that holds most parent sessions "lineage cluster"
    lin = np.bincount(lab[model_of == cfg.parent.name], minlength=2).argmax()
    rows = [{"model": n, "role": roles[n], "sessions_in_parent_cluster": f"{(lab[model_of == n] == lin).mean():.0%}"}
            for n in names]
    ari = adjusted_rand_score(truth, lab)
    return ari, pd.DataFrame(rows)


def visualize(cfg: Config, tag: str = "") -> None:
    out = cfg.run_dir / f"analysis{tag}" / "clusters"
    out.mkdir(parents=True, exist_ok=True)
    feats, _ = load_features(cfg, tag)
    sfx = "" if not tag else "  [answers cut to shortest per prompt]"

    plot_tsne(cfg, feats, "llmmap", out / "tsne_llmmap.png", f"LLMmap fingerprints, t-SNE{sfx}")
    plot_tsne(cfg, feats, "e5", out / "tsne_e5.png", f"Raw e5 answer embeddings, t-SNE{sfx}")

    names, D = centroid_distances(cfg, feats, "llmmap")
    order = plot_dendrogram(cfg, names, D, out / "dendrogram_llmmap.png",
                            f"Which models group together? LLMmap fingerprints{sfx}",
                            "distance between model-average fingerprints (average linkage)")
    plot_heatmap(cfg, names, D, order, out / "heatmap_llmmap.png",
                 f"Model-to-model LLMmap distance, ordered by clustering{sfx}")
    names_e, De = centroid_distances(cfg, feats, "e5")
    plot_dendrogram(cfg, names_e, De, out / "dendrogram_e5.png",
                    f"Which models group together? Raw e5 text similarity{sfx}",
                    "1 - prompt-aligned cosine similarity (average linkage)")

    lines = ["# Unsupervised check: k-means with k=2 on individual sessions", "",
             "No labels used. If the fingerprint carries lineage, one cluster should hold the parent, its re-run "
             "and the derived models, the other the independent models. ARI = agreement with that split "
             "(1 = perfect, 0 = chance).", ""]
    for key in ("llmmap", "e5"):
        ari, df = kmeans_report(cfg, feats, key)
        lines += [f"## {key}  (ARI = {ari:.2f})", "", df.to_markdown(index=False), ""]
        print(f"[visualize{tag}] k-means on {key}: ARI={ari:.2f}")
        print(df.to_string(index=False))
    (out / "kmeans.md").write_text("\n".join(lines))
    print(f"[visualize{tag}] wrote {out}")
