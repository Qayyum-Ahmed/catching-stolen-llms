"""Does LLMmap still do its original job (name which of its 52 LLMs produced a session) after our retraining?
References = mean fingerprint of each LLM's 'train' sessions; test = its 'test' sessions; nearest reference wins."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the repo root: python analysis/<script>.py

import json, numpy as np, pandas as pd
from dfp.defense import DefenseConfig, _load_net, fingerprints, net_path
from dfp.rwdefense import RWConfig
z = np.load("runs/defense_v1/emb/default.npz"); E, L, S = z["emb"], z["llm"], z["split"]
llms = sorted(set(L)); tr, te = S == "train", S == "test"
rows = []
for cfg in (DefenseConfig("configs/defense_v1.yaml"), RWConfig("configs/defense_rw_v1.yaml")):
    for v, s in [("baseline", 0)] + cfg.variants():
        if (v == "baseline" and cfg.raw["run_name"] != "defense_v1") or (v != "baseline" and not net_path(cfg, v, s).exists()):
            continue
        F = fingerprints(cfg, _load_net(cfg, v, s), E)
        R = np.stack([F[tr & (L == l)].mean(0) for l in llms])
        D = np.linalg.norm(F[te][:, None] - R[None], axis=-1)
        pred = np.array(llms)[D.argmin(1)]
        g = "rewrite-aware" if cfg.raw["run_name"] == "defense_rw_v1" else ("loo" if v.startswith("loo") else ("adv (held-out fold)" if v.startswith("adv") else v))
        rows.append({"group": g, "net": f"{v}_s{s}", "acc": float((pred == L[te]).mean()),
                     **{f"acc|{l}": float((pred[L[te] == l] == l).mean()) for l in llms}})
df = pd.DataFrame(rows)
print(df.groupby("group", sort=False)["acc"].agg(["mean", "min", "max", "count"]).round(3).to_string())
per = df.groupby("group", sort=False)[[c for c in df if c.startswith("acc|")]].mean().T
per.index = [i[4:] for i in per.index]
d = (per["adv (held-out fold)"] - per["baseline"]).sort_values()
print("\nbiggest per-model drops (adv vs baseline):"); print(pd.concat([per.loc[d.index[:8], ["baseline", "control", "adv (held-out fold)"]], d[:8].rename("change")], axis=1).round(2).to_string())
print(f"\nmodels with >5 pt drop: {(d < -0.05).sum()} of {len(d)}")
df.to_json("runs/defense_rw_v1/original_task.json")
