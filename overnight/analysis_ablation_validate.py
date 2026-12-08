"""Overnight Task 3 validation (before training): data identity, holdout rules and sampled pair composition
for the ordinary-pair ablation (p_adv = 0) vs the held-out-fold hardened verifier (p_adv = 0.3).
-> runs/hardening_ablation_v1/validation.json
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
from pathlib import Path

import numpy as np

from dfp.defense import DefenseConfig, _build_data, _PairSampler

A = DefenseConfig("configs/hardening_ablation_v1.yaml")
H = DefenseConfig("configs/defense_v1.yaml")
assert A.tr["p_adv"] == 0.0 and H.tr["p_adv"] == 0.3
for k in set(A.tr) | set(H.tr):
    if k != "p_adv":
        assert A.tr.get(k) == H.tr.get(k), k
assert A.bases == H.bases and A.attacks == H.attacks and A.trainpool_run == H.trainpool_run and A.eval_run == H.eval_run
out = {"training_params_identical_except_p_adv": True, "variants": {}}
N = 200_000
for v in ("advA", "advB"):
    da, dh = _build_data(A, v), _build_data(H, v)
    same = all(np.array_equal(da[k], dh[k]) for k in ("lab", "split", "kind", "teacher")) and da["labels"] == dh["labels"] \
        and np.array_equal(da["A"], dh["A"])
    train_att, held = A.train_attacks(v), A.heldout_attacks(v)
    assert not set(train_att) & set(held)
    rec = {"training_data_identical_to_hardened": bool(same), "train_attacks": train_att, "heldout_attacks": held,
           "n_sessions": int(len(da["lab"])), "n_attacked_sessions": int((da["kind"] == "attack").sum()),
           "n_attacked_train": int(((da["kind"] == "attack") & (da["split"] == "train")).sum()),
           "n_attacked_val": int(((da["kind"] == "attack") & (da["split"] == "val")).sum())}
    for name, p in (("ablation_p0.0", 0.0), ("hardened_p0.3", 0.3)):
        s = _PairSampler(da, "train", p, np.random.default_rng(0))
        a, b, y = s(N)
        att = da["kind"] == "attack"
        any_att = att[a] | att[b]
        rec[name] = {"sampler_p_adv": float(s.p_adv), "pairs_sampled": N,
                     "share_pairs_with_attacked_session": float(any_att.mean()),
                     "share_positive_pairs": float(y.mean()),
                     "share_attacked_pos_with_lineage": float((att[a] & (y == 1)).mean()),
                     "share_attacked_neg_with_teacher": float((att[a] & (y == 0) & (da["teacher"][a] == da["lab"][b])).mean())}
    out["variants"][v] = rec
    print(v, json.dumps(rec, indent=1), flush=True)
Path("runs/hardening_ablation_v1/validation.json").write_text(json.dumps(out, indent=1))
