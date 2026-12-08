"""Overnight Task 4: embed the unseen non-target models' sessions exactly as dfp.defense.embed does
(same e5 model, 650-character truncation, LLMmap's 8 probes asserted), into an isolated folder.
-> runs/unseen_negatives_v1/emb/<name>.npz  (emb [n, 8, 1024] float16, conf_idx)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # run from the repo root: python overnight/<script>.py

import json
import sys
from pathlib import Path

import numpy as np

from dfp.defense import MAX_CHARS, DefenseConfig, _Embedder, device_of, load_rows, queries

cfg = DefenseConfig("configs/defense_v1.yaml")
Q = queries(cfg)
out_dir = Path("runs/unseen_negatives_v1/emb")
out_dir.mkdir(parents=True, exist_ok=True)
emb = None
report = {}
for name in sys.argv[1:]:
    rows = load_rows(cfg.runs, "unseen_negatives_v1", name)
    report[name] = {"sessions": len(rows), "confs": sorted(int(r["conf_idx"]) for r in rows)}
    if len(rows) != 50:
        print(f"[unseen-embed] {name}: expected 50 sessions, found {len(rows)}", flush=True)
    for r in rows:
        assert [q for q, _ in r["traces"]] == Q, f"{name}: probes differ from LLMmap's"
    out = out_dir / f"{name}.npz"
    if out.exists() and len(np.load(out)["conf_idx"]) == len(rows):
        continue
    emb = emb or _Embedder(device_of())
    texts = [a[:MAX_CHARS] for r in rows for _, a in r["traces"]]
    A = emb(texts).reshape(len(rows), len(Q), -1)
    np.savez(out, emb=A, conf_idx=np.array([r["conf_idx"] for r in rows]))
    print(f"[unseen-embed] {name}: {len(rows)} sessions", flush=True)
(out_dir / "embed_report.json").write_text(json.dumps(report, indent=1))
