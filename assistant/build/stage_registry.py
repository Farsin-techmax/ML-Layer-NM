"""Stage 2 -- load model_registry: one row per model file.

Every score in model_scores points at a row here, and every row carries the SHA256 of its model file,
so any number the assistant shows can be traced to the exact file that produced it. If a file is ever
swapped (as when a stale best_model.pt shadowed the 30k model on 2026-09-09), the fingerprint stops
matching.

Loaded here (36 rows):
  * 9 production NNs   -- status 'delivered', role 'serving', threshold 0.5 (threshold.json)
  * 27 D' tree seeds   -- status 'candidate', role 'seed', no threshold
The 9 D' 'serving' rows (seed averages) are added by the scores stage, once their threshold has been
chosen on 2026 Q1+Q2.

Rebuilding the registry empties model_scores too (scores reference the registry).

Run from the repo root (Docker stack up):
    $env:PYTHONPATH = "."
    python assistant/build/stage_registry.py
"""
import hashlib
import json
import os
import sys

from psycopg.types.json import Jsonb

from config import DPRIME_SEEDS, MILESTONES, TRAINED_THROUGH, dprime_model_dir, production_model_dir
from db import connect, stage

INSERT = """
INSERT INTO model_registry (model_id, family, milestone, seed, role, status, threshold, threshold_source,
                            trained_through, file_path, file_sha256, n_features, feature_list, metrics, notes)
VALUES (%(model_id)s, %(family)s, %(milestone)s, %(seed)s, %(role)s, %(status)s, %(threshold)s,
        %(threshold_source)s, %(trained_through)s, %(file_path)s, %(file_sha256)s, %(n_features)s,
        %(feature_list)s, %(metrics)s, %(notes)s)
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def production_rows():
    for m in MILESTONES:
        d = production_model_dir(m)
        if os.path.exists(os.path.join(d, "best_model.pt")):
            sys.exit(f"{d} contains best_model.pt -- it would shadow model.pt. Remove it first.")
        weights = os.path.join(d, "model.pt")
        md = load_json(os.path.join(d, "metadata.json"))
        feats = load_json(os.path.join(d, "selected_features.json"))
        thr = load_json(os.path.join(d, "threshold.json"))["threshold"]
        caveats = md.get("known_caveats")
        yield {
            "model_id": f"production_nn_{m}k", "family": "production_nn", "milestone": m,
            "seed": md["provenance"].get("seed"), "role": "serving", "status": "delivered",
            "threshold": thr, "threshold_source": "production_models threshold.json (default 0.5, not swept)",
            "trained_through": TRAINED_THROUGH, "file_path": weights.replace("\\", "/"),
            "file_sha256": sha256(weights), "n_features": len(feats), "feature_list": Jsonb(feats),
            "metrics": Jsonb(md.get("validated_metrics")),
            "notes": json.dumps(caveats) if not isinstance(caveats, str) else caveats,
        }


def dprime_seed_rows():
    for m in MILESTONES:
        for s in DPRIME_SEEDS:
            d = dprime_model_dir(m, s)
            weights = os.path.join(d, "model.joblib")
            feats = load_json(os.path.join(d, "selected_features.json"))
            feats = feats if isinstance(feats, list) else feats.get("features", feats)
            yield {
                "model_id": f"dprime_tree_{m}k_s{s}", "family": "dprime_tree", "milestone": m,
                "seed": s, "role": "seed", "status": "candidate",
                "threshold": None, "threshold_source": None,
                "trained_through": TRAINED_THROUGH, "file_path": weights.replace("\\", "/"),
                "file_sha256": sha256(weights), "n_features": len(feats), "feature_list": Jsonb(feats),
                "metrics": None,
                "notes": "D' v2 +-45-day list, HistGradientBoosting, strict-quarter label; experiment, not promoted",
            }


def run(conn):
    rows = list(production_rows()) + list(dprime_seed_rows())
    with stage(conn, "registry") as cur:
        # model_scores references model_registry; CASCADE empties it too, and the scores stage rebuilds it.
        cur.execute("TRUNCATE model_registry CASCADE")
        cur.executemany(INSERT, rows)   # 36 rows: a plain parameterised INSERT is fine (COPY is for bulk)
        cur.execute("SELECT family, role, count(*) FROM model_registry GROUP BY 1, 2 ORDER BY 1, 2")
        for family, role, n in cur.fetchall():
            print(f"  {family:14s} {role:8s} {n}")


if __name__ == "__main__":
    with connect("builder") as conn:
        run(conn)
