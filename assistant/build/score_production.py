"""Score every 2026 Q1-Q3 production cohort with the promoted production NNs.

Why recompute (2026-12-11): the stored production scores are not one trustworthy set. The Q1/Q2 files
in predictions/ predate the 2026-09-09 multi-key VIN fix (about half of today's cars are missing from
them), and the Q3 file was written the day a stale best_model.pt shadowed the 30k model. This script
re-scores all 27 milestone x quarter sets in one run, using the project's own scoring functions
(pms_model), and proves the result two ways:

  1. Q1/Q2 golden check -- reproduce the ROC AUC and the confusion matrix at 0.5 published in
     production_models/{m}k/metadata.json. Same model, same test file, same threshold: if anything in
     the scoring path were wrong (feature list, column order, settings), these would not match.
  2. Q3 delivered check -- every car on the delivered list salman/expected_cohort_{m}k_Q3_2026.csv
     (what the business received) must get the same probability. Not predictions/{m}k/
     scored_test_*_Q3_2026_cand.csv: the 30k one is the intermediate scored with the stale
     best_model.pt on 2026-09-09 (max difference 0.57), while the delivered 30k list matches exactly.

Run from the repo root:
    $env:PYTHONPATH = "."
    python assistant/build/score_production.py            # all 9 milestones
    python assistant/build/score_production.py 30 40      # selected milestones

Writes assistant/build/out/production_nn_scores.csv (vin-level, git-ignored) and a .summary.json with
each model file's SHA256 for the registry stage. Nothing touches the database here.
"""
import hashlib
import json
import os
import sys

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from config import MILESTONES, OUT_DIR, QUARTERS, production_model_dir, production_test_set, quarter_code
from pms_model import build_inference_matrix, load_artifacts, predict_proba, split_missing

DEVICE = torch.device("cpu")
THRESHOLD = 0.5   # production_models/{m}k/threshold.json ships 0.5 for all nine


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refuse_unsafe_environment():
    # The production models were trained with every PMS_* switch at its default (their manifests
    # record an empty env_pms). A leftover switch in this shell would silently change how features
    # are derived -- e.g. PMS_DELAY_VARIANT picks a different PMS_Delay definition.
    stray = sorted(k for k in os.environ if k.startswith("PMS_"))
    if stray:
        sys.exit(f"Refusing to score: {stray} set in this shell. Unset them first.")


def score_one(milestone, quarter):
    mdir = production_model_dir(milestone)
    # load_artifacts() prefers best_model.pt over model.pt when both exist; a leftover copy would
    # silently score a superseded model (this happened on 30k on 2026-09-09).
    if os.path.exists(os.path.join(mdir, "best_model.pt")):
        sys.exit(f"{mdir} contains best_model.pt -- it would be scored instead of model.pt. Remove it.")
    weights = os.path.join(mdir, "model.pt")
    # Pass the production feature list explicitly: the default is models/selected_features_{m}k.json,
    # a staging file that is not the list these weights were trained on.
    model, imputer, scaler, feats = load_artifacts(
        milestone, DEVICE, mdir=mdir, features_file=os.path.join(mdir, "selected_features.json"))

    df = pd.read_csv(production_test_set(milestone, quarter), low_memory=False)
    vins = df["VIN"].astype(str).values
    file_flag = df["TargetFlag"].astype(int).values      # the test file's own label (for the golden check)
    if len(set(vins)) != len(vins):
        sys.exit(f"{milestone}k {quarter}: duplicate VINs in the test file")

    X, missing = build_inference_matrix(df, milestone, feats)
    absent, gaps = split_missing(missing, df.columns)
    prob = predict_proba(model, imputer, scaler, X, DEVICE)
    if not ((prob >= 0) & (prob <= 1)).all():
        sys.exit(f"{milestone}k {quarter}: probabilities outside [0, 1]")

    scores = pd.DataFrame({"milestone": milestone, "quarter": quarter_code(quarter),
                           "vin": vins, "prob": prob})
    info = {"milestone": milestone, "quarter": quarter, "rows": len(df), "features": len(feats),
            "absent_categories": len(absent), "genuine_gaps": len(gaps), "gap_names": gaps[:10],
            "mean_prob": round(float(prob.mean()), 4), "model_sha256": sha256(weights)}
    return scores, info, file_flag


def golden_check(milestone, quarter, prob, file_flag):
    """Q1/Q2: reproduce metadata.json's published AUC and confusion matrix at 0.5."""
    md = json.load(open(os.path.join(production_model_dir(milestone), "metadata.json")))
    pub = md["validated_metrics"][f"{quarter}_2026"]
    pub_auc = pub["combined"]["ROC_AUC"]
    pub_cm = {k: pub["confusion_at_threshold_0.5"][k] for k in ("TP", "FN", "FP", "TN")}

    pred = (prob > THRESHOLD).astype(int)
    ours_cm = {"TP": int(((pred == 1) & (file_flag == 1)).sum()), "FN": int(((pred == 0) & (file_flag == 1)).sum()),
               "FP": int(((pred == 1) & (file_flag == 0)).sum()), "TN": int(((pred == 0) & (file_flag == 0)).sum())}
    ours_auc = roc_auc_score(file_flag, prob)
    # bool(): numpy comparisons return numpy.bool_, and `numpy.False_ is False` is False -- an
    # identity test on it silently treats a failure as a pass (this script did, once).
    ok = bool(abs(ours_auc - pub_auc) < 0.0006 and ours_cm == pub_cm)
    detail = f"AUC {ours_auc:.4f} vs published {pub_auc:.4f}; confusion {ours_cm} vs {pub_cm}"
    return ok, detail


def q3_delivered_check(milestone, scores):
    """Q3: the delivered list is a stale-filtered subset of the test set; each of its cars must match."""
    path = os.path.join("salman", f"expected_cohort_{milestone}k_Q3_2026.csv")
    if not os.path.exists(path):
        return None, "no delivered Q3 list to compare"
    sent = pd.read_csv(path, usecols=["VIN", "predicted_prob"]).rename(columns={"VIN": "vin"})
    sent["vin"] = sent["vin"].astype(str)
    both = sent.merge(scores, on="vin", how="left")
    unmatched = int(both["prob"].isna().sum())
    diff = (both["prob"] - both["predicted_prob"]).abs()
    ok = bool(unmatched == 0 and diff.max() < 1e-4)
    return ok, f"{len(sent) - unmatched}/{len(sent)} delivered cars matched, max |difference| {diff.max():.6f}"


def main():
    refuse_unsafe_environment()
    milestones = [int(a) for a in sys.argv[1:]] or MILESTONES
    os.makedirs(OUT_DIR, exist_ok=True)

    all_scores, summary, failures = [], [], []
    for m in milestones:
        for q in QUARTERS:
            scores, info, file_flag = score_one(m, q)
            if q in ("Q1", "Q2"):
                ok, detail = golden_check(m, q, scores["prob"].values, file_flag)
                info["check"] = "golden"
            else:
                ok, detail = q3_delivered_check(m, scores)
                info["check"] = "delivered Q3"
            info["check_ok"], info["check_detail"] = ok, detail
            if ok is not True:   # a failed check AND a check that could not run both stop the build
                failures.append(f"{m}k {q}: {detail}")
            print(f"{m:>3}k {q} | {info['rows']:>5} cars | {info['features']} features | "
                  f"gaps {info['genuine_gaps']} (+{info['absent_categories']} absent categories) | "
                  f"{'PASS' if ok else ('n/a ' if ok is None else 'FAIL')} {detail}")
            all_scores.append(scores)
            summary.append(info)

    out = os.path.join(OUT_DIR, "production_nn_scores.csv")
    pd.concat(all_scores, ignore_index=True).to_csv(out, index=False)
    with open(out.replace(".csv", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nwrote {out}  ({sum(len(s) for s in all_scores)} rows)")
    if failures:
        sys.exit("CHECK FAILURES:\n  " + "\n  ".join(failures))
    print("all checks passed")


if __name__ == "__main__":
    main()
