"""Shared constants and paths for the assistant build pipeline.

Every build script runs from the repo root with $env:PYTHONPATH = "." (the repo's convention for
sub-folder scripts), so the root modules (pms_model, date_utils, features, ...) import by bare name
and every path below is relative to the root.
"""
import os

MILESTONES = list(range(20, 101, 10))   # 20k .. 100k
QUARTERS = ["Q1", "Q2", "Q3"]           # 2026 only -- the assistant's scope

# Build outputs that hold VINs. Git-ignored; never commit anything from here (the repo is public).
OUT_DIR = os.path.join("assistant", "build", "out")


def quarter_code(quarter):
    """'Q1' -> '2026Q1', the format the database stores (serve_quarter domain)."""
    return f"2026{quarter}"


# --- production NN family -------------------------------------------------------------------------
def production_model_dir(milestone):
    return os.path.join("production_models", f"{milestone}k")


def production_test_set(milestone, quarter):
    return os.path.join("test_sets", f"test_{milestone}k_{quarter}_2026_cand.csv")
