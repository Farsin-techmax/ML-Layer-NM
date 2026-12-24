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

# Database credentials (git-ignored; template in assistant/.env.example).
ENV_FILE = os.path.join("assistant", ".env")


def quarter_code(quarter):
    """'Q1' -> '2026Q1', the format the database stores (serve_quarter domain)."""
    return f"2026{quarter}"


# --- raw service history ----------------------------------------------------------------------------
# Base history ends 2026-06-29; the Q3 file holds Jul-Sep 2026 visits only (used for Q3 outcomes).
SERVICE_HISTORY_FILES = [
    {"path": os.path.join("data", "Service_History_Q2-2026.csv"), "first": None,         "last": "2026-06-29"},
    {"path": os.path.join("Q3", "Service_History_Q3-2026.csv"),   "first": "2026-07-01", "last": "2026-09-30"},
]
RAW_ENCODING = "ISO-8859-1"   # how every raw extract in this repo is read


# --- production NN family -------------------------------------------------------------------------
def production_model_dir(milestone):
    return os.path.join("production_models", f"{milestone}k")


def production_test_set(milestone, quarter):
    return os.path.join("test_sets", f"test_{milestone}k_{quarter}_2026_cand.csv")


# --- D' tree family (+-45-day lists, experiment, not promoted) -------------------------------------
DPRIME_SEEDS = [42, 7, 123]
TRAINED_THROUGH = "2025-12-31"   # both families train on cohorts up to 2025 Q4


def dprime_model_dir(milestone, seed):
    return os.path.join("models", f"{milestone}k_dprime_v2_pad45_tree_s{seed}")


def dprime_test_set(milestone, quarter):
    return os.path.join("test_sets", f"test_{milestone}k_{quarter}_2026_dprime_v2_pad45.csv")
