"""Stage 1 -- load service_visits: one row per service visit, from the raw history extracts.

This table is the evidence behind every target_flag: "did this car come in for its 30k in 2026 Q1?"
is answered from here. So the two silent-corruption traps from CLAUDE.md are handled at the door:
  * dates go through date_utils.parse_dates() (the raw files are day-first; a naive parse swaps
    day and month whenever the day is <= 12, without any error);
  * the service number goes through features.resolve_service_num() (Service_Code first, Description
    only as a fallback; 0 = non-PMS -- int('11_20') would silently give 1120).

Every unexpected condition stops the stage BEFORE anything is written, and the load itself runs in
one transaction, so the table is never half-loaded.

Run from the repo root (Docker stack up):
    $env:PYTHONPATH = "."
    python assistant/build/stage_visits.py
"""
import os
import sys

import pandas as pd

from config import RAW_ENCODING, SERVICE_HISTORY_FILES
from date_utils import parse_dates
from db import connect, copy_dataframe, stage
from features import resolve_service_num

COLUMNS = ["vin", "vehicle_key", "vehicle_magic", "wip_no", "service_date", "service_code",
           "service_num", "description", "mileage", "branch", "source_file"]


def text(s):
    """Strip whitespace; empty strings become missing (NULL in the database)."""
    s = s.astype("string").str.strip()
    return s.mask(s == "")


def drop_undated_non_pms(raw, path):
    """Rows whose Service_Date is '-' or blank cannot be placed in time.

    The Q2 extract has 3,845 of them (0.49%), all Description 'Others' / Service_Code '-' -- non-PMS,
    so no target_flag can depend on them. They are dropped ONLY while every one of them is non-PMS:
    an undated PMS visit could hide a real outcome, so that stops the load instead.
    """
    undated = raw["Service_Date"].str.strip().isin(["-", ""])
    if not undated.any():
        return raw
    if (n_pms := int((resolve_service_num(raw[undated]) > 0).sum())):
        sys.exit(f"{path}: {n_pms:,} PMS visits have no Service_Date -- refusing to drop them silently")
    print(f"  {os.path.basename(path)}: skipped {int(undated.sum()):,} undated non-PMS rows")
    return raw[~undated]


def read_history(spec):
    path = spec["path"]
    raw = pd.read_csv(path, dtype=str, encoding=RAW_ENCODING, keep_default_na=False)
    raw = drop_undated_non_pms(raw, path)
    out = pd.DataFrame({
        "vin": text(raw["Vin_No"]),
        "vehicle_key": text(raw["Vehicle_Key"]),
        "vehicle_magic": text(raw["Vehicle Magic"]),
        "wip_no": text(raw["WIPNo"]),
        "service_date": parse_dates(text(raw["Service_Date"])),
        "service_code": text(raw["Service_Code"]),
        "service_num": resolve_service_num(raw),
        "description": text(raw["Description"]),
        "mileage": pd.to_numeric(raw["Mileage"].str.replace(",", "", regex=False), errors="coerce"),
        "branch": text(raw["Service_Branch_Name"]),
        "source_file": os.path.basename(path),
    })

    # --- checks: stop before writing anything ---------------------------------------------------
    problems = []
    if (n := int(out["service_date"].isna().sum())):
        problems.append(f"{n:,} rows with an unparseable Service_Date")
    if (n := int(out["vehicle_key"].isna().sum())):
        problems.append(f"{n:,} rows without a Vehicle_Key")
    lo, hi = out["service_date"].min().date(), out["service_date"].max().date()
    if spec["first"] and str(lo) < spec["first"]:
        problems.append(f"first visit {lo} is before the expected start {spec['first']}")
    if spec["last"] and str(hi) > spec["last"]:
        problems.append(f"last visit {hi} is after the expected end {spec['last']} (day/month swap?)")
    if problems:
        sys.exit(f"{path}: refusing to load --\n  " + "\n  ".join(problems))

    mileage = out["mileage"]
    out["mileage"] = mileage.round().astype("Int64")
    out["service_date"] = out["service_date"].dt.date          # visits carry a date, not a time
    pms = int((out["service_num"] > 0).sum())
    print(f"  {os.path.basename(path)}: {len(out):,} visits | {lo} .. {hi} | PMS visits {pms:,} "
          f"| missing VIN {int(out['vin'].isna().sum()):,} | unreadable mileage {int(mileage.isna().sum()):,}")
    return out


def run(conn):
    frames = [read_history(spec) for spec in SERVICE_HISTORY_FILES]
    visits = pd.concat(frames, ignore_index=True)

    with stage(conn, "visits") as cur:
        # RESTART IDENTITY resets visit_id to 1, so a rebuild produces the same ids every time.
        cur.execute("TRUNCATE service_visits RESTART IDENTITY")
        sent = copy_dataframe(cur, "service_visits", visits, COLUMNS)
        cur.execute("SELECT count(*) FROM service_visits")
        loaded = cur.fetchone()[0]
        if loaded != sent:
            raise RuntimeError(f"sent {sent:,} rows but the table holds {loaded:,}")   # -> ROLLBACK
    print(f"  service_visits: {loaded:,} rows")


if __name__ == "__main__":
    with connect("builder") as conn:
        run(conn)
