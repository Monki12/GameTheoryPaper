#!/usr/bin/env python3
"""
se_parser.py — Stack Exchange enforcement dynamics parser

Intervention event: Monica Cellio moderator removal, September 27, 2019
A top-down platform enforcement action that caused moderator resignations
across 30+ sites — directly analogous to the 2015 Reddit ban wave.

For each site archive:
  - Parses PostHistory.xml for closure (TypeId=10) and deletion (TypeId=12) events
  - Parses Posts.xml for daily question volume and score distribution
  - Computes daily enforcement rate C = (closures + deletions) / questions_posted
  - Outputs se_daily_metrics.parquet aligned to the intervention date

Usage:
    python StackExchange/se_parser.py \
        --data_dir StackExchange \
        --out_dir StackExchange/output
"""

import argparse
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import py7zr

# ── Constants ─────────────────────────────────────────────────────────────────

INTERVENTION_DATE = pd.Timestamp("2019-09-27")
PRE_WINDOW_DAYS   = 90    # how many days before intervention to keep
POST_WINDOW_DAYS  = 90    # how many days after intervention to keep
MIN_PRE_DAYS      = 21    # minimum pre-intervention days required

WINDOW_START = INTERVENTION_DATE - pd.Timedelta(days=PRE_WINDOW_DAYS)
WINDOW_END   = INTERVENTION_DATE + pd.Timedelta(days=POST_WINDOW_DAYS)

# PostHistoryTypeId values we care about
TYPEID_CLOSED    = 10   # question closed by votes or moderator  → enforcement C
TYPEID_REOPENED  = 11   # question reopened                      → tracked for net
TYPEID_DELETED   = 12   # post deleted by votes or moderator     → enforcement C
TYPEID_UNDELETED = 13   # post undeleted                         → tracked for net

ENFORCEMENT_TYPES = {TYPEID_CLOSED, TYPEID_DELETED}
ALL_TRACKED_TYPES = {TYPEID_CLOSED, TYPEID_REOPENED, TYPEID_DELETED, TYPEID_UNDELETED}


# ── XML parsers ───────────────────────────────────────────────────────────────

def parse_posthistory(xml_path: str) -> pd.DataFrame:
    """
    Parse PostHistory.xml with iterparse (memory-efficient for large files).
    Returns DataFrame with columns: day, type_id
    Filtered to the analysis window only.
    """
    rows = []
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == "row":
            type_id_str = elem.get("PostHistoryTypeId", "0")
            try:
                type_id = int(type_id_str)
            except ValueError:
                elem.clear()
                continue

            if type_id in ALL_TRACKED_TYPES:
                date_str = elem.get("CreationDate", "")
                if date_str:
                    try:
                        day = pd.Timestamp(date_str).normalize()
                        if WINDOW_START <= day <= WINDOW_END:
                            rows.append({"day": day, "type_id": type_id})
                    except Exception:
                        pass
            elem.clear()

    if not rows:
        return pd.DataFrame(columns=["day", "type_id"])
    return pd.DataFrame(rows)


def parse_posts(xml_path: str) -> pd.DataFrame:
    """
    Parse Posts.xml with iterparse.
    Returns DataFrame with columns: day, score
    Questions only (PostTypeId=1), filtered to analysis window.
    """
    rows = []
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == "row":
            try:
                post_type = int(elem.get("PostTypeId", "0"))
            except ValueError:
                elem.clear()
                continue

            if post_type == 1:   # questions only
                date_str = elem.get("CreationDate", "")
                score_str = elem.get("Score", "0")
                if date_str:
                    try:
                        day = pd.Timestamp(date_str).normalize()
                        if WINDOW_START <= day <= WINDOW_END:
                            rows.append({
                                "day":   day,
                                "score": int(score_str) if score_str else 0,
                            })
                    except Exception:
                        pass
            elem.clear()

    if not rows:
        return pd.DataFrame(columns=["day", "score"])
    return pd.DataFrame(rows)


# ── Per-site processing ───────────────────────────────────────────────────────

def process_site(archive_path: Path, tmp_dir: str) -> pd.DataFrame | None:
    """
    Extract PostHistory.xml and Posts.xml from a 7z archive,
    compute daily enforcement metrics, return site-level DataFrame.
    """
    site = archive_path.stem   # e.g. "interpersonal.stackexchange.com"
    print(f"  Processing {site} ...", flush=True)

    # ── Extract needed files ──────────────────────────────────────────────────
    site_tmp = os.path.join(tmp_dir, site)
    os.makedirs(site_tmp, exist_ok=True)

    try:
        with py7zr.SevenZipFile(archive_path, mode="r") as z:
            names = z.getnames()
            targets = [n for n in names if n in ("PostHistory.xml", "Posts.xml")]
            z.extract(path=site_tmp, targets=targets)
    except Exception as e:
        print(f"    [SKIP] Failed to extract {site}: {e}")
        return None

    ph_path = os.path.join(site_tmp, "PostHistory.xml")
    po_path = os.path.join(site_tmp, "Posts.xml")

    if not os.path.exists(ph_path) or not os.path.exists(po_path):
        print(f"    [SKIP] Missing XML files in {site}")
        return None

    # ── Parse ─────────────────────────────────────────────────────────────────
    try:
        ph_df = parse_posthistory(ph_path)
        po_df = parse_posts(po_path)
    except Exception as e:
        print(f"    [SKIP] Parse error in {site}: {e}")
        return None

    if ph_df.empty or po_df.empty:
        print(f"    [SKIP] No data in window for {site}")
        return None

    # ── Daily enforcement metrics ─────────────────────────────────────────────
    # From PostHistory: closures and deletions per day
    ph_day = (
        ph_df.groupby(["day", "type_id"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(ALL_TRACKED_TYPES), fill_value=0)
    )
    ph_day.columns.name = None
    rename = {
        TYPEID_CLOSED:    "n_closed",
        TYPEID_REOPENED:  "n_reopened",
        TYPEID_DELETED:   "n_deleted",
        TYPEID_UNDELETED: "n_undeleted",
    }
    ph_day = ph_day.rename(columns={k: v for k, v in rename.items() if k in ph_day.columns})
    for col in rename.values():
        if col not in ph_day.columns:
            ph_day[col] = 0

    # From Posts: daily question volume and mean score
    po_day = po_df.groupby("day").agg(
        n_questions=("score", "count"),
        mean_score=("score", "mean"),
    )

    # Merge on day
    all_days = pd.date_range(WINDOW_START, WINDOW_END, freq="D")
    daily = (
        pd.DataFrame(index=all_days)
        .join(ph_day, how="left")
        .join(po_day, how="left")
        .fillna(0)
    )
    daily.index.name = "day"
    daily = daily.reset_index()

    # ── Enforcement rate C_raw ────────────────────────────────────────────────
    # C = (closures + deletions) / max(questions, 1) — matches Reddit pipeline structure
    # Use 7-day rolling sum to smooth sparse days
    daily["n_enforcement"] = daily["n_closed"] + daily["n_deleted"]
    daily["C_raw"] = daily["n_enforcement"] / daily["n_questions"].clip(lower=1)

    # Rolling 7-day smoothed version (matches C_smooth in Reddit pipeline)
    daily["C_smooth"] = (
        daily["C_raw"]
        .rolling(7, min_periods=1, center=True)
        .mean()
    )

    # Legitimacy proxy T = normalised mean score (0–1 via min-max)
    score_min = daily["mean_score"].min()
    score_max = daily["mean_score"].max()
    score_range = score_max - score_min
    daily["T_proxy"] = (
        (daily["mean_score"] - score_min) / score_range
        if score_range > 0 else 0.5
    )

    # ── Label pre/post ────────────────────────────────────────────────────────
    daily["is_post_intervention"] = daily["day"] >= INTERVENTION_DATE

    # ── Data quality gate ─────────────────────────────────────────────────────
    n_pre = (daily["day"] < INTERVENTION_DATE).sum()
    n_pre_active = (
        (daily["day"] < INTERVENTION_DATE) & (daily["n_questions"] > 0)
    ).sum()

    if n_pre_active < MIN_PRE_DAYS:
        print(f"    [SKIP] Only {n_pre_active} active pre-intervention days (need {MIN_PRE_DAYS})")
        return None

    # Check there's actually moderation happening
    total_enforcement = daily.loc[~daily["is_post_intervention"], "n_enforcement"].sum()
    if total_enforcement < 5:
        print(f"    [SKIP] Too few enforcement events in pre-period ({total_enforcement})")
        return None

    daily["site"] = site
    print(f"    [OK]  {n_pre_active} pre-days, {total_enforcement:.0f} enforcement events in pre-period")

    # Clean up extracted files to save disk
    import shutil
    shutil.rmtree(site_tmp, ignore_errors=True)

    return daily


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parse Stack Exchange 7z archives into daily enforcement metrics")
    parser.add_argument("--data_dir",  default="StackExchange",        help="Directory containing .7z archives")
    parser.add_argument("--out_dir",   default="StackExchange/output", help="Output directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted(data_dir.glob("*.7z"))
    if not archives:
        print(f"No .7z files found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(archives)} archives")
    print(f"Analysis window: {WINDOW_START.date()} to {WINDOW_END.date()}")
    print(f"Intervention date: {INTERVENTION_DATE.date()} (Monica Cellio removal)")
    print()

    results = []
    skipped = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for archive in archives:
            df = process_site(archive, tmp_dir)
            if df is not None:
                results.append(df)
            else:
                skipped.append(archive.stem)

    if not results:
        print("No sites passed the quality gate. Exiting.")
        sys.exit(1)

    combined = pd.concat(results, ignore_index=True)

    # ── Save output ───────────────────────────────────────────────────────────
    out_parquet = out_dir / "se_daily_metrics.parquet"
    combined.to_parquet(out_parquet, index=False)
    print(f"\nSaved {len(combined):,} rows to {out_parquet}")

    # Summary CSV for inspection
    summary_rows = []
    for site, grp in combined.groupby("site"):
        pre  = grp[~grp["is_post_intervention"]]
        post = grp[grp["is_post_intervention"]]
        summary_rows.append({
            "site":                site,
            "n_pre_days":          len(pre),
            "n_post_days":         len(post),
            "pre_enforcement_sum": pre["n_enforcement"].sum(),
            "pre_C_mean":          pre["C_smooth"].mean(),
            "post_C_mean":         post["C_smooth"].mean(),
            "pre_questions_total": pre["n_questions"].sum(),
            "intervention_date":   INTERVENTION_DATE.date(),
        })
    summary = pd.DataFrame(summary_rows).sort_values("pre_C_mean", ascending=False)
    out_csv = out_dir / "se_site_summary.csv"
    summary.to_csv(out_csv, index=False)

    print(f"Saved site summary to {out_csv}")
    print()
    print("Site summary (sorted by pre-intervention enforcement rate):")
    print(summary[["site", "pre_C_mean", "pre_enforcement_sum", "pre_questions_total"]].to_string(index=False))
    print()
    print(f"Passed gate: {len(summary)} sites")
    if skipped:
        print(f"Skipped:     {len(skipped)} sites — {skipped}")


if __name__ == "__main__":
    main()
