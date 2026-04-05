#!/usr/bin/env python3
"""
tbbt_full_parser.py  --  Parse all 25 TBBT interventions into daily metrics

TBBT has no removal_reason field (removed comments are absent from dataset).
We derive governance signals from what IS present:

  C_proxy  = quality-failure rate: fraction of days where mean_score is below
             the community's rolling 21-day baseline. When enforcement fails,
             low-quality content survives => mean score falls.
             Formula: C_proxy(t) = max(0, 1 - mean_score(t)/baseline_score(t))

  T_proxy  = normalised mean score (legitimacy proxy): higher = healthier community
             Formula: T_proxy(t) = (mean_score_7d(t) - min) / (max - min)

  GMI      = Governance Momentum Index (same formula as Reddit pipeline)
             GMI(t) = slope(C_proxy, t-14:t) / mean(C_proxy, t-28:t-14)

Intervention date = last timestamp in the in-before file + 1 day

Outputs:
  analysis/output/tbbt_daily_metrics.parquet
  analysis/output/tbbt_community_summary.csv
"""

import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT      = Path(__file__).parent.parent
DATA_DIRS = [ROOT / "18245670", ROOT / "19133343"]
OUT_DIR   = ROOT / "analysis" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GMI_WINDOW = 14
MIN_DAYS   = 21

ZIP_MAP = {
    "ban":           ("ban.zip",           "community-ban.zip"),
    "quarantine":    ("quarantine.zip",     "community-quarantine.zip"),
    "migration":     ("migration.zip",      "community-ban-migration.zip"),
    "post_removal":  ("post_removal.zip",   "post-removal.zip"),
}


def gmi(c: np.ndarray, window: int = GMI_WINDOW) -> np.ndarray:
    n   = len(c)
    out = np.full(n, np.nan)
    for i in range(2 * window, n):
        y_s = c[i - window: i]
        y_b = c[i - 2*window: i - window]
        if np.isnan(y_s).all():
            continue
        y_s = np.nan_to_num(y_s, nan=np.nanmean(y_s) if not np.isnan(y_s).all() else 0)
        y_b = np.nan_to_num(y_b, nan=np.nanmean(y_b) if not np.isnan(y_b).all() else 0)
        slope, *_ = stats.linregress(np.arange(window, dtype=float), y_s)
        base = np.mean(y_b)
        out[i] = slope / (base + 1e-6)
    return out


def parse_community_file(zf: zipfile.ZipFile, filepath: str) -> pd.DataFrame:
    """Read one in-before file, return daily aggregates."""
    daily: dict[str, dict] = defaultdict(lambda: {"n": 0, "score_sum": 0,
                                                    "authors": set()})
    with zf.open(filepath) as f:
        for raw in f:
            try:
                r = json.loads(raw)
            except Exception:
                continue
            ts  = r.get("created_utc")
            scr = r.get("score", 0) or 0
            aut = r.get("author", "")
            if ts is None:
                continue
            day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            daily[day]["n"]         += 1
            daily[day]["score_sum"] += scr
            daily[day]["authors"].add(aut)

    rows = []
    for day, d in sorted(daily.items()):
        rows.append({
            "day":        pd.Timestamp(day),
            "n_comments": d["n"],
            "mean_score": d["score_sum"] / d["n"] if d["n"] > 0 else 0,
            "n_authors":  len(d["authors"]),
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute C_proxy, T_proxy, GMI from raw daily aggregates."""
    df = df.sort_values("day").reset_index(drop=True)

    # Baseline score: 21-day rolling mean (lagged — uses only past data)
    df["baseline_score"] = (
        df["mean_score"]
        .rolling(21, min_periods=5)
        .mean()
        .shift(1)
        .fillna(df["mean_score"].mean())
    )

    # C_proxy: quality-failure rate (0 = normal, >0 = below-baseline quality)
    # Rationale: when moderation fails, low-quality content survives => mean score falls
    # below baseline. This is an OUTCOME proxy for governance failure, distinct from
    # Reddit's enforcement-rate proxy (process signal). GMI on this measures ACCELERATION
    # of quality decline, used for advance-warning validation only (not AUC classification).
    df["C_proxy"] = (
        (df["baseline_score"] - df["mean_score"])
        .clip(lower=0)
        / (df["baseline_score"].abs() + 1e-6)
    ).clip(0, 1)

    # 7-day smoothed C_proxy
    df["C_smooth"] = df["C_proxy"].rolling(7, min_periods=1, center=True).mean()

    # T_proxy: normalised mean score
    s_min, s_max = df["mean_score"].min(), df["mean_score"].max()
    df["T_proxy"] = (
        (df["mean_score"] - s_min) / (s_max - s_min + 1e-6)
    )

    # GMI
    df["GMI"] = gmi(df["C_smooth"].values)

    return df


def process_zip(zip_path: Path, intervention_type: str) -> list[dict]:
    """Parse all in-before files from a zip, return list of community DataFrames."""
    results = []
    with zipfile.ZipFile(zip_path) as zf:
        all_files = [n for n in zf.namelist()
                     if "in-before" in n.lower()
                     and not n.endswith("/")
                     and ".DS_Store" not in n
                     and "__MACOSX" not in n]

        for fpath in sorted(all_files):
            parts = fpath.split("/")
            community_folder = parts[1] if len(parts) > 1 else fpath
            # e.g. "2017-incels" -> year=2017, name="incels"
            year_str  = community_folder.split("-")[0]
            comm_name = "-".join(community_folder.split("-")[1:])

            print(f"  Parsing {community_folder} ({intervention_type})...", end=" ")

            df = parse_community_file(zf, fpath)
            if df.empty or len(df) < MIN_DAYS:
                print(f"SKIP (only {len(df)} days)")
                continue

            df = compute_signals(df)

            # Intervention date = day after last in-before record
            intervention_date = df["day"].max() + pd.Timedelta(days=1)

            df["community"]         = comm_name
            df["community_folder"]  = community_folder
            df["intervention_type"] = intervention_type
            df["intervention_date"] = intervention_date
            df["is_post"]           = df["day"] >= intervention_date
            df["days_to_event"]     = (df["day"] - intervention_date).dt.days

            n_pre  = (~df["is_post"]).sum()
            n_post = df["is_post"].sum()
            c_pre  = df.loc[~df["is_post"], "C_smooth"].mean()
            gmi_pre= df.loc[~df["is_post"], "GMI"].dropna()
            gmi_pre_mean = gmi_pre.mean() if len(gmi_pre) > 0 else np.nan

            print(f"OK ({n_pre} pre-days, C_pre={c_pre:.3f}, GMI_pre={gmi_pre_mean:+.4f})")
            results.append(df)

    return results


def main():
    print("=" * 60)
    print("TBBT Full Parser — 25 interventions")
    print("=" * 60)

    all_dfs = []

    for int_type, (zip_v1, zip_v2) in ZIP_MAP.items():
        # Use 18245670 (v1) as primary; 19133343 (v2) is a duplicate dataset
        zip_path = DATA_DIRS[0] / zip_v1
        if not zip_path.exists():
            zip_path = DATA_DIRS[1] / zip_v2
        if not zip_path.exists():
            print(f"WARNING: {int_type} zip not found")
            continue

        print(f"\n--- {int_type.upper()} ({zip_path.name}) ---")
        dfs = process_zip(zip_path, int_type)
        all_dfs.extend(dfs)

    if not all_dfs:
        print("No data parsed.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)

    # ── Save parquet ──────────────────────────────────────────────────────
    out_parquet = OUT_DIR / "tbbt_daily_metrics.parquet"
    combined.to_parquet(out_parquet, index=False)
    print(f"\nSaved {len(combined):,} rows -> {out_parquet}")

    # ── Community summary ─────────────────────────────────────────────────
    summary_rows = []
    for (comm, itype), grp in combined.groupby(["community", "intervention_type"]):
        pre  = grp[~grp["is_post"]]
        post = grp[grp["is_post"]]
        gmi_vals = pre["GMI"].dropna().values

        # Post-intervention slope of C_smooth
        post_c = post["C_smooth"].values[:30]
        if len(post_c) >= 7:
            t_idx = np.arange(len(post_c), dtype=float)
            valid = ~np.isnan(post_c)
            slope, _, _, pval, _ = stats.linregress(t_idx[valid], post_c[valid])
        else:
            slope, pval = np.nan, np.nan

        summary_rows.append({
            "community":         comm,
            "intervention_type": itype,
            "intervention_date": grp["intervention_date"].iloc[0].date(),
            "n_pre_days":        len(pre),
            "n_post_days":       len(post),
            "C_pre_mean":        pre["C_smooth"].mean(),
            "T_pre_mean":        pre["T_proxy"].mean(),
            "GMI_pre_mean":      gmi_vals.mean() if len(gmi_vals) > 0 else np.nan,
            "GMI_pre_last14":    gmi_vals[-14:].mean() if len(gmi_vals) >= 14 else np.nan,
            "post_slope":        slope,
            "post_slope_p":      pval,
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["intervention_type", "GMI_pre_mean"])
    out_csv = OUT_DIR / "tbbt_community_summary.csv"
    summary.to_csv(out_csv, index=False)

    print(f"\n{'='*60}")
    print("TBBT COMMUNITY SUMMARY")
    print(f"{'='*60}")
    print(f"{'Community':<28} {'Type':<14} {'GMI_pre':>9} {'C_pre':>7} {'post_slope':>11}")
    print("-" * 72)
    for _, r in summary.iterrows():
        print(f"  {r['community']:<26} {r['intervention_type']:<14} "
              f"{r['GMI_pre_mean']:>+9.4f} {r['C_pre_mean']:>7.4f} "
              f"{r['post_slope']:>+11.6f}")

    print(f"\nTotal interventions parsed: {len(summary)}")
    print(f"By type: {summary['intervention_type'].value_counts().to_dict()}")
    print(f"Saved summary -> {out_csv}")


if __name__ == "__main__":
    main()
