#!/usr/bin/env python3
"""
retrospective_sim.py  --  Day-by-day backtest of the GMI alert system

Simulates deploying GMI monitoring on each community, using only data
available up to day t (no lookahead). Measures:
  - Confusion matrix: (flagged/not flagged) x (intervened/stable)
  - Precision, recall, F1
  - Median advance warning (days before actual intervention)

Reddit 2015: 2 treated (ban), 14 controls
TBBT: 25 treated (various interventions)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

ROOT     = Path(__file__).parent.parent
OUT_DIR  = ROOT / "analysis" / "output"
PLOT_DIR = ROOT / "analysis" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BAN_DATE   = pd.Timestamp("2015-06-10", tz="UTC")
BANNED_R   = {"CoonTown", "fatpeoplehate"}
GMI_WIN    = 7
ALERT_THR  = -0.01    # Reddit threshold (true enforcement signal)
TBBT_THR   = -0.005   # TBBT threshold (score-based proxy, weaker signal)
CONSEC     = 7        # consecutive days below threshold to trigger alert


def compute_gmi_causal(c: np.ndarray, window: int = GMI_WIN) -> np.ndarray:
    """Causal GMI: at each t, uses only data c[:t]."""
    n   = len(c)
    out = np.full(n, np.nan)
    for i in range(2 * window, n):
        y_s = np.nan_to_num(c[i-window:i],   nan=0.0)
        y_b = np.nan_to_num(c[i-2*window:i-window], nan=0.0)
        slope, *_ = stats.linregress(np.arange(window, dtype=float), y_s)
        out[i] = slope / (np.mean(y_b) + 1e-6)
    return out


def find_alert_day(gmi_series: np.ndarray, thr: float, consec: int) -> int:
    """Return index of first day alert fires, or -1 if never."""
    count = 0
    for i, g in enumerate(gmi_series):
        if np.isnan(g):
            count = 0
            continue
        if g < thr:
            count += 1
            if count >= consec:
                return i
        else:
            count = 0
    return -1


def main():
    print("=" * 60)
    print("Retrospective GMI Alert System Backtest")
    print("=" * 60)

    # ── Reddit 2015 ───────────────────────────────────────────────────────
    reddit_path = ROOT / "Reddit-2015-v2" / "output" / "daily_metrics.parquet"
    dm = pd.read_parquet(reddit_path)
    dm["day"] = pd.to_datetime(dm["day"], utc=True)

    reddit_results = []
    for sub, grp in dm.groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        g   = compute_gmi_causal(c)
        days= grp["day"].values
        treated = sub in BANNED_R

        # Find alert day (only looking at pre-ban window for both groups)
        ban_idx = np.where(grp["day"] >= BAN_DATE)[0]
        ban_idx = int(ban_idx[0]) if len(ban_idx) > 0 else len(days)
        g_pre = g[:ban_idx]

        alert_idx = find_alert_day(g_pre, ALERT_THR, CONSEC)
        flagged = alert_idx >= 0

        if flagged:
            alert_day   = pd.Timestamp(days[alert_idx]).tz_localize("UTC") if pd.Timestamp(days[alert_idx]).tzinfo is None else pd.Timestamp(days[alert_idx])
            advance_days_val = (BAN_DATE - alert_day).days if treated else None
        else:
            alert_day   = None
            advance_days_val = None

        reddit_results.append({
            "community": sub,
            "platform": "Reddit2015",
            "treated": treated,
            "flagged": flagged,
            "alert_day": alert_day,
            "intervention_type": "ban" if treated else "stable",
            "advance_days": advance_days_val,
        })

    reddit_df = pd.DataFrame(reddit_results)

    # ── TBBT ──────────────────────────────────────────────────────────────
    tbbt_path = OUT_DIR / "tbbt_daily_metrics.parquet"
    tbbt = pd.read_parquet(tbbt_path)
    tbbt["day"] = pd.to_datetime(tbbt["day"])

    tbbt_results = []
    for (comm, itype), grp in tbbt.groupby(["community", "intervention_type"]):
        grp = grp.sort_values("day").reset_index(drop=True)
        g   = grp["GMI"].values
        int_date = grp["intervention_date"].iloc[0]
        int_idx  = np.where(grp["day"] >= int_date)[0]
        int_idx  = int(int_idx[0]) if len(int_idx) > 0 else len(grp)
        g_pre = g[:int_idx]
        days  = grp["day"].values

        alert_idx = find_alert_day(g_pre, TBBT_THR, CONSEC)
        flagged = alert_idx >= 0

        if flagged:
            alert_day = pd.Timestamp(days[alert_idx])
            advance_days_val = (pd.Timestamp(int_date) - alert_day).days
            advance_days_val = float(advance_days_val) if advance_days_val > 0 else None
        else:
            alert_day = None
            advance_days_val = None

        tbbt_results.append({
            "community": comm,
            "platform": "TBBT",
            "treated": True,
            "flagged": flagged,
            "alert_day": alert_day,
            "intervention_type": itype,
            "advance_days": advance_days_val,
        })

    tbbt_df = pd.DataFrame(tbbt_results)

    # ── Confusion matrix ──────────────────────────────────────────────────
    all_df = pd.concat([reddit_df, tbbt_df], ignore_index=True)

    tp = ((all_df["treated"]) & (all_df["flagged"])).sum()
    fp = ((~all_df["treated"]) & (all_df["flagged"])).sum()
    tn = ((~all_df["treated"]) & (~all_df["flagged"])).sum()
    fn = ((all_df["treated"]) & (~all_df["flagged"])).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"\n=== CONFUSION MATRIX ===")
    print(f"  {'':14}  Flagged  Not Flagged")
    print(f"  {'Treated':14}  {tp:7d}  {fn:11d}  (TP={tp}, FN={fn})")
    print(f"  {'Stable':14}  {fp:7d}  {tn:11d}  (FP={fp}, TN={tn})")
    print(f"\n  Precision:  {precision:.3f}")
    print(f"  Recall:     {recall:.3f}")
    print(f"  F1:         {f1:.3f}")
    print(f"  FPR:        {fpr:.3f}")

    # ── Advance warning ───────────────────────────────────────────────────
    advance = all_df["advance_days"].dropna().values
    reddit_advance = reddit_df["advance_days"].dropna().values
    tbbt_advance   = tbbt_df["advance_days"].dropna().values

    print(f"\n=== ADVANCE WARNING ===")
    print(f"  Communities with advance warning: {len(advance)} / {all_df['treated'].sum()}")
    if len(advance) > 0:
        print(f"  All platforms:  median={np.median(advance):.1f}d, mean={np.mean(advance):.1f}d")
    if len(reddit_advance) > 0:
        print(f"  Reddit only:    median={np.median(reddit_advance):.1f}d  (N={len(reddit_advance)})")
    if len(tbbt_advance) > 0:
        print(f"  TBBT only:      median={np.median(tbbt_advance):.1f}d  (N={len(tbbt_advance)})")

    # ── Per-community results ─────────────────────────────────────────────
    print(f"\n=== REDDIT COMMUNITY DETAIL ===")
    for _, row in reddit_df.iterrows():
        mark = "TP" if row["treated"] and row["flagged"] else \
               "FP" if not row["treated"] and row["flagged"] else \
               "TN" if not row["treated"] and not row["flagged"] else "FN"
        adv_str = f" +{row['advance_days']:.0f}d advance" if row["advance_days"] else ""
        print(f"  [{mark}] {row['community']:<22} flagged={row['flagged']}{adv_str}")

    # ── PLOT ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Figure 11 -- Retrospective GMI Alert System Backtest\n"
        f"Precision={precision:.2f}, Recall={recall:.2f}, F1={f1:.2f} | "
        f"Advance warning median={np.median(advance):.0f}d (N={len(advance)})",
        fontsize=10, fontweight="bold",
    )

    # Panel A: Confusion matrix heatmap
    ax = axes[0]
    cm = np.array([[tp, fn], [fp, tn]])
    im = ax.imshow(cm, cmap="RdYlGn", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Flagged", "Not Flagged"], fontsize=10)
    ax.set_yticklabels(["Treated\n(Intervened)", "Stable\n(Control)"], fontsize=10)
    for i in range(2):
        for j in range(2):
            label = ["TP", "FN", "FP", "TN"][i*2+j]
            ax.text(j, i, f"{label}\n{cm[i,j]}", ha="center", va="center",
                    fontsize=14, fontweight="bold")
    ax.set_title(f"A. Confusion Matrix\nPrec={precision:.2f}, Rec={recall:.2f}, F1={f1:.2f}",
                 fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Panel B: Advance warning histogram
    ax = axes[1]
    bins = np.arange(0, max(advance)+10, 5) if len(advance) > 0 else [0, 10]
    if len(tbbt_advance) > 0:
        ax.hist(tbbt_advance, bins=bins, color="#85C1E9", alpha=0.8,
                edgecolor="white", label=f"TBBT (N={len(tbbt_advance)})")
    if len(reddit_advance) > 0:
        ax.hist(reddit_advance, bins=bins, color="#C0392B", alpha=0.9,
                edgecolor="white", label=f"Reddit (N={len(reddit_advance)})")
    if len(advance) > 0:
        ax.axvline(np.median(advance), color="black", lw=2, ls="--",
                   label=f"Median={np.median(advance):.0f}d")
    ax.set_xlabel("Days of advance warning before intervention")
    ax.set_ylabel("Count")
    ax.set_title(f"B. Advance Warning Distribution\n"
                 f"N={len(advance)}, median={np.median(advance):.0f} days", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p_path = PLOT_DIR / "fig11_retrospective.png"
    plt.savefig(p_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {p_path}")

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "advance_warning_n": len(advance),
        "advance_warning_median": float(np.median(advance)) if len(advance) > 0 else None,
        "advance_warning_mean": float(np.mean(advance)) if len(advance) > 0 else None,
        "reddit_advance_median": float(np.median(reddit_advance)) if len(reddit_advance) > 0 else None,
        "tbbt_advance_median": float(np.median(tbbt_advance)) if len(tbbt_advance) > 0 else None,
    }
    with open(OUT_DIR / "retrospective_sim_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'retrospective_sim_results.json'}")

    print(f"\n{'='*60}")
    print("SUMMARY FOR PAPER")
    print(f"{'='*60}")
    print(f"Retrospective GMI alert backtest (Reddit 2015 + TBBT 25 interventions):")
    print(f"  Precision = {precision:.2f}  (fraction of alerts that were real interventions)")
    print(f"  Recall    = {recall:.2f}  (fraction of interventions caught in advance)")
    print(f"  F1 score  = {f1:.2f}")
    print(f"  False positive rate = {fpr:.2%} on stable communities")
    if len(advance) > 0:
        print(f"  Advance warning: median {np.median(advance):.0f} days before intervention")


if __name__ == "__main__":
    main()
