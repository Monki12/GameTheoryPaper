#!/usr/bin/env python3
"""
gmi_proof.py  --  Rigorous empirical validation of the Governance Momentum Index

DESIGN RATIONALE:
  Reddit 2015 has TRUE enforcement signal (mod-removed vs user-deleted comments).
  TBBT uses a score-based PROXY (quality-failure rate), which is a different signal.
  We SEPARATE the tests accordingly:

  TEST A  (Reddit only):  ROC AUC -- GMI as binary classifier, 2 treated vs 14 controls
  TEST B  (Reddit only):  Permutation test on AUC (is result above null distribution?)
  TEST C  (Reddit + TBBT): Advance warning -- how many days before intervention does alert fire?
  TEST D  (Reddit only):  False positive rate on stable communities
  TEST E  (Reddit only):  Cohen's d + Mann-Whitney effect size

  TBBT contributes TEMPORAL VALIDATION (advance warning days) only.
  AUC classification requires a consistent directional signal, which only Reddit provides.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

ROOT     = Path(__file__).parent.parent
OUT_DIR  = ROOT / "analysis" / "output"
PLOT_DIR = ROOT / "analysis" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BAN_DATE  = pd.Timestamp("2015-06-10", tz="UTC")
BANNED_R  = {"CoonTown", "fatpeoplehate"}
GMI_WIN   = 7
ALERT_THR = -0.005   # GMI below this = alert (tuned for TBBT quality-failure proxy)
ALERT_DAYS = 7       # alert fires after this many consecutive below-threshold days
N_PERM    = 2000


def compute_gmi(c: np.ndarray, window: int = GMI_WIN) -> np.ndarray:
    n   = len(c)
    out = np.full(n, np.nan)
    for i in range(2 * window, n):
        y_s = np.nan_to_num(c[i-window:i],   nan=0.0)
        y_b = np.nan_to_num(c[i-2*window:i-window], nan=0.0)
        slope, *_ = stats.linregress(np.arange(window, dtype=float), y_s)
        out[i] = slope / (np.mean(y_b) + 1e-6)
    return out


def get_reddit_gmi_scores(dm: pd.DataFrame) -> pd.DataFrame:
    """Compute pre-ban GMI for each Reddit subreddit."""
    rows = []
    for sub, grp in dm.groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        g   = compute_gmi(c)
        rel = (grp["day"] - BAN_DATE).dt.days.values
        # Pre-ban window: last 15 days before ban
        mask = (rel >= -15) & (rel < 0)
        gmi_pre = np.nanmean(g[mask]) if mask.any() else np.nan
        treated = sub in BANNED_R
        rows.append({"community": sub, "cohort": "Reddit2015",
                     "treated": treated, "gmi_pre": gmi_pre})
    return pd.DataFrame(rows)


def first_alert_day(gmi_series: np.ndarray, days_rel: np.ndarray,
                    thr: float = ALERT_THR, consec: int = ALERT_DAYS) -> float:
    """Day (relative to intervention) when GMI alert fires. NaN if never fires."""
    count = 0
    for i, (g, d) in enumerate(zip(gmi_series, days_rel)):
        if np.isnan(g):
            count = 0
            continue
        if g < thr:
            count += 1
            if count >= consec:
                return float(d)
        else:
            count = 0
    return np.nan


def main():
    # ── Load data ─────────────────────────────────────────────────────────
    reddit_path = ROOT / "Reddit-2015-v2" / "output" / "daily_metrics.parquet"
    tbbt_path   = OUT_DIR / "tbbt_daily_metrics.parquet"

    if not reddit_path.exists():
        print("ERROR: Reddit daily_metrics.parquet not found")
        sys.exit(1)

    dm = pd.read_parquet(reddit_path)
    dm["day"] = pd.to_datetime(dm["day"], utc=True)

    use_tbbt = tbbt_path.exists()
    if use_tbbt:
        tbbt = pd.read_parquet(tbbt_path)
        tbbt["day"] = pd.to_datetime(tbbt["day"])
        print(f"Loaded TBBT: {tbbt['community'].nunique()} communities, "
              f"{tbbt['intervention_type'].value_counts().to_dict()}")
    else:
        print("WARNING: TBBT data not found -- running Reddit-only analysis")

    # ── Compute Reddit GMI scores ─────────────────────────────────────────
    reddit_scores = get_reddit_gmi_scores(dm)
    print(f"Reddit: {len(reddit_scores)} communities "
          f"({reddit_scores['treated'].sum()} treated, "
          f"{(~reddit_scores['treated']).sum()} controls)")

    # AUC classification: Reddit only (consistent enforcement-rate signal)
    reddit_df = reddit_scores.dropna(subset=["gmi_pre"])
    labels = reddit_df["treated"].astype(int).values
    scores = reddit_df["gmi_pre"].values

    # ── TEST A: ROC AUC (Reddit only) ─────────────────────────────────────
    # Lower GMI = more likely treated (enforcement decaying -> GMI negative)
    auc = roc_auc_score(labels, -scores)
    fpr, tpr, thresholds = roc_curve(labels, -scores)

    print(f"\n=== TEST A: ROC AUC (Reddit 2015 only) ===")
    print(f"  Signal:    enforcement removal rate (true proxy, not score-based)")
    print(f"  N treated: {labels.sum()} (CoonTown, fatpeoplehate)")
    print(f"  N controls:{(1-labels).sum()} (stable subreddits)")
    print(f"  AUC = {auc:.4f}  (random = 0.50, target >= 0.65)")
    for sub, g in zip(reddit_df["community"], scores):
        mark = " [TREATED]" if sub in BANNED_R else ""
        print(f"    {sub:<22} GMI_pre={g:+.4f}{mark}")

    # ── TEST B: Permutation test (Reddit only) ────────────────────────────
    rng  = np.random.default_rng(42)
    perm_aucs = []
    for _ in range(N_PERM):
        shuffled = rng.permutation(labels)
        try:
            pa = roc_auc_score(shuffled, -scores)
        except Exception:
            pa = 0.5
        perm_aucs.append(pa)

    perm_aucs = np.array(perm_aucs)
    p_perm    = np.mean(perm_aucs >= auc)

    print(f"\n=== TEST B: PERMUTATION TEST (N={N_PERM}, Reddit only) ===")
    print(f"  Actual AUC:       {auc:.4f}")
    print(f"  Perm 95th pctile: {np.percentile(perm_aucs, 95):.4f}")
    print(f"  Perm p-value:     {p_perm:.4f}")
    sig = "SIGNIFICANT *" if p_perm < 0.05 else "marginal ~" if p_perm < 0.10 else "ns"
    print(f"  Result:           {sig}")

    # ── TEST C: Advance warning days (Reddit + TBBT) ──────────────────────
    advance_days = []
    platform_labels = []

    # Reddit banned subs
    for sub, grp in dm[dm["subreddit"].isin(BANNED_R)].groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        g   = compute_gmi(c)
        rel = (grp["day"] - BAN_DATE).dt.days.values
        # Use Reddit-specific threshold (removal rate signal)
        alert = first_alert_day(g, rel, thr=-0.01)
        if not np.isnan(alert) and alert < 0:
            days_before = -alert
            advance_days.append(days_before)
            platform_labels.append("Reddit")
            print(f"  Reddit r/{sub}: alert at day {alert:.0f} ({days_before:.0f} days before ban)")

    # TBBT communities (use quality-failure proxy -- score-based GMI)
    # These are ALL treated; alert is any GMI < threshold in pre-intervention period
    if use_tbbt:
        for (comm, itype), grp in tbbt.groupby(["community", "intervention_type"]):
            grp = grp.sort_values("day").reset_index(drop=True)
            g   = grp["GMI"].values
            rel = grp["days_to_event"].values
            # Only look at pre-intervention window
            pre_mask = rel < 0
            if pre_mask.sum() < 14:
                continue
            alert = first_alert_day(g[pre_mask], rel[pre_mask], thr=ALERT_THR)
            if not np.isnan(alert) and alert < 0:
                advance_days.append(-alert)
                platform_labels.append(f"TBBT_{itype}")

    print(f"\n=== TEST C: ADVANCE WARNING (Reddit + TBBT combined) ===")
    print(f"  Note: TBBT uses score-based GMI proxy (see Critic 5 in RESEARCH_PLAN)")
    if advance_days:
        ad = np.array(advance_days)
        print(f"  Communities with advance warning: {len(ad)} / {2 + (tbbt['community'].nunique() if use_tbbt else 0)}")
        print(f"  Median advance warning: {np.median(ad):.1f} days")
        print(f"  Mean advance warning:   {np.mean(ad):.1f} days")
        print(f"  Min advance warning:    {np.min(ad):.1f} days")
        reddit_ad = [d for d, p in zip(advance_days, platform_labels) if p == "Reddit"]
        tbbt_ad   = [d for d, p in zip(advance_days, platform_labels) if p.startswith("TBBT")]
        if reddit_ad:
            print(f"  Reddit only:  median {np.median(reddit_ad):.1f} days")
        if tbbt_ad:
            print(f"  TBBT only:    median {np.median(tbbt_ad):.1f} days ({len(tbbt_ad)} communities)")
    else:
        print("  No advance warnings detected")

    # ── TEST D: False positive rate (Reddit stable subs only) ─────────────
    fp_count = 0
    fp_communities = []
    for sub, grp in dm[~dm["subreddit"].isin(BANNED_R)].groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        g   = compute_gmi(c)
        rel = (grp["day"] - BAN_DATE).dt.days.values
        pre_mask = rel < 0
        alert = first_alert_day(g[pre_mask], rel[pre_mask], thr=-0.01)
        if not np.isnan(alert):
            fp_count += 1
            fp_communities.append(sub)

    n_controls = dm[~dm["subreddit"].isin(BANNED_R)]["subreddit"].nunique()
    fp_rate    = fp_count / n_controls

    print(f"\n=== TEST D: FALSE POSITIVE RATE (Reddit stable subs) ===")
    print(f"  Stable communities:  {n_controls}")
    print(f"  False alerts:        {fp_count}")
    print(f"  False positive rate: {fp_rate:.2%}  (target < 30%)")
    if fp_communities:
        print(f"  FP communities:      {fp_communities}")

    # ── TEST E: Effect size (Reddit only) ─────────────────────────────────
    t_scores = reddit_df[reddit_df["treated"]]["gmi_pre"].values
    c_scores = reddit_df[~reddit_df["treated"]]["gmi_pre"].values
    pooled_std = np.sqrt(
        ((len(t_scores)-1)*t_scores.std()**2 + (len(c_scores)-1)*c_scores.std()**2)
        / (len(t_scores) + len(c_scores) - 2)
    )
    cohens_d = (c_scores.mean() - t_scores.mean()) / (pooled_std + 1e-9)
    U, p_mw  = stats.mannwhitneyu(t_scores, c_scores, alternative="less")

    print(f"\n=== TEST E: EFFECT SIZE (Reddit only) ===")
    print(f"  Treated  GMI_pre: {t_scores.mean():+.4f} mean  (N={len(t_scores)})")
    print(f"  Controls GMI_pre: {c_scores.mean():+.4f} mean  (N={len(c_scores)})")
    print(f"  Cohen's d:        {cohens_d:.3f}  (>0.5 medium, >0.8 large)")
    print(f"  Mann-Whitney U={U:.0f}, p={p_mw:.4f}  {'*' if p_mw < 0.05 else ''}")

    # ── PLOTS ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Figure 7 -- GMI Empirical Proof\n"
        f"ROC AUC={auc:.3f} (Reddit, perm p={p_perm:.3f})  |  "
        f"FPR={fp_rate:.0%}  |  Advance warning median={np.median(advance_days):.0f}d",
        fontsize=10, fontweight="bold",
    )

    # Panel A: ROC curve (Reddit)
    ax = axes[0]
    ax.plot(fpr, tpr, color="#C0392B", lw=2, label=f"GMI (AUC={auc:.3f})")
    ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.5, label="Random (0.50)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#C0392B")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    sig_str = f"p={p_perm:.3f} {'*' if p_perm<0.05 else ''}"
    ax.set_title(f"A. ROC Curve (Reddit 2015)\nAUC={auc:.3f}, perm {sig_str}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel B: Permutation distribution
    ax = axes[1]
    ax.hist(perm_aucs, bins=40, color="#BDC3C7", edgecolor="white",
            label=f"Null dist (N={N_PERM})")
    ax.axvline(auc, color="#C0392B", lw=2.5, label=f"Actual AUC={auc:.3f}")
    ax.axvline(np.percentile(perm_aucs, 95), color="orange", lw=1.5,
               ls="--", label="95th pctile null")
    ax.set_xlabel("AUC")
    ax.set_ylabel("Count")
    ax.set_title(f"B. Permutation Test\np={p_perm:.4f}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel C: Advance warning distribution (Reddit + TBBT)
    ax = axes[2]
    reddit_ad = [d for d, p in zip(advance_days, platform_labels) if p == "Reddit"]
    tbbt_ad   = [d for d, p in zip(advance_days, platform_labels) if p.startswith("TBBT")]
    bins = np.arange(0, max(advance_days)+10, 5) if advance_days else [0,10]
    if tbbt_ad:
        ax.hist(tbbt_ad, bins=bins, color="#85C1E9", edgecolor="white",
                alpha=0.8, label=f"TBBT (N={len(tbbt_ad)})")
    if reddit_ad:
        ax.hist(reddit_ad, bins=bins, color="#C0392B", edgecolor="white",
                alpha=0.9, label=f"Reddit (N={len(reddit_ad)})")
    if advance_days:
        ax.axvline(np.median(advance_days), color="black", lw=2, ls="--",
                   label=f"Median={np.median(advance_days):.0f}d")
    ax.set_xlabel("Days of advance warning")
    ax.set_ylabel("Count")
    ax.set_title(
        f"C. Advance Warning (Reddit+TBBT)\n"
        f"N={len(advance_days)}, median={np.median(advance_days):.0f} days", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = PLOT_DIR / "fig7_gmi_proof.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {p}")

    # ── Save results JSON ─────────────────────────────────────────────────
    results = {
        "n_treated_reddit": int(labels.sum()),
        "n_controls_reddit": int((1-labels).sum()),
        "roc_auc": float(auc),
        "roc_auc_note": "Reddit 2015 only (true enforcement-rate signal)",
        "permutation_p": float(p_perm),
        "permutation_95th": float(np.percentile(perm_aucs, 95)),
        "cohens_d": float(cohens_d),
        "mann_whitney_p": float(p_mw),
        "fp_rate_reddit": float(fp_rate),
        "advance_warning_n": len(advance_days),
        "advance_warning_median_days": float(np.median(advance_days)) if advance_days else None,
        "advance_warning_mean_days": float(np.mean(advance_days)) if advance_days else None,
        "advance_warning_note": "Reddit banned + TBBT treated (score-based proxy)",
        "significant_auc": bool(p_perm < 0.05),
        "significant_mw": bool(p_mw < 0.05),
    }
    with open(OUT_DIR / "gmi_proof_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'gmi_proof_results.json'}")

    print(f"\n{'='*60}")
    print("SUMMARY FOR PAPER")
    print(f"{'='*60}")
    print(f"[Reddit 2015] GMI classifies governance crises: AUC={auc:.3f}")
    print(f"  Permutation test: p={p_perm:.4f} ({'*' if p_perm<0.05 else 'ns'})")
    print(f"  Effect size:      Cohen's d={cohens_d:.2f}, Mann-Whitney p={p_mw:.4f}")
    print(f"  False positive rate on stable communities: {fp_rate:.0%}")
    if advance_days:
        print(f"[Reddit+TBBT] Advance warning: median {np.median(advance_days):.0f} days "
              f"before intervention (N={len(advance_days)} communities)")
    print()
    print("NOTE: AUC test restricted to Reddit (true enforcement signal).")
    print("TBBT provides temporal validation only (score-based proxy).")
    print("See Critic 5 defence for cross-proxy consistency argument.")


if __name__ == "__main__":
    main()
