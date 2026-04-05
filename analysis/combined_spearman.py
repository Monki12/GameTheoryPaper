#!/usr/bin/env python3
"""
combined_spearman.py  --  Cross-platform Spearman test

DESIGN:
  Prediction: communities with more negative pre-intervention GMI (accelerating
  governance decay) require more severe interventions.

  X = GMI_pre (mean GMI over last 14 days before intervention)
  Y = intervention_severity (ordinal: 0=stable/control, 1=mild, 2=quarantine, 3=ban)

  Data:
    Reddit 2015: 2 banned (Y=3) + 14 stable controls (Y=0) = 16 points
    TBBT: 25 interventions (ban=3, quarantine=2, migration/post_removal=1) = 25 points

  Combined N=41, Spearman rho and p-value.
  Bootstrap 95% CI on rho.
  Subgroup: Kruskal-Wallis GMI_pre across intervention types.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT     = Path(__file__).parent.parent
OUT_DIR  = ROOT / "analysis" / "output"
PLOT_DIR = ROOT / "analysis" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BAN_DATE = pd.Timestamp("2015-06-10", tz="UTC")
BANNED_R = {"CoonTown", "fatpeoplehate"}
GMI_WIN  = 7

SEVERITY = {"ban": 3, "quarantine": 2, "post_removal": 1, "migration": 1, "stable": 0}


def compute_gmi(c: np.ndarray, window: int = GMI_WIN) -> np.ndarray:
    n   = len(c)
    out = np.full(n, np.nan)
    for i in range(2 * window, n):
        y_s = np.nan_to_num(c[i-window:i],   nan=0.0)
        y_b = np.nan_to_num(c[i-2*window:i-window], nan=0.0)
        slope, *_ = stats.linregress(np.arange(window, dtype=float), y_s)
        out[i] = slope / (np.mean(y_b) + 1e-6)
    return out


def main():
    # ── Load Reddit 2015 ─────────────────────────────────────────────────
    reddit_path = ROOT / "Reddit-2015-v2" / "output" / "daily_metrics.parquet"
    dm = pd.read_parquet(reddit_path)
    dm["day"] = pd.to_datetime(dm["day"], utc=True)

    reddit_rows = []
    for sub, grp in dm.groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        g   = compute_gmi(c)
        rel = (grp["day"] - BAN_DATE).dt.days.values
        mask = (rel >= -14) & (rel < 0)
        gmi_pre = np.nanmean(g[mask]) if mask.any() else np.nan
        sev = SEVERITY["ban"] if sub in BANNED_R else SEVERITY["stable"]
        reddit_rows.append({
            "community": sub,
            "cohort": "Reddit2015",
            "intervention_type": "ban" if sub in BANNED_R else "stable",
            "severity": sev,
            "gmi_pre": gmi_pre,
        })

    reddit_df = pd.DataFrame(reddit_rows)
    print(f"Reddit 2015: {len(reddit_df)} communities "
          f"({(reddit_df['severity']>0).sum()} treated)")

    # ── Load TBBT ─────────────────────────────────────────────────────────
    tbbt_path = OUT_DIR / "tbbt_daily_metrics.parquet"
    tbbt = pd.read_parquet(tbbt_path)
    tbbt["day"] = pd.to_datetime(tbbt["day"])

    tbbt_rows = []
    for (comm, itype), grp in tbbt.groupby(["community", "intervention_type"]):
        pre  = grp[~grp["is_post"]]
        g    = pre["GMI"].dropna().values
        last = g[-14:] if len(g) >= 14 else g
        gmi_pre = float(np.nanmean(last)) if len(last) > 0 else np.nan
        tbbt_rows.append({
            "community": comm,
            "cohort": "TBBT",
            "intervention_type": itype,
            "severity": SEVERITY.get(itype, 1),
            "gmi_pre": gmi_pre,
        })

    tbbt_df = pd.DataFrame(tbbt_rows)
    print(f"TBBT:        {len(tbbt_df)} interventions")

    # ── Combine ──────────────────────────────────────────────────────────
    combined = pd.concat([reddit_df, tbbt_df], ignore_index=True).dropna(subset=["gmi_pre"])
    print(f"Combined:    {len(combined)} data points")
    print(f"  Severity distribution: {combined['severity'].value_counts().sort_index().to_dict()}")

    # ── TEST A: Reddit 2015 only (baseline) ──────────────────────────────
    r15 = reddit_df.dropna(subset=["gmi_pre"])
    rho_a, p_a = stats.spearmanr(r15["gmi_pre"], r15["severity"])
    print(f"\n=== TEST A: Spearman (Reddit 2015 only, N={len(r15)}) ===")
    print(f"  rho = {rho_a:+.4f},  p = {p_a:.4f}  {'*' if p_a < 0.05 else ''}")
    print(f"  Interpretation: {'lower GMI -> higher severity intervention' if rho_a < 0 else 'higher GMI -> higher severity'}")

    # ── TEST B: TBBT only ────────────────────────────────────────────────
    tb = tbbt_df.dropna(subset=["gmi_pre"])
    rho_b, p_b = stats.spearmanr(tb["gmi_pre"], tb["severity"])
    print(f"\n=== TEST B: Spearman (TBBT only, N={len(tb)}) ===")
    print(f"  rho = {rho_b:+.4f},  p = {p_b:.4f}  {'*' if p_b < 0.05 else ''}")

    # ── TEST C: Combined (primary result) ─────────────────────────────────
    rho_c, p_c = stats.spearmanr(combined["gmi_pre"], combined["severity"])
    print(f"\n=== TEST C: Spearman (Combined, N={len(combined)}) ===")
    print(f"  rho = {rho_c:+.4f},  p = {p_c:.4f}  {'*' if p_c < 0.05 else ''}")

    # Bootstrap 95% CI on rho_c
    rng = np.random.default_rng(42)
    boot_rhos = []
    x = combined["gmi_pre"].values
    y = combined["severity"].values
    for _ in range(1000):
        idx = rng.integers(0, len(x), len(x))
        try:
            rho_b_, _ = stats.spearmanr(x[idx], y[idx])
            boot_rhos.append(rho_b_)
        except Exception:
            pass
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
    print(f"  Bootstrap 95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]")

    # ── TEST D: Kruskal-Wallis across intervention types ─────────────────
    groups = [combined[combined["intervention_type"] == t]["gmi_pre"].values
              for t in ["ban", "quarantine", "post_removal", "migration", "stable"]
              if (combined["intervention_type"] == t).sum() >= 3]
    group_names = [t for t in ["ban", "quarantine", "post_removal", "migration", "stable"]
                   if (combined["intervention_type"] == t).sum() >= 3]

    if len(groups) >= 2:
        H, p_kw = stats.kruskal(*groups)
        print(f"\n=== TEST D: Kruskal-Wallis across intervention types ===")
        print(f"  H = {H:.3f},  p = {p_kw:.4f}  {'*' if p_kw < 0.05 else ''}")
        print(f"  Groups: {group_names}")
        for name, grp in zip(group_names, groups):
            print(f"    {name:<14}  median GMI_pre = {np.median(grp):+.5f}  (N={len(grp)})")

    # ── PLOT ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Figure 10 -- Cross-Platform Spearman: GMI vs Intervention Severity\n"
        f"Combined rho={rho_c:+.3f}, p={p_c:.4f}, N={len(combined)}",
        fontsize=11, fontweight="bold",
    )

    colors = {"stable": "#95A5A6", "migration": "#F39C12",
              "post_removal": "#27AE60", "quarantine": "#2980B9", "ban": "#C0392B"}
    markers = {"Reddit2015": "o", "TBBT": "^"}

    ax = axes[0]
    for (coh, itype), sub_df in combined.groupby(["cohort", "intervention_type"]):
        c = colors.get(itype, "#7F8C8D")
        m = markers.get(coh, "s")
        jitter = (np.random.default_rng(hash(coh+itype) % 2**31).random(len(sub_df)) - 0.5) * 0.15
        ax.scatter(sub_df["gmi_pre"], sub_df["severity"] + jitter,
                   color=c, marker=m, s=70, alpha=0.8, label=f"{coh}/{itype}")

    ax.set_xlabel("GMI pre-intervention (mean last 14 days)")
    ax.set_ylabel("Intervention severity (0=stable, 1=mild, 2=quarantine, 3=ban)")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["Stable\n(0)", "Mild\n(1)", "Quarantine\n(2)", "Ban\n(3)"])
    ax.set_title(f"A. Combined Scatter\nrho={rho_c:+.3f}, p={p_c:.4f}", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.axvline(0, color="gray", ls="--", lw=1, alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Panel B: GMI distribution by severity group
    ax = axes[1]
    positions = sorted(combined["severity"].unique())
    data_by_sev = [combined[combined["severity"]==s]["gmi_pre"].values for s in positions]
    labels_sev  = [f"sev={s}" for s in positions]
    bp = ax.boxplot(data_by_sev, positions=positions, widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", lw=2))
    for patch, sev in zip(bp["boxes"], positions):
        col_map = {0: "#95A5A6", 1: "#F39C12", 2: "#2980B9", 3: "#C0392B"}
        patch.set_facecolor(col_map.get(sev, "#BDC3C7"))

    ax.set_xlabel("Intervention severity")
    ax.set_ylabel("GMI_pre")
    ax.set_xticks(positions)
    ax.set_xticklabels(["Stable\n(0)", "Mild\n(1)", "Quarantine\n(2)", "Ban\n(3)"])
    ax.axhline(0, color="gray", ls="--", lw=1, alpha=0.5)
    kw_title = f"K-W p={p_kw:.4f}" if len(groups) >= 2 else ""
    ax.set_title(f"B. GMI by Severity Group\n{kw_title}", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    p_path = PLOT_DIR / "fig10_combined_spearman.png"
    plt.savefig(p_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {p_path}")

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "n_combined": len(combined),
        "n_reddit": len(r15),
        "n_tbbt": len(tb),
        "spearman_reddit_rho": float(rho_a),
        "spearman_reddit_p": float(p_a),
        "spearman_tbbt_rho": float(rho_b),
        "spearman_tbbt_p": float(p_b),
        "spearman_combined_rho": float(rho_c),
        "spearman_combined_p": float(p_c),
        "bootstrap_95ci_lo": float(ci_lo),
        "bootstrap_95ci_hi": float(ci_hi),
        "kruskal_wallis_H": float(H) if len(groups) >= 2 else None,
        "kruskal_wallis_p": float(p_kw) if len(groups) >= 2 else None,
        "significant": bool(p_c < 0.05),
    }
    with open(OUT_DIR / "combined_spearman_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'combined_spearman_results.json'}")

    print(f"\n{'='*60}")
    print("SUMMARY FOR PAPER")
    print(f"{'='*60}")
    print(f"Cross-platform Spearman (N={len(combined)} communities + interventions):")
    print(f"  rho = {rho_c:+.4f}  (negative = lower GMI -> more severe intervention)")
    print(f"  p   = {p_c:.4f}  {'(SIGNIFICANT *)' if p_c < 0.05 else '(marginal ~)' if p_c < 0.10 else '(ns)'}")
    print(f"  95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print()
    print("Reddit 2015 alone:  rho={:+.4f}, p={:.4f}".format(rho_a, p_a))
    print("TBBT alone:         rho={:+.4f}, p={:.4f}".format(rho_b, p_b))


if __name__ == "__main__":
    main()
