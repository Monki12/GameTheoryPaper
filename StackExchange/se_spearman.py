#!/usr/bin/env python3
"""
se_spearman.py — Spearman rank tests for SE 2019 Monica cohort

No ODE calibration needed. Uses empirically validated signals:
  - Fragility X = pre-intervention enforcement slope (was enforcement declining?)
  - Outcome   Y = post-intervention enforcement slope (did enforcement worsen?)

Matches the Reddit p=0.033 result which used enforcement SLOPE, not C/g* level.

Three tests run:
  Test A: C_pre_mean (level) -> post_slope
  Test B: C_pre_slope (declining enforcement = backfire territory) -> post_slope
  Test C: delta_C (post_mean - pre_mean): governance shock effect size

Usage:
    python StackExchange/se_spearman.py \
        --data_dir StackExchange/output \
        --out_dir  StackExchange/output
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INTERVENTION_DATE = pd.Timestamp("2019-09-27")
PRE_SLOPE_DAYS  = 30   # window for pre-intervention slope
POST_SLOPE_DAYS = 30   # window for post-intervention slope
N_BOOTSTRAP     = 1000

# High-moderation group (expected to show backfire)
HIGH_MOD = {
    "meta.stackoverflow.com",
    "travel.stackexchange.com",
    "workplace.stackexchange.com",
    "interpersonal.stackexchange.com",
    "christianity.stackexchange.com",
    "politics.stackexchange.com",
    "photo.stackexchange.com",
}


def ols_slope(series: np.ndarray) -> tuple[float, float]:
    """OLS slope and p-value for a 1D time series."""
    if len(series) < 5 or np.all(series == series[0]):
        return np.nan, np.nan
    t = np.arange(len(series), dtype=float)
    slope, _, _, p, _ = stats.linregress(t, series)
    return float(slope), float(p)


def spearman_with_ci(x, y, n_boot=N_BOOTSTRAP, seed=0):
    """Spearman rho, p-value, bootstrap 95% CI."""
    valid = ~(np.isnan(x) | np.isnan(y))
    x, y = x[valid], y[valid]
    N = len(x)
    if N < 5:
        return np.nan, np.nan, np.nan, np.nan, N

    rho, p = stats.spearmanr(x, y)

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        if len(np.unique(idx)) > 1:
            r_b, _ = stats.spearmanr(x[idx], y[idx])
            boot.append(r_b)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    return float(rho), float(p), float(ci_lo), float(ci_hi), N


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="StackExchange/output")
    parser.add_argument("--out_dir",  default="StackExchange/output")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    metrics = data_dir / "se_daily_metrics.parquet"
    if not metrics.exists():
        print(f"ERROR: {metrics} not found. Run se_parser.py first.")
        sys.exit(1)

    daily = pd.read_parquet(metrics)
    daily["day"] = pd.to_datetime(daily["day"])
    sites = sorted(daily["site"].unique())
    print(f"Sites: {len(sites)}   Intervention: {INTERVENTION_DATE.date()} (Monica removal)\n")

    # ── Compute per-site metrics ───────────────────────────────────────────────
    rows = []
    for site in sites:
        sd = daily[daily["site"] == site].sort_values("day").reset_index(drop=True)

        pre  = sd[sd["day"] < INTERVENTION_DATE]
        post = sd[sd["day"] >= INTERVENTION_DATE]

        # Pre-intervention: last PRE_SLOPE_DAYS
        pre_window = pre.tail(PRE_SLOPE_DAYS)
        # Post-intervention: first POST_SLOPE_DAYS
        post_window = post.head(POST_SLOPE_DAYS)

        if len(pre_window) < 10 or len(post_window) < 10:
            print(f"  [SKIP] {site} — insufficient window data")
            continue

        c_pre_mean  = float(pre["C_smooth"].mean())
        c_post_mean = float(post["C_smooth"].mean())
        delta_C     = c_post_mean - c_pre_mean

        pre_slope, pre_slope_p   = ols_slope(pre_window["C_smooth"].values)
        post_slope, post_slope_p = ols_slope(post_window["C_smooth"].values)

        # Normalised pre-enforcement (for Tier 2 analogue)
        pre_q_mean = float(pre["n_questions"].mean())
        post_q_mean= float(post["n_questions"].mean())
        volume_ratio = post_q_mean / max(pre_q_mean, 1)   # participation change

        rows.append({
            "site":          site,
            "high_mod":      site in HIGH_MOD,
            "c_pre_mean":    c_pre_mean,
            "c_post_mean":   c_post_mean,
            "delta_C":       delta_C,
            "pre_slope":     pre_slope,
            "pre_slope_p":   pre_slope_p,
            "post_slope":    post_slope,
            "post_slope_p":  post_slope_p,
            "volume_ratio":  volume_ratio,
            "pre_q_mean":    pre_q_mean,
        })
        print(f"  {site:<42} C_pre={c_pre_mean:.3f}  pre_slope={pre_slope:+.5f}  "
              f"post_slope={post_slope:+.5f}  delta={delta_C:+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "se_site_metrics.csv", index=False)
    print(f"\nSaved site metrics to {out_dir / 'se_site_metrics.csv'}\n")

    # ── Three Spearman tests ──────────────────────────────────────────────────
    tests = {
        "A_level_vs_postslope": {
            "x_col": "c_pre_mean",
            "y_col": "post_slope",
            "label": "Test A: C_pre (level) -> post-intervention slope",
            "x_label": "Pre-intervention enforcement level (C_pre mean)",
        },
        "B_preslope_vs_postslope": {
            "x_col": "pre_slope",
            "y_col": "post_slope",
            "label": "Test B: Pre-slope -> post-intervention slope",
            "x_label": "Pre-intervention enforcement slope (30-day OLS)",
        },
        "C_level_vs_deltaC": {
            "x_col": "c_pre_mean",
            "y_col": "delta_C",
            "label": "Test C: C_pre (level) -> delta_C (post - pre mean)",
            "x_label": "Pre-intervention enforcement level (C_pre mean)",
        },
    }

    results = {}
    print("=" * 65)
    print("SPEARMAN RANK TESTS — SE 2019 Monica Cohort")
    print("=" * 65)

    for test_id, cfg in tests.items():
        x = df[cfg["x_col"]].values
        y = df[cfg["y_col"]].values
        rho, p, ci_lo, ci_hi, N = spearman_with_ci(x, y)
        sig = ("***" if p < 0.001 else "**" if p < 0.01 else
               "*" if p < 0.05 else "~" if p < 0.10 else "ns")
        print(f"\n{cfg['label']}")
        print(f"  N={N}  rho={rho:+.4f}  p={p:.4f} {sig}  95%CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
        results[test_id] = {
            "label": cfg["label"], "N": N,
            "rho": rho, "p": p, "ci_lo": ci_lo, "ci_hi": ci_hi,
        }

    # Mann-Whitney: high-mod vs low-mod post slopes
    hi  = df[df["high_mod"]]["post_slope"].dropna().values
    lo  = df[~df["high_mod"]]["post_slope"].dropna().values
    if len(hi) >= 2 and len(lo) >= 2:
        U, p_mw = stats.mannwhitneyu(hi, lo, alternative="two-sided")
        print(f"\nMann-Whitney (high-mod vs low-mod post_slope):")
        print(f"  N_high={len(hi)}, N_low={len(lo)}")
        print(f"  high mean={hi.mean():+.5f}, low mean={lo.mean():+.5f}")
        print(f"  U={U:.0f}, p={p_mw:.4f}")
        results["mann_whitney_groups"] = {
            "N_high": int(len(hi)), "N_low": int(len(lo)),
            "mean_high": float(hi.mean()), "mean_low": float(lo.mean()),
            "U": float(U), "p": float(p_mw),
        }

    # ── Plots ─────────────────────────────────────────────────────────────────
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("SE 2019 Monica Cohort — Enforcement Dynamics", fontsize=13)

    for ax, (test_id, cfg) in zip(axes, tests.items()):
        x = df[cfg["x_col"]].values
        y = df[cfg["y_col"]].values
        r = results[test_id]

        colors = ["#C0392B" if h else "#2980B9" for h in df["high_mod"]]
        ax.scatter(x, y, c=colors, s=70, alpha=0.85, zorder=3)

        # Labels
        for _, row in df.iterrows():
            short = row["site"].replace(".stackexchange.com", "").replace(".stackoverflow.com", "")
            ax.annotate(short, (row[cfg["x_col"]], row[cfg["y_col"]]),
                        fontsize=6.5, ha="left", va="bottom",
                        xytext=(3, 3), textcoords="offset points")

        # Trend line
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() > 2:
            z = np.polyfit(x[valid], y[valid], 1)
            xl = np.linspace(x[valid].min(), x[valid].max(), 100)
            ax.plot(xl, np.polyval(z, xl), "k--", lw=1.2, alpha=0.5)

        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.set_xlabel(cfg["x_label"], fontsize=9)
        ax.set_ylabel("Post-intervention enforcement slope", fontsize=9)
        sig_str = ("p<0.001***" if r["p"] < 0.001 else f"p={r['p']:.3f}")
        ax.set_title(f"ρ={r['rho']:+.3f}, {sig_str}, N={r['N']}", fontsize=10)
        ax.grid(True, alpha=0.3)

    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#C0392B", markersize=8, label="High-mod"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2980B9", markersize=8, label="Low-mod"),
    ]
    axes[0].legend(handles=handles, fontsize=8)

    plt.tight_layout()
    plot_path = plots_dir / "se_spearman_scatter.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved scatter plot to {plot_path}")

    # ── Pre/post enforcement bar chart ────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    x_pos = np.arange(len(df))
    width = 0.35
    bars_pre  = ax2.bar(x_pos - width/2, df["c_pre_mean"],  width, label="Pre-intervention",  color="#3498DB", alpha=0.85)
    bars_post = ax2.bar(x_pos + width/2, df["c_post_mean"], width, label="Post-intervention", color="#E74C3C", alpha=0.85)
    ax2.axvline(6.5, color="black", lw=0.8, ls="--", alpha=0.4)
    ax2.text(6.6, ax2.get_ylim()[1] * 0.95, "← high mod | low mod →", fontsize=8, color="gray")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        [s.replace(".stackexchange.com", "").replace(".stackoverflow.com", "") for s in df["site"]],
        rotation=45, ha="right", fontsize=8,
    )
    ax2.set_ylabel("Mean enforcement rate C̄")
    ax2.set_title("Pre vs Post Monica (Sep 27, 2019) Enforcement Rate by Site")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    bar_path = plots_dir / "se_pre_post_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved bar chart to {bar_path}")

    # ── Save JSON results ─────────────────────────────────────────────────────
    results["cohort"]             = "SE_2019_Monica"
    results["intervention_date"]  = str(INTERVENTION_DATE.date())
    results["n_sites"]            = len(df)
    results["site_data"]          = df.to_dict(orient="records")

    json_path = out_dir / "se_spearman_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved results to {json_path}")

    print("\n" + "=" * 65)
    print("INTERPRETATION")
    print("=" * 65)
    rho_a = results["A_level_vs_postslope"]["rho"]
    p_a   = results["A_level_vs_postslope"]["p"]
    rho_b = results["B_preslope_vs_postslope"]["rho"]
    p_b   = results["B_preslope_vs_postslope"]["p"]
    print(f"Test A (level):  rho={rho_a:+.3f}, p={p_a:.4f}")
    print(f"Test B (slope):  rho={rho_b:+.3f}, p={p_b:.4f}")
    if p_b < 0.05:
        print("=> Pre-enforcement slope predicts post-intervention trajectory (SIGNIFICANT)")
        print("   Consistent with Reddit p=0.033 result — enforcement slope is the key signal")
    elif p_b < 0.10:
        print("=> Marginal (p<0.10) — directionally consistent with Reddit finding")
    else:
        print("=> Not significant at p<0.05 in this cohort")
    print()
    print("Paper framing: Monica intervention created a natural experiment testing")
    print("whether communities under pre-existing enforcement stress responded")
    print("differently to a top-down governance shock than stable communities.")


if __name__ == "__main__":
    main()
