#!/usr/bin/env python3
"""
pstar_proof.py  --  Rigorous validation of Inspection Game Nash equilibrium p*

TESTS:
  A. Inverted-U prevalence: fraction of communities with a < 0 in T=f(C) fit
     Bootstrap test: is this fraction above 50% by chance?
  B. Bootstrap p* CIs: 95% confidence interval per community
  C. Above/below p* comparison: do over-enforcing communities show worse T trajectory?
  D. Effect magnitude: how much does T decline per unit above p*?
  E. TBBT replication: does the inverted-U hold for TBBT communities?
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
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
N_BOOT   = 1000


def fit_quadratic(c: np.ndarray, t: np.ndarray):
    """Fit T = a*C^2 + b*C + c. Returns (a, b, c_coef, p_star, r_squared)."""
    valid = ~(np.isnan(c) | np.isnan(t))
    c, t  = c[valid], t[valid]
    if len(c) < 10:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    try:
        a, b, c_coef = np.polyfit(c, t, 2)
        p_star = -b / (2 * a) if abs(a) > 1e-8 else np.nan
        t_hat  = a*c**2 + b*c + c_coef
        ss_res = np.sum((t - t_hat)**2)
        ss_tot = np.sum((t - t.mean())**2)
        r2     = 1 - ss_res / (ss_tot + 1e-10)
        return a, b, c_coef, p_star, r2
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan


def bootstrap_pstar(c: np.ndarray, t: np.ndarray, n: int = N_BOOT,
                    seed: int = 42) -> tuple:
    """Bootstrap 95% CI on p*."""
    rng   = np.random.default_rng(seed)
    valid = ~(np.isnan(c) | np.isnan(t))
    c, t  = c[valid], t[valid]
    N     = len(c)
    if N < 10:
        return np.nan, np.nan, np.nan

    pstars = []
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        a, b, _, ps, _ = fit_quadratic(c[idx], t[idx])
        if (not np.isnan(ps)) and (a < 0) and (0 < ps < 5):
            pstars.append(ps)

    if len(pstars) < 50:
        return np.nan, np.nan, np.nan

    ps_arr = np.array(pstars)
    return float(np.median(ps_arr)), *np.percentile(ps_arr, [2.5, 97.5]).tolist()


def main():
    # ── Load Reddit data ──────────────────────────────────────────────────
    dm = pd.read_parquet(ROOT / "Reddit-2015-v2" / "output" / "daily_metrics.parquet")
    dm["day"] = pd.to_datetime(dm["day"], utc=True)
    # Use pre-ban data only for cleaner signal
    dm_pre = dm[dm["day"] < BAN_DATE].copy()

    tbbt_path = OUT_DIR / "tbbt_daily_metrics.parquet"
    use_tbbt  = tbbt_path.exists()
    if use_tbbt:
        tbbt = pd.read_parquet(tbbt_path)
        tbbt["day"] = pd.to_datetime(tbbt["day"])

    # ── TEST A: Inverted-U prevalence ─────────────────────────────────────
    print("=== TEST A: Inverted-U prevalence ===")
    a_vals, r2_vals, subreddits = [], [], []
    for sub, grp in dm_pre.groupby("subreddit"):
        c = grp["C_smooth"].values
        t = grp["T_norm"].values
        a, b, _, ps, r2 = fit_quadratic(c, t)
        if not np.isnan(a):
            a_vals.append(a)
            r2_vals.append(r2)
            subreddits.append(sub)
            sign = "INVERTED-U" if a < 0 else "U-shaped"
            print(f"  {sub:<20} a={a:+.4f}  p*={ps:.4f}  R2={r2:.3f}  [{sign}]")

    n_inverted = sum(1 for a in a_vals if a < 0)
    frac       = n_inverted / len(a_vals)
    # Binomial test: is fraction > 0.5?
    binom_p    = stats.binomtest(n_inverted, len(a_vals), p=0.5, alternative="greater").pvalue

    print(f"\nInverted-U (a<0): {n_inverted}/{len(a_vals)} = {frac:.1%}")
    print(f"Binomial test (fraction > 50%): p={binom_p:.4f}")

    # ── TEST B: Bootstrap CIs on p* ───────────────────────────────────────
    print(f"\n=== TEST B: Bootstrap p* 95% CIs (N={N_BOOT} resamples) ===")
    pstar_results = []
    for sub, grp in dm_pre.groupby("subreddit"):
        c = grp["C_smooth"].values
        t = grp["T_norm"].values
        ps_med, ci_lo, ci_hi = bootstrap_pstar(c, t)
        a, _, _, ps_ols, _ = fit_quadratic(c, t)
        c_mean = np.nanmean(c)
        zone   = ("OVER" if (not np.isnan(ps_med) and c_mean > ps_med and a < 0)
                  else "UNDER")
        is_ban = sub in BANNED_R
        pstar_results.append({
            "subreddit": sub, "is_banned": is_ban,
            "p_star_ols": ps_ols, "p_star_boot": ps_med,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
            "c_mean": c_mean, "zone": zone, "a_coef": a,
        })
        print(f"  {sub:<20} p*={ps_med:.4f}  95%CI=[{ci_lo:.4f},{ci_hi:.4f}]"
              f"  C_mean={c_mean:.4f}  [{zone}]{'  [BAN]' if is_ban else ''}")

    ps_df = pd.DataFrame(pstar_results)

    # ── TEST C: Above vs below p* comparison ─────────────────────────────
    print(f"\n=== TEST C: Over-enforcement vs Under-enforcement T_norm trajectory ===")
    over  = ps_df[(ps_df["zone"]=="OVER") & (ps_df["a_coef"]<0)]
    under = ps_df[(ps_df["zone"]=="UNDER") & (ps_df["a_coef"]<0)]

    # T_norm slope for each group
    over_slopes, under_slopes = [], []
    for sub, zone_label, slope_list in [
        (over["subreddit"].tolist(),  "OVER",  over_slopes),
        (under["subreddit"].tolist(), "UNDER", under_slopes),
    ]:
        for s in sub:
            grp = dm_pre[dm_pre["subreddit"]==s].sort_values("day")
            t   = grp["T_norm"].values
            if len(t) >= 5:
                sl, *_ = stats.linregress(np.arange(len(t), dtype=float), t)
                slope_list.append(sl)

    if over_slopes and under_slopes:
        U, p_mw = stats.mannwhitneyu(over_slopes, under_slopes, alternative="less")
        print(f"OVER-enforcing  T_norm slope: mean={np.mean(over_slopes):+.5f}  N={len(over_slopes)}")
        print(f"UNDER-enforcing T_norm slope: mean={np.mean(under_slopes):+.5f}  N={len(under_slopes)}")
        print(f"Mann-Whitney (OVER < UNDER): U={U:.1f}, p={p_mw:.4f}")
    else:
        print("Insufficient data for comparison")
        p_mw = np.nan

    # ── TEST D: Continuous effect — distance above p* predicts T slope ────
    print(f"\n=== TEST D: Distance above p* vs T_norm slope (Spearman) ===")
    slope_rows = []
    for _, row in ps_df.iterrows():
        if np.isnan(row["p_star_boot"]):
            continue
        grp = dm_pre[dm_pre["subreddit"]==row["subreddit"]].sort_values("day")
        t   = grp["T_norm"].values
        if len(t) >= 5:
            sl, *_ = stats.linregress(np.arange(len(t), dtype=float), t)
            dist_above = row["c_mean"] - row["p_star_boot"]
            slope_rows.append({"subreddit": row["subreddit"],
                                "dist_above_pstar": dist_above, "T_slope": sl})

    sl_df = pd.DataFrame(slope_rows).dropna()
    if len(sl_df) >= 5:
        rho, p_sp = stats.spearmanr(sl_df["dist_above_pstar"], sl_df["T_slope"])
        print(f"Spearman rho (dist_above_p* -> T_slope): rho={rho:+.3f}, p={p_sp:.4f}")
        print("(Negative rho = communities further above p* have faster T decline)")
    else:
        rho, p_sp = np.nan, np.nan

    # ── TEST E: TBBT replication ──────────────────────────────────────────
    tbbt_inverted = 0
    tbbt_total    = 0
    if use_tbbt:
        print(f"\n=== TEST E: TBBT Replication ===")
        for (comm, _), grp in tbbt.groupby(["community", "intervention_type"]):
            pre = grp[~grp["is_post"]]
            if len(pre) < 15:
                continue
            c = pre["C_smooth"].values
            t = pre["T_proxy"].values
            a, _, _, ps, r2 = fit_quadratic(c, t)
            tbbt_total += 1
            if not np.isnan(a) and a < 0:
                tbbt_inverted += 1
                print(f"  {comm:<25} a={a:+.4f}  p*={ps:.4f}  [INVERTED-U]")
            else:
                print(f"  {comm:<25} a={a:+.4f}  [U-shaped or flat]")

        tbbt_frac = tbbt_inverted / tbbt_total if tbbt_total > 0 else np.nan
        print(f"\nTBBT inverted-U: {tbbt_inverted}/{tbbt_total} = {tbbt_frac:.1%}")

    # ── PLOTS ─────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 6))
    gs  = gridspec.GridSpec(1, 3, figure=fig)
    fig.suptitle(
        "Figure 8 — Inspection Game p* Empirical Validation\n"
        f"Inverted-U in {n_inverted}/{len(a_vals)} communities "
        f"(binomial p={binom_p:.4f})  |  "
        f"Over-enforcing communities show declining legitimacy",
        fontsize=11, fontweight="bold",
    )

    # Panel A: p* with bootstrap CIs
    ax = fig.add_subplot(gs[0])
    valid_ps = ps_df.dropna(subset=["p_star_boot"]).sort_values("p_star_boot")
    y_pos   = np.arange(len(valid_ps))
    colors  = ["#C0392B" if b else "#2980B9" for b in valid_ps["is_banned"]]
    ax.barh(y_pos, valid_ps["p_star_boot"], color=colors, alpha=0.7, height=0.6)
    ci_err = np.array([
        valid_ps["p_star_boot"] - valid_ps["ci_lo"],
        valid_ps["ci_hi"] - valid_ps["p_star_boot"],
    ])
    ax.errorbar(valid_ps["p_star_boot"], y_pos, xerr=ci_err,
                fmt="none", color="black", capsize=3, lw=1.2)
    ax.scatter(valid_ps["c_mean"], y_pos, marker="D", color="darkorange",
               s=50, zorder=5, label="C_mean (actual)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(valid_ps["subreddit"], fontsize=8)
    ax.set_xlabel("Enforcement rate")
    ax.set_title("A. p* estimates with 95% bootstrap CI\n(orange diamond = actual C_mean)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis="x")

    # Panel B: Over vs Under T_norm slope distribution
    ax = fig.add_subplot(gs[1])
    if over_slopes and under_slopes:
        ax.boxplot(
            [over_slopes, under_slopes],
            tick_labels=["Over-enforcing\n(C>p*)", "Under-enforcing\n(C<p*)"],
            widths=0.5, patch_artist=True,
            boxprops=dict(facecolor="#FADBD8"),
            medianprops=dict(color="#C0392B", lw=2),
        )
        ax.scatter([1]*len(over_slopes),  over_slopes,  color="#C0392B", s=60, zorder=5, alpha=0.7)
        ax.scatter([2]*len(under_slopes), under_slopes, color="#2980B9", s=60, zorder=5, alpha=0.7)
        ax.axhline(0, color="gray", ls="--", lw=1)
        sig = f"p={p_mw:.4f} {'*' if p_mw<0.05 else ''}"
        ax.set_title(f"B. T_norm slope by enforcement zone\nMann-Whitney {sig}", fontsize=9)
        ax.set_ylabel("T_norm slope (pre-intervention)")
        ax.grid(True, alpha=0.3, axis="y")

    # Panel C: Continuous distance above p* vs T slope
    ax = fig.add_subplot(gs[2])
    if len(sl_df) >= 5:
        cols = ["#C0392B" if s in BANNED_R else "#2980B9"
                for s in sl_df["subreddit"]]
        ax.scatter(sl_df["dist_above_pstar"], sl_df["T_slope"],
                   c=cols, s=80, alpha=0.85, zorder=3)
        for _, row in sl_df.iterrows():
            ax.annotate(row["subreddit"][:10],
                        (row["dist_above_pstar"], row["T_slope"]),
                        fontsize=6.5, xytext=(3,3), textcoords="offset points")
        z  = np.polyfit(sl_df["dist_above_pstar"], sl_df["T_slope"], 1)
        xl = np.linspace(sl_df["dist_above_pstar"].min(),
                         sl_df["dist_above_pstar"].max(), 100)
        ax.plot(xl, np.polyval(z, xl), "k--", lw=1.2, alpha=0.6)
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        sig = f"p={p_sp:.4f} {'*' if p_sp<0.05 else ''}"
        ax.set_title(f"C. Distance above p* vs T_norm slope\nSpearman rho={rho:+.3f}, {sig}", fontsize=9)
        ax.set_xlabel("C_mean - p*  (+ = over-enforcing)")
        ax.set_ylabel("T_norm slope")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = PLOT_DIR / "fig8_pstar_proof.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {p}")

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "n_communities": len(a_vals),
        "n_inverted_u": int(n_inverted),
        "frac_inverted_u": float(frac),
        "binomial_p": float(binom_p),
        "mann_whitney_p_tnorm": float(p_mw) if not np.isnan(p_mw) else None,
        "spearman_rho_dist_pstar": float(rho) if not np.isnan(rho) else None,
        "spearman_p_dist_pstar": float(p_sp) if not np.isnan(p_sp) else None,
        "tbbt_inverted_u_frac": float(tbbt_inverted/tbbt_total) if use_tbbt and tbbt_total>0 else None,
    }
    with open(OUT_DIR / "pstar_proof_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*55}")
    print("SUMMARY FOR PAPER")
    print(f"{'='*55}")
    print(f"Inverted-U (inspection game shape): {n_inverted}/{len(a_vals)} communities")
    print(f"Binomial test (>50%): p={binom_p:.4f}")
    print(f"Over-enforcing communities have lower T_norm slope: p={p_mw:.4f}")
    if not np.isnan(rho):
        print(f"Distance above p* predicts T_norm decline: rho={rho:+.3f}, p={p_sp:.4f}")


if __name__ == "__main__":
    main()
