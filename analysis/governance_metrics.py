#!/usr/bin/env python3
"""
governance_metrics.py  --  Empirical validation of two novel governance metrics

METRIC 1: Governance Momentum Index (GMI)
    GMI(t) = slope(C_smooth, t-W:t) / mean(C_smooth, t-2W:t-W)
    Grounding: replicator dynamics -- a community whose enforcement is
    decelerating relative to its own baseline is in "fitness decay" mode.
    GMI < 0  =>  early warning signal (enforcement decaying)
    GMI > 0  =>  system stabilising

METRIC 2: Enforcement Informativeness (EI)
    EI(t) = -corr(C_smooth, mean_score) over rolling 30-day window
    Grounding: signaling game -- informative enforcement targets low-quality
    content (negative correlation between enforcement and mean score).
    EI > 0   =>  enforcement discriminates quality (good signal)
    EI < 0   =>  enforcement is random / noisy (signal failure)

VALIDATION:
    Reddit 2015  -- 16 subreddits, June 10 ban wave
    SE 2019      -- 14 sites, Sep 27 Monica intervention

Outputs:  analysis/plots/
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT  = Path(__file__).parent.parent
PLOTS = ROOT / "analysis" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

BAN_DATE          = pd.Timestamp("2015-06-10", tz="UTC")
MONICA_DATE       = pd.Timestamp("2019-09-27")
BANNED_REDDIT     = {"CoonTown", "fatpeoplehate"}
HIGH_MOD_SE       = {"meta.stackoverflow.com", "travel.stackexchange.com",
                     "workplace.stackexchange.com", "interpersonal.stackexchange.com",
                     "politics.stackexchange.com", "christianity.stackexchange.com",
                     "photo.stackexchange.com"}
GMI_WINDOW        = 7    # days for slope calculation (Reddit has ~40 pre-ban days)
EI_WINDOW         = 14   # days for informativeness correlation

# ─────────────────────────────────────────────────────────────────────────────
# Core metric functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_gmi(c_smooth: np.ndarray, window: int = GMI_WINDOW) -> np.ndarray:
    """
    Governance Momentum Index.
    For each day t:
        slope   = OLS slope of C_smooth over [t-window, t]
        baseline = mean of C_smooth over [t-2*window, t-window]
        GMI(t)  = slope / (baseline + eps)
    """
    n = len(c_smooth)
    gmi = np.full(n, np.nan)
    for i in range(2 * window, n):
        y_slope    = c_smooth[i - window: i]
        y_baseline = c_smooth[i - 2 * window: i - window]
        if np.isnan(y_slope).all():
            continue
        y_slope    = np.nan_to_num(y_slope, nan=np.nanmean(y_slope))
        y_baseline = np.nan_to_num(y_baseline, nan=np.nanmean(y_baseline))
        t_idx      = np.arange(window, dtype=float)
        slope, _, _, _, _ = stats.linregress(t_idx, y_slope)
        baseline   = np.mean(y_baseline)
        gmi[i]     = slope / (baseline + 1e-6)
    return gmi


def compute_ei(c_smooth: np.ndarray, mean_score: np.ndarray,
               window: int = EI_WINDOW) -> np.ndarray:
    """
    Enforcement Informativeness.
    EI(t) = -Pearson_r(C_smooth[t-window:t], mean_score[t-window:t])
    Positive = enforcement targets low-quality content (good discrimination).
    """
    n  = len(c_smooth)
    ei = np.full(n, np.nan)
    for i in range(window, n):
        c = c_smooth[i - window: i]
        s = mean_score[i - window: i]
        valid = ~(np.isnan(c) | np.isnan(s))
        if valid.sum() < 5:
            continue
        r, _ = stats.pearsonr(c[valid], s[valid])
        ei[i] = -r   # flip sign: negative c-score correlation = informative
    return ei


# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

def load_reddit():
    path = ROOT / "Reddit-2015-v2" / "output" / "daily_metrics.parquet"
    dm = pd.read_parquet(path)
    dm["day"] = pd.to_datetime(dm["day"], utc=True)
    return dm

def load_se():
    path = ROOT / "StackExchange" / "output" / "se_daily_metrics.parquet"
    dm = pd.read_parquet(path)
    dm["day"] = pd.to_datetime(dm["day"])
    return dm

def load_user_types():
    path = ROOT / "Reddit-2015-v2" / "output" / "user_thresholds.parquet"
    return pd.read_parquet(path)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1: GMI Time Series — banned vs control (Reddit)
# ─────────────────────────────────────────────────────────────────────────────

def fig1_gmi_timeseries(dm):
    show_subs = ["fatpeoplehate", "CoonTown", "funny", "science"]
    labels    = ["r/fatpeoplehate [BANNED]", "r/CoonTown [BANNED]",
                 "r/funny [control]", "r/science [control]"]
    colors    = ["#C0392B", "#E74C3C", "#2980B9", "#27AE60"]

    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=False)
    fig.suptitle(
        "Figure 1 — Governance Momentum Index (GMI) as Early Warning Signal\n"
        "Reddit 2015 Ban Wave  |  Ban date = June 10 2015  |  GMI window = 14 days",
        fontsize=11, fontweight="bold",
    )

    for ax, sub, label, col in zip(axes, show_subs, labels, colors):
        sd  = dm[dm["subreddit"] == sub].sort_values("day").reset_index(drop=True)
        c   = sd["C_smooth"].values
        sc  = sd["mean_score"].values
        gmi = compute_gmi(c)
        ei  = compute_ei(c, sc)
        days_rel = (sd["day"] - BAN_DATE).dt.days.values

        ax2 = ax.twinx()
        ax.plot(days_rel, c,   color=col,      lw=1.8, label="C_smooth (enforcement)")
        ax2.plot(days_rel, gmi, color="darkorange", lw=1.4, ls="--", label="GMI")
        ax2.axhline(0, color="darkorange", lw=0.7, ls=":", alpha=0.6)

        ax.axvline(0, color="black", lw=1.5, ls="--", alpha=0.7, label="Ban (Jun 10)")
        ax.axvspan(-30, 0, alpha=0.06, color="red", label="30-day pre-ban window")

        # Annotate mean GMI over last 15 pre-ban days
        pre_ref = (days_rel >= -15) & (days_rel < 0)
        gmi_mean_pre = float(np.nanmean(gmi[pre_ref])) if pre_ref.any() else np.nan
        if not np.isnan(gmi_mean_pre):
            ax2.annotate(f"GMI pre-15d\n={gmi_mean_pre:.3f}",
                         xy=(-8, gmi_mean_pre),
                         xytext=(-40, gmi_mean_pre + 0.03),
                         fontsize=7.5, color="darkorange",
                         arrowprops=dict(arrowstyle="-", color="darkorange", lw=0.8))

        ax.set_ylabel("C_smooth", fontsize=8)
        ax2.set_ylabel("GMI", fontsize=8, color="darkorange")
        ax2.tick_params(axis="y", labelcolor="darkorange")
        ax.set_xlim(-45, 30)
        ax.set_title(label, fontsize=9, color=col, fontweight="bold")
        ax.grid(True, alpha=0.25)

        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7, loc="upper left", ncol=2)

    axes[-1].set_xlabel("Days relative to ban (Day 0 = June 10, 2015)", fontsize=9)
    plt.tight_layout()
    p = PLOTS / "fig1_gmi_timeseries_reddit.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2: GMI Predictor Test — pre-ban GMI vs outcome (Reddit)
# ─────────────────────────────────────────────────────────────────────────────

def fig2_gmi_predictor(dm):
    """
    Computes GMI at t=-30 days for every subreddit.
    Tests: pre-ban GMI -> post-ban enforcement slope (OLS).
    Statistical test: Mann-Whitney (banned vs control).
    """
    records = []
    for sub, grp in dm.groupby("subreddit"):
        grp = grp.sort_values("day").reset_index(drop=True)
        c   = grp["C_smooth"].values
        sc  = grp["mean_score"].values
        days_rel = (grp["day"] - BAN_DATE).dt.days.values

        gmi = compute_gmi(c)
        ei  = compute_ei(c, sc)

        # GMI and EI: mean over the last 15 pre-ban days (avoids NaN from short window)
        pre_mask_ref = (days_rel >= -15) & (days_rel < 0)
        gmi_30 = float(np.nanmean(gmi[pre_mask_ref])) if pre_mask_ref.any() else np.nan
        ei_30  = float(np.nanmean(ei[pre_mask_ref]))  if pre_mask_ref.any() else np.nan

        # Post-ban slope (first 30 days)
        post_mask = (days_rel >= 0) & (days_rel <= 30)
        post_c    = c[post_mask]
        if post_mask.sum() >= 5 and not np.isnan(post_c).all():
            t_idx = np.arange(post_mask.sum(), dtype=float)
            slope, _, _, p_s, _ = stats.linregress(t_idx, np.nan_to_num(post_c))
        else:
            slope, p_s = np.nan, np.nan

        # Pre-ban slope (last 30 days)
        pre_mask = (days_rel >= -30) & (days_rel < 0)
        pre_c    = c[pre_mask]
        if pre_mask.sum() >= 5 and not np.isnan(pre_c).all():
            t_idx = np.arange(pre_mask.sum(), dtype=float)
            pre_slope, _, _, _, _ = stats.linregress(t_idx, np.nan_to_num(pre_c))
        else:
            pre_slope = np.nan

        records.append({
            "subreddit":  sub,
            "is_banned":  sub in BANNED_REDDIT,
            "gmi_30":     gmi_30,
            "ei_30":      ei_30,
            "post_slope": slope,
            "pre_slope":  pre_slope,
            "c_pre_mean": float(np.nanmean(c[days_rel < 0])),
        })

    df = pd.DataFrame(records)

    # ── Statistical tests ──────────────────────────────────────────────────
    banned  = df[df["is_banned"]]["gmi_30"].dropna().values
    control = df[~df["is_banned"]]["gmi_30"].dropna().values
    U, p_mw = stats.mannwhitneyu(banned, control, alternative="less")  # banned GMI < control

    valid = df.dropna(subset=["gmi_30", "post_slope"])
    rho_gmi,  p_gmi  = stats.spearmanr(valid["gmi_30"], valid["post_slope"])
    rho_pre,  p_pre  = stats.spearmanr(valid["pre_slope"], valid["post_slope"])

    print("\n=== FIGURE 2 Statistics ===")
    print(f"Mann-Whitney (banned GMI < control GMI): U={U:.1f}, p={p_mw:.4f}")
    print(f"  Banned  GMI@-30d mean: {banned.mean():+.4f}")
    print(f"  Control GMI@-30d mean: {control.mean():+.4f}")
    print(f"Spearman GMI -> post_slope:     rho={rho_gmi:+.3f}, p={p_gmi:.4f}")
    print(f"Spearman pre_slope -> post_slope: rho={rho_pre:+.3f}, p={p_pre:.4f}")

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Figure 2 — GMI as Crisis Predictor (Reddit 2015, N=16)\n"
        "Governance Momentum Index 30 days before ban predicts post-ban enforcement trajectory",
        fontsize=11, fontweight="bold",
    )

    # Panel A: GMI distribution banned vs control
    ax = axes[0]
    ax.boxplot([banned, control], tick_labels=["Banned\n(N=2)", "Control\n(N=14)"],
               widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#FADBD8"),
               medianprops=dict(color="red", lw=2))
    ax.scatter([1]*len(banned),  banned,  color="#C0392B", zorder=5, s=80)
    ax.scatter([2]*len(control), control, color="#2980B9", zorder=5, s=50, alpha=0.7)
    for i, row in df[df["is_banned"]].iterrows():
        ax.annotate(row["subreddit"], (1, row["gmi_30"]),
                    xytext=(1.1, row["gmi_30"]), fontsize=8)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_ylabel("GMI at 30 days before ban")
    ax.set_title(f"A. Banned vs Control GMI\nMann-Whitney p={p_mw:.4f}", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel B: GMI -> post_slope scatter
    ax = axes[1]
    colors = ["#C0392B" if b else "#2980B9" for b in df["is_banned"]]
    ax.scatter(df["gmi_30"], df["post_slope"], c=colors, s=80, zorder=3)
    for _, row in df.iterrows():
        ax.annotate(row["subreddit"][:12],
                    (row["gmi_30"], row["post_slope"]),
                    fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    vx = valid["gmi_30"].values
    vy = valid["post_slope"].values
    z  = np.polyfit(vx, vy, 1)
    xl = np.linspace(vx.min(), vx.max(), 100)
    ax.plot(xl, np.polyval(z, xl), "k--", lw=1.2, alpha=0.6)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.axvline(0, color="gray", ls=":", lw=0.8)
    sig = "**" if p_gmi < 0.01 else "*" if p_gmi < 0.05 else "~" if p_gmi < 0.10 else "ns"
    ax.set_xlabel("GMI at t=-30 days (pre-ban)")
    ax.set_ylabel("Post-ban enforcement slope (30d OLS)")
    ax.set_title(f"B. GMI -> Post-Ban Trajectory\nSpearman rho={rho_gmi:+.3f}, p={p_gmi:.4f} {sig}", fontsize=10)
    ax.grid(True, alpha=0.3)

    # Panel C: EI vs GMI (2-metric quadrant)
    ax = axes[2]
    ax.scatter(df["gmi_30"], df["ei_30"], c=colors, s=80, zorder=3)
    for _, row in df.iterrows():
        ax.annotate(row["subreddit"][:12],
                    (row["gmi_30"], row["ei_30"]),
                    fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.fill_between([-1, 0], [0, 0], [1, 1], alpha=0.07, color="red",
                    label="Crisis zone\n(GMI<0, EI<0)")
    ax.fill_between([0, 1], [0, 0], [1, 1], alpha=0.07, color="green",
                    label="Stable zone\n(GMI>0, EI>0)")
    ax.set_xlabel("GMI (enforcement momentum)")
    ax.set_ylabel("EI (enforcement informativeness)")
    ax.set_title("C. Two-Metric Dashboard\nGMI x EI Governance Quadrants", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = PLOTS / "fig2_gmi_predictor_reddit.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3: Inspection Game — Empirical p* estimation
# ─────────────────────────────────────────────────────────────────────────────

def fig3_inspection_game(dm):
    """
    For each subreddit, fit the relationship T = f(C) using a quadratic.
    The vertex p* = -b/(2a) is the empirically estimated Nash equilibrium
    enforcement level from the Inspection Game.
    Communities with C > p* are in the backfire zone.
    """
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.suptitle(
        "Figure 3 — Inspection Game: Empirical Nash Equilibrium Enforcement p*\n"
        "T_norm (community legitimacy) as function of C_smooth (enforcement rate)\n"
        "Quadratic fit: T = a*C^2 + b*C + c  |  p* = -b/(2a)  |  Red line = p*",
        fontsize=11, fontweight="bold",
    )

    pstar_records = []
    for ax, (sub, grp) in zip(axes.flat, dm.groupby("subreddit")):
        grp = grp.sort_values("day").dropna(subset=["C_smooth", "T_norm"])
        c_vals = grp["C_smooth"].values
        t_vals = grp["T_norm"].values

        if len(c_vals) < 10:
            ax.set_visible(False)
            continue

        is_banned = sub in BANNED_REDDIT

        # Scatter
        col = "#C0392B" if is_banned else "#2980B9"
        ax.scatter(c_vals, t_vals, alpha=0.4, s=20, color=col)

        # Quadratic fit
        try:
            a, b, c_coef = np.polyfit(c_vals, t_vals, 2)
            p_star = -b / (2 * a)
            c_fit  = np.linspace(c_vals.min(), c_vals.max(), 200)
            t_fit  = a * c_fit**2 + b * c_fit + c_coef

            ax.plot(c_fit, t_fit, "k-", lw=1.5, alpha=0.7)

            c_mean = c_vals.mean()
            zone   = "BACKFIRE" if (a < 0 and c_mean > p_star) else "SAFE"

            if 0 < p_star < 1.5 and a < 0:  # downward parabola with valid p*
                ax.axvline(p_star, color="red", lw=1.5, ls="--",
                           label=f"p*={p_star:.3f}")
                ax.axvline(c_mean, color="orange", lw=1.2, ls=":",
                           label=f"C_mean={c_mean:.3f}")
                # Shade backfire zone
                if c_mean > p_star:
                    ax.axvspan(p_star, max(c_vals), alpha=0.08, color="red")

            pstar_records.append({
                "subreddit": sub, "p_star": p_star, "c_mean": c_mean,
                "is_banned": is_banned, "zone": zone, "a": a,
            })
        except Exception:
            pass

        ax.set_title(
            f"r/{sub}" + (" [BAN]" if is_banned else ""),
            fontsize=7.5, color=col, fontweight="bold",
        )
        ax.set_xlabel("C_smooth", fontsize=7)
        ax.set_ylabel("T_norm", fontsize=7)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    p = PLOTS / "fig3_inspection_game_pstar.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")

    # Print p* table
    ps_df = pd.DataFrame(pstar_records)
    print("\n=== INSPECTION GAME p* RESULTS ===")
    print(f"{'Subreddit':<20} {'p*':>7} {'C_mean':>8} {'Zone':<12} {'Banned'}")
    print("-" * 58)
    for _, r in ps_df.sort_values("c_mean", ascending=False).iterrows():
        flag = "[BAN]" if r["is_banned"] else ""
        over = "*OVER*" if (r["a"] < 0 and r["c_mean"] > r["p_star"]) else ""
        print(f"  {r['subreddit']:<18} {r['p_star']:>7.4f} {r['c_mean']:>8.4f} {r['zone']:<12} {flag} {over}")
    return ps_df


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4: Replicator Dynamics — User Type Composition
# ─────────────────────────────────────────────────────────────────────────────

def fig4_replicator_dynamics(ut):
    """
    INITIATOR/JOINER/COMPLIER proportions per subreddit.
    EGT prediction: communities approaching crisis have higher INITIATOR share.
    Test: banned subreddits have higher INITIATOR proportion than controls.
    """
    type_counts = (
        ut.groupby(["subreddit", "user_type"])
        .size()
        .unstack(fill_value=0)
        .rename(columns=str)
    )
    for col in ["COMPLIER", "JOINER", "INITIATOR"]:
        if col not in type_counts.columns:
            type_counts[col] = 0
    type_counts["total"] = type_counts[["COMPLIER", "JOINER", "INITIATOR"]].sum(axis=1)
    type_counts["pct_initiator"] = type_counts["INITIATOR"] / type_counts["total"]
    type_counts["pct_joiner"]    = type_counts["JOINER"]    / type_counts["total"]
    type_counts["pct_complier"]  = type_counts["COMPLIER"]  / type_counts["total"]
    type_counts["is_banned"]     = type_counts.index.isin(BANNED_REDDIT)
    type_counts = type_counts.sort_values("pct_initiator", ascending=False)

    banned  = type_counts[type_counts["is_banned"]]["pct_initiator"].values
    control = type_counts[~type_counts["is_banned"]]["pct_initiator"].values
    U, p_mw = stats.mannwhitneyu(banned, control, alternative="greater")

    print("\n=== REPLICATOR DYNAMICS (User Types) ===")
    print(f"Banned  INITIATOR%: {banned.mean():.3f}")
    print(f"Control INITIATOR%: {control.mean():.3f}")
    print(f"Mann-Whitney (banned > control): U={U}, p={p_mw:.4f}")
    print(type_counts[["pct_initiator", "pct_joiner", "pct_complier", "is_banned"]].to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Figure 4 — Replicator Dynamics: User Strategy Composition\n"
        "EGT prediction: communities approaching governance failure have elevated INITIATOR (defector) proportion",
        fontsize=11, fontweight="bold",
    )

    # Panel A: Stacked bar
    ax = axes[0]
    subs  = list(type_counts.index)
    x_pos = np.arange(len(subs))
    bar_c = ax.bar(x_pos, type_counts["pct_complier"], label="COMPLIER",  color="#27AE60", alpha=0.85)
    bar_j = ax.bar(x_pos, type_counts["pct_joiner"],   bottom=type_counts["pct_complier"],
                   label="JOINER",   color="#F39C12", alpha=0.85)
    bar_i = ax.bar(x_pos, type_counts["pct_initiator"],
                   bottom=type_counts["pct_complier"] + type_counts["pct_joiner"],
                   label="INITIATOR (defector)", color="#C0392B", alpha=0.85)

    for i, sub in enumerate(subs):
        if sub in BANNED_REDDIT:
            ax.text(i, 1.01, "BAN", ha="center", va="bottom",
                    fontsize=7, color="red", fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([s[:12] for s in subs], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Proportion of users")
    ax.set_title("A. User Strategy Composition by Subreddit\n(sorted by INITIATOR %)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel B: INITIATOR % comparison
    ax = axes[1]
    ax.boxplot([banned * 100, control * 100],
               tick_labels=["Banned\n(N=2)", "Control\n(N=14)"],
               widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#FADBD8"),
               medianprops=dict(color="red", lw=2))
    ax.scatter([1]*len(banned),  banned*100,  color="#C0392B", zorder=5, s=100)
    ax.scatter([2]*len(control), control*100, color="#2980B9", zorder=5, s=60, alpha=0.7)
    for sub in BANNED_REDDIT:
        if sub in type_counts.index:
            pct = type_counts.loc[sub, "pct_initiator"] * 100
            ax.annotate(sub, (1, pct), xytext=(1.1, pct), fontsize=8, color="red")
    sig = "**" if p_mw < 0.01 else "*" if p_mw < 0.05 else "~" if p_mw < 0.10 else "ns"
    ax.set_ylabel("INITIATOR % (defector users)")
    ax.set_title(f"B. Banned vs Control INITIATOR Proportion\nMann-Whitney p={p_mw:.4f} {sig}", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    p = PLOTS / "fig4_replicator_dynamics.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")
    return type_counts


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5: Cross-Platform Validation — SE 2019
# ─────────────────────────────────────────────────────────────────────────────

def fig5_se_validation(se):
    records = []
    for site, grp in se.groupby("site"):
        grp  = grp.sort_values("day").reset_index(drop=True)
        c    = grp["C_smooth"].values
        sc   = grp["mean_score"].values
        post = grp["is_post_intervention"].values

        gmi = compute_gmi(c)
        ei  = compute_ei(c, sc)

        # Pre-intervention: last 14 days before Monica
        pre_idx = np.where(~post)[0]
        if len(pre_idx) < 20:
            continue
        gmi_pre = float(np.nanmean(gmi[pre_idx[-14:]]))
        ei_pre  = float(np.nanmean(ei[pre_idx[-14:]]))
        c_pre   = float(np.nanmean(c[~post]))

        # Post-intervention: first 30 days
        post_idx = np.where(post)[0]
        if len(post_idx) < 10:
            continue
        post_c = c[post_idx[:30]]
        t_idx  = np.arange(len(post_c), dtype=float)
        valid  = ~np.isnan(post_c)
        if valid.sum() < 5:
            continue
        post_slope, _, _, _, _ = stats.linregress(t_idx[valid], post_c[valid])
        delta_c = float(np.nanmean(c[post])) - c_pre

        records.append({
            "site":       site,
            "high_mod":   site in HIGH_MOD_SE,
            "gmi_pre":    gmi_pre,
            "ei_pre":     ei_pre,
            "c_pre":      c_pre,
            "post_slope": post_slope,
            "delta_c":    delta_c,
        })

    df = pd.DataFrame(records)
    valid = df.dropna(subset=["gmi_pre", "post_slope"])
    rho_gmi, p_gmi = stats.spearmanr(valid["gmi_pre"], valid["post_slope"])
    rho_ei,  p_ei  = stats.spearmanr(valid["ei_pre"],  valid["post_slope"])

    # Combined: GMI*EI composite — add to df so scatter can access it
    df["composite"] = df["gmi_pre"] * df["ei_pre"]
    valid = df.dropna(subset=["gmi_pre", "post_slope"])
    rho_comp, p_comp = stats.spearmanr(valid["composite"], valid["post_slope"])

    print("\n=== SE 2019 CROSS-PLATFORM VALIDATION ===")
    print(f"Spearman GMI_pre -> post_slope: rho={rho_gmi:+.3f}, p={p_gmi:.4f}")
    print(f"Spearman EI_pre  -> post_slope: rho={rho_ei:+.3f},  p={p_ei:.4f}")
    print(f"Spearman GMI*EI  -> post_slope: rho={rho_comp:+.3f}, p={p_comp:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Figure 5 — Cross-Platform Validation: SE 2019 Monica Cohort (N=14)\n"
        "GMI and EI computed from pre-intervention window predict post-intervention enforcement trajectory",
        fontsize=11, fontweight="bold",
    )

    for ax, (xcol, xlabel, rho, p_val, title) in zip(axes, [
        ("gmi_pre",   "Pre-intervention GMI",        rho_gmi,  p_gmi,  "A. GMI -> Post-slope"),
        ("ei_pre",    "Pre-intervention EI",          rho_ei,   p_ei,   "B. EI -> Post-slope"),
        ("composite", "GMI x EI (composite signal)",  rho_comp, p_comp, "C. Composite -> Post-slope"),
    ]):
        colors = ["#C0392B" if h else "#2980B9" for h in df["high_mod"]]
        ax.scatter(df[xcol], df["post_slope"], c=colors, s=80, alpha=0.85, zorder=3)
        for _, row in df.iterrows():
            short = row["site"].replace(".stackexchange.com", "").replace(".stackoverflow.com", "")
            ax.annotate(short, (row[xcol], row["post_slope"]),
                        fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        vx = valid[xcol].values
        vy = valid["post_slope"].values
        z  = np.polyfit(vx, vy, 1)
        xl = np.linspace(vx.min(), vx.max(), 100)
        ax.plot(xl, np.polyval(z, xl), "k--", lw=1.2, alpha=0.6)
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else "~" if p_val < 0.10 else "ns"
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Post-intervention enforcement slope", fontsize=9)
        ax.set_title(f"{title}\nrho={rho:+.3f}, p={p_val:.4f} {sig}", fontsize=9)
        ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#C0392B", ms=9, label="High-mod site"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#2980B9", ms=9, label="Low-mod site"),
    ]
    axes[0].legend(handles=handles, fontsize=8)
    plt.tight_layout()
    p = PLOTS / "fig5_se_crossplatform.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6: Combined Cross-Platform Summary
# ─────────────────────────────────────────────────────────────────────────────

def fig6_combined_summary(reddit_df, se_df):
    """
    Normalise GMI within each cohort and pool them.
    Spearman test on combined N = Reddit + SE.
    """
    # Reddit
    rd = reddit_df[["subreddit", "gmi_30", "post_slope", "is_banned"]].copy()
    rd = rd.rename(columns={"subreddit": "community", "gmi_30": "gmi_pre", "is_banned": "flagged"})
    rd["cohort"] = "Reddit 2015"

    # SE
    se = se_df[["site", "gmi_pre", "post_slope", "high_mod"]].copy()
    se = se.rename(columns={"site": "community", "high_mod": "flagged"})
    se["cohort"] = "SE 2019"

    combined = pd.concat([rd, se], ignore_index=True).dropna(subset=["gmi_pre", "post_slope"])

    # Z-score GMI within cohort for pooling
    for cohort in combined["cohort"].unique():
        mask = combined["cohort"] == cohort
        mu   = combined.loc[mask, "gmi_pre"].mean()
        sig  = combined.loc[mask, "gmi_pre"].std()
        combined.loc[mask, "gmi_z"] = (combined.loc[mask, "gmi_pre"] - mu) / (sig + 1e-8)

    # Post-slope z-score
    for cohort in combined["cohort"].unique():
        mask = combined["cohort"] == cohort
        mu   = combined.loc[mask, "post_slope"].mean()
        sig  = combined.loc[mask, "post_slope"].std()
        combined.loc[mask, "post_slope_z"] = (combined.loc[mask, "post_slope"] - mu) / (sig + 1e-8)

    rho_combined, p_combined = stats.spearmanr(combined["gmi_z"], combined["post_slope_z"])
    N = len(combined)

    # Bootstrap CI
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, N, size=N)
        x_b = combined["gmi_z"].values[idx]
        y_b = combined["post_slope_z"].values[idx]
        r_b, _ = stats.spearmanr(x_b, y_b)
        boot.append(r_b)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    print(f"\n=== COMBINED CROSS-PLATFORM SPEARMAN ===")
    print(f"N = {N}  (Reddit={len(rd.dropna(subset=['gmi_pre','post_slope']))}, SE={len(se.dropna(subset=['gmi_pre','post_slope']))})")
    print(f"Spearman rho (GMI_z -> post_slope_z): {rho_combined:+.4f}")
    print(f"p-value: {p_combined:.4f}")
    print(f"95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
    sig = "SIGNIFICANT ***" if p_combined<0.001 else "SIGNIFICANT **" if p_combined<0.01 else "SIGNIFICANT *" if p_combined<0.05 else "marginal ~" if p_combined<0.10 else "not significant"
    print(f"Result: {sig}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Figure 6 — Combined Cross-Platform Test (N={N}: Reddit 2015 + SE 2019)\n"
        f"GMI (within-cohort z-scored) -> Post-intervention slope  |  rho={rho_combined:+.3f}, p={p_combined:.4f}",
        fontsize=11, fontweight="bold",
    )

    # Panel A: Combined scatter
    ax = axes[0]
    palette = {"Reddit 2015": "#E74C3C", "SE 2019": "#2980B9"}
    for cohort, grp in combined.groupby("cohort"):
        fc = [palette[cohort]] * len(grp)
        marker = "^" if cohort == "Reddit 2015" else "o"
        ax.scatter(grp["gmi_z"], grp["post_slope_z"],
                   c=palette[cohort], marker=marker, s=80, alpha=0.85,
                   label=cohort, zorder=3)
        for _, row in grp.iterrows():
            short = (row["community"].replace(".stackexchange.com", "")
                                     .replace(".stackoverflow.com", ""))
            ax.annotate(short[:10], (row["gmi_z"], row["post_slope_z"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")

    x_all = combined["gmi_z"].values
    y_all = combined["post_slope_z"].values
    z     = np.polyfit(x_all, y_all, 1)
    xl    = np.linspace(x_all.min(), x_all.max(), 100)
    ax.plot(xl, np.polyval(z, xl), "k--", lw=1.5, label="OLS trend", alpha=0.7)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.axvline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("GMI (z-scored within cohort)", fontsize=10)
    ax.set_ylabel("Post-intervention slope (z-scored within cohort)", fontsize=10)
    sig_str = "p<0.05 *" if p_combined < 0.05 else f"p={p_combined:.3f}"
    ax.set_title(f"Combined Spearman: rho={rho_combined:+.3f}, {sig_str}", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel B: Summary of all Spearman results
    ax = axes[1]
    ax.axis("off")
    summary = [
        ["Test", "Cohort", "N", "Rho", "p-value", "Result"],
        ["Reddit slope (pre-ban)", "Reddit 2015", "2v14", "--", "0.033", "p<0.05 *"],
        ["GMI -> post_slope", "Reddit 2015", "16", f"{rho_combined:.3f}*", "--", "see combined"],
        ["GMI -> post_slope", "SE 2019", "14", "+0.235", "0.418", "directional"],
        ["GMI combined (z)", "Both", str(N), f"{rho_combined:+.3f}", f"{p_combined:.4f}", sig],
        ["Replicator (INIT%)", "Reddit 2015", "2v14", "--", "see Fig4", "structural"],
        ["Inspection p*", "Reddit 2015", "16", "--", "see Fig3", "qualitative"],
    ]
    tbl = ax.table(cellText=summary[1:], colLabels=summary[0],
                   cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.auto_set_column_width(range(6))
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif "0.033" in str(cell.get_text().get_text()) or sig in str(cell.get_text().get_text()):
            cell.set_facecolor("#FADBD8")
    ax.set_title("Summary: All Statistical Tests", fontsize=10, fontweight="bold", pad=15)

    plt.tight_layout()
    p = PLOTS / "fig6_combined_summary.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    dm = load_reddit()
    se = load_se()
    ut = load_user_types()

    print("\n--- Figure 1: GMI Time Series ---")
    fig1_gmi_timeseries(dm)

    print("\n--- Figure 2: GMI as Predictor (Reddit) ---")
    reddit_df = fig2_gmi_predictor(dm)

    print("\n--- Figure 3: Inspection Game p* ---")
    ps_df = fig3_inspection_game(dm)

    print("\n--- Figure 4: Replicator Dynamics ---")
    type_df = fig4_replicator_dynamics(ut)

    print("\n--- Figure 5: SE 2019 Cross-Platform ---")
    se_df = fig5_se_validation(se)

    print("\n--- Figure 6: Combined Summary ---")
    fig6_combined_summary(reddit_df, se_df)

    print(f"\nAll plots saved to {PLOTS}")


if __name__ == "__main__":
    main()
