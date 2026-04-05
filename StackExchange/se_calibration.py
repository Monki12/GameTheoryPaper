#!/usr/bin/env python3
"""
se_calibration.py — ODE calibration + Spearman test for SE 2019 cohort

For each site in se_daily_metrics.parquet:
  1. Calibrates Stage 1 ODE on 90-day pre-intervention window → g*
  2. Computes pre-intervention C/g* fragility index
  3. Computes post-intervention enforcement slope (OLS)
  4. Runs Spearman rank correlation: fragility → post-slope
  5. Computes bootstrap 95% CI

Intervention event: Monica Cellio removal, September 27, 2019

Usage:
    python StackExchange/se_calibration.py \
        --data_dir StackExchange/output \
        --out_dir StackExchange/output
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

INTERVENTION_DATE = pd.Timestamp("2019-09-27")
MIN_PRE_DAYS      = 21
MIN_POST_DAYS     = 14
GSTAR_MIN         = 1e-4
GSTAR_MAX         = 10.0
N_BOOTSTRAP       = 1000
SLOPE_WINDOW_DAYS = 30   # use first 30 post-intervention days for slope

# ── ODE model (same as Reddit Stage 1) ────────────────────────────────────────

def stage1_odes(t, state, params, g_func):
    x, T = state
    sigma, theta, alpha, beta, gamma, T0, kappa = params
    g = float(g_func(t))
    T = max(float(T), 1e-6)
    x = float(np.clip(x, 1e-6, 1 - 1e-6))
    dx = sigma * x * (1 - x) * (theta + alpha * x - g * (T ** kappa))
    dT = -beta * g + gamma * (T0 - T)
    return [dx, dT]


def simulate_stage1(params, g_series, x0, T0_init):
    n = len(g_series)
    if n < 2:
        return np.array([0.0]), np.array([x0]), np.array([T0_init])

    def g_func(t):
        return g_series[int(np.clip(t, 0, n - 1))]

    sol = solve_ivp(
        stage1_odes, (0, n - 1), [x0, T0_init],
        args=(params, g_func),
        t_eval=np.arange(n, dtype=float),
        method="RK45", rtol=1e-5, atol=1e-7, max_step=1.0,
    )
    return sol.t, sol.y[0], sol.y[1]


def nll(free_params, g_series, x_obs, x0, T0_init):
    try:
        ls, th, la, lb, lg, lk = free_params
        params = (
            np.exp(np.clip(ls, -5, 3)), th,
            np.exp(np.clip(la, -5, 3)), np.exp(np.clip(lb, -5, 3)),
            np.exp(np.clip(lg, -5, 3)), T0_init,
            np.exp(np.clip(lk, -2, 2)),
        )
        _, x_sim, _ = simulate_stage1(params, g_series, x0, T0_init)
        n = min(len(x_sim), len(x_obs))
        return float(np.sum((x_sim[:n] - x_obs[:n]) ** 2))
    except Exception:
        return 1e10


def calibrate_site(site_data: pd.DataFrame, site: str) -> dict | None:
    """
    Calibrate ODE on pre-intervention window. Returns param dict or None.
    """
    pre = site_data[site_data["day"] < INTERVENTION_DATE].copy()
    pre = pre.sort_values("day").reset_index(drop=True)

    n_active = (pre["n_questions"] > 0).sum()
    if n_active < MIN_PRE_DAYS:
        return None

    g_series = pre["C_smooth"].ffill().fillna(0).values
    x_obs    = pre["C_raw"].ffill().fillna(0).values
    T0_init  = float(pre["T_proxy"].iloc[0]) if len(pre) > 0 else 0.5
    x0       = float(x_obs[0]) if len(x_obs) > 0 else 0.05

    # Multiple restarts to avoid local minima (3 restarts for speed)
    best_val = np.inf
    best_res = None
    rng = np.random.default_rng(42)

    for _ in range(3):
        x0_opt = [
            rng.uniform(-2, 1),   # log sigma
            rng.uniform(-1, 1),   # theta
            rng.uniform(-2, 1),   # log alpha
            rng.uniform(-2, 1),   # log beta
            rng.uniform(-2, 1),   # log gamma
            rng.uniform(-1, 1),   # log kappa
        ]
        res = minimize(
            nll, x0_opt,
            args=(g_series, x_obs, x0, T0_init),
            method="Nelder-Mead",
            options={"maxiter": 800, "xatol": 1e-4, "fatol": 1e-5},
        )
        if res.fun < best_val:
            best_val = res.fun
            best_res = res

    if best_res is None:
        return None

    ls, th, la, lb, lg, lk = best_res.x
    sigma  = np.exp(np.clip(ls, -5, 3))
    theta  = th
    alpha  = np.exp(np.clip(la, -5, 3))
    beta   = np.exp(np.clip(lb, -5, 3))
    gamma  = np.exp(np.clip(lg, -5, 3))
    kappa  = np.exp(np.clip(lk, -2, 2))

    g_star = T0_init * gamma / (beta * (1 + kappa))

    # Q_fit: compare ODE fit to flat-mean baseline (R²-like)
    _, x_sim, _ = simulate_stage1(
        (sigma, theta, alpha, beta, gamma, T0_init, kappa),
        g_series, x0, T0_init,
    )
    n = min(len(x_sim), len(x_obs))
    ss_res = np.sum((x_sim[:n] - x_obs[:n]) ** 2)
    ss_tot = np.sum((x_obs[:n] - x_obs[:n].mean()) ** 2)
    q_fit  = 1 - ss_res / (ss_tot + 1e-10)

    return {
        "site":    site,
        "sigma":   sigma, "theta": theta, "alpha": alpha,
        "beta":    beta,  "gamma": gamma, "kappa": kappa,
        "T0":      T0_init,
        "g_star":  g_star,
        "Q_fit":   q_fit,
        "fit_nll": best_val,
        "n_pre_days": n_active,
    }


# ── Post-intervention slope ────────────────────────────────────────────────────

def post_slope(site_data: pd.DataFrame) -> tuple[float, float]:
    """
    OLS slope of C_smooth in the first SLOPE_WINDOW_DAYS after intervention.
    Returns (slope, p_value).
    """
    post = site_data[
        (site_data["day"] >= INTERVENTION_DATE) &
        (site_data["day"] < INTERVENTION_DATE + pd.Timedelta(days=SLOPE_WINDOW_DAYS))
    ].copy()

    if len(post) < MIN_POST_DAYS:
        return np.nan, np.nan

    t = np.arange(len(post), dtype=float)
    y = post["C_smooth"].fillna(0).values

    slope, intercept, r, p, se = stats.linregress(t, y)
    return float(slope), float(p)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="StackExchange/output")
    parser.add_argument("--out_dir",  default="StackExchange/output")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load daily metrics
    metrics_path = data_dir / "se_daily_metrics.parquet"
    if not metrics_path.exists():
        print(f"ERROR: {metrics_path} not found. Run se_parser.py first.")
        return

    daily = pd.read_parquet(metrics_path)
    daily["day"] = pd.to_datetime(daily["day"])
    sites = sorted(daily["site"].unique())
    print(f"Loaded {len(daily):,} rows across {len(sites)} sites\n")

    # ── Calibrate each site ───────────────────────────────────────────────────
    calib_rows = []
    skipped    = []

    for site in sites:
        site_data = daily[daily["site"] == site].sort_values("day").reset_index(drop=True)
        result = calibrate_site(site_data, site)

        if result is None:
            print(f"  [SKIP] {site} — calibration failed")
            skipped.append(site)
            continue

        g_star = result["g_star"]

        # Gate on g* validity
        if not (GSTAR_MIN < g_star < GSTAR_MAX):
            reason = f"g*={g_star:.4f} outside [{GSTAR_MIN},{GSTAR_MAX}]"
            print(f"  [SKIP] {site} — {reason}")
            skipped.append(site)
            continue

        # Pre-intervention C mean
        pre    = site_data[site_data["day"] < INTERVENTION_DATE]
        c_pre  = float(pre["C_smooth"].mean())

        # C/g* fragility index
        ratio  = c_pre / g_star

        # Post-intervention slope
        slope, slope_p = post_slope(site_data)

        result.update({
            "C_pre_mean":    c_pre,
            "C_g_star_ratio": ratio,
            "post_slope":    slope,
            "post_slope_p":  slope_p,
            "passed_gate":   True,
        })
        calib_rows.append(result)

        q_str = f"Q_fit={result['Q_fit']:+.3f}"
        print(f"  [OK]  {site:<40} g*={g_star:.4f}  C/g*={ratio:.3f}  slope={slope:+.5f}  {q_str}", flush=True)

    if not calib_rows:
        print("No sites passed calibration gate.")
        return

    calib_df = pd.DataFrame(calib_rows)
    calib_df = calib_df.sort_values("C_g_star_ratio", ascending=False).reset_index(drop=True)

    out_csv = out_dir / "se_calibrated.csv"
    calib_df.to_csv(out_csv, index=False)
    print(f"\nSaved calibration results to {out_csv}")
    print(f"Passed: {len(calib_df)}, Skipped: {len(skipped)}")

    # ── Spearman test ─────────────────────────────────────────────────────────
    valid = calib_df.dropna(subset=["C_g_star_ratio", "post_slope"])
    N = len(valid)

    if N < 5:
        print(f"\nToo few valid sites for Spearman test (N={N})")
        return

    rho, p = stats.spearmanr(valid["C_g_star_ratio"], valid["post_slope"])

    # Bootstrap 95% CI
    rng = np.random.default_rng(0)
    boot_rhos = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, N, size=N)
        x_b = valid["C_g_star_ratio"].values[idx]
        y_b = valid["post_slope"].values[idx]
        if len(np.unique(x_b)) > 1 and len(np.unique(y_b)) > 1:
            r_b, _ = stats.spearmanr(x_b, y_b)
            boot_rhos.append(r_b)
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

    print(f"\n{'='*60}")
    print("SPEARMAN TEST — SE 2019 Monica Cohort")
    print(f"{'='*60}")
    print(f"N (valid sites):     {N}")
    print(f"Spearman rho_s:      {rho:+.4f}")
    print(f"p-value:             {p:.4f}")
    print(f"95% CI (bootstrap):  [{ci_lo:.3f}, {ci_hi:.3f}]")
    sig = "SIGNIFICANT (p<0.05)" if p < 0.05 else ("MARGINAL (p<0.10)" if p < 0.10 else "not significant")
    print(f"Result:              {sig}")
    print()
    print("Site-level fragility vs post-intervention slope:")
    print(f"{'Site':<42} {'C/g*':>7} {'post_slope':>12} {'Q_fit':>7}")
    print("-" * 72)
    for _, r in valid.sort_values("C_g_star_ratio", ascending=False).iterrows():
        print(f"  {r['site']:<40} {r['C_g_star_ratio']:>7.3f} {r['post_slope']:>+12.6f} {r['Q_fit']:>+7.3f}")

    # Save Spearman results
    spearman_out = {
        "cohort":             "SE_2019_Monica",
        "N":                  int(N),
        "intervention_date":  str(INTERVENTION_DATE.date()),
        "spearman_rho":       float(rho),
        "spearman_p":         float(p),
        "ci_lo_95":           float(ci_lo),
        "ci_hi_95":           float(ci_hi),
        "significant":        bool(p < 0.05),
        "sites":              valid[["site", "C_g_star_ratio", "post_slope", "Q_fit", "g_star", "C_pre_mean"]].to_dict(orient="records"),
    }
    json_out = out_dir / "se_spearman_results.json"
    with open(json_out, "w") as f:
        json.dump(spearman_out, f, indent=2)
    print(f"\nSaved Spearman results to {json_out}")

    # ── Pre vs post enforcement comparison ────────────────────────────────────
    print(f"\n{'='*60}")
    print("PRE vs POST ENFORCEMENT (mean C_smooth)")
    print(f"{'='*60}")
    group_rows = []
    for _, r in calib_df.iterrows():
        site_data = daily[daily["site"] == r["site"]]
        pre_c  = site_data[~site_data["is_post_intervention"]]["C_smooth"].mean()
        post_c = site_data[site_data["is_post_intervention"]]["C_smooth"].mean()
        delta  = post_c - pre_c
        group_rows.append({
            "site": r["site"], "pre_C": pre_c, "post_C": post_c, "delta_C": delta,
            "C_g_star_ratio": r["C_g_star_ratio"],
        })
    gdf = pd.DataFrame(group_rows).sort_values("C_g_star_ratio", ascending=False)
    print(f"{'Site':<42} {'C/g*':>7} {'pre_C':>8} {'post_C':>8} {'delta':>8}")
    print("-" * 76)
    for _, r in gdf.iterrows():
        arrow = "^" if r["delta_C"] > 0 else "v"
        print(f"  {r['site']:<40} {r['C_g_star_ratio']:>7.3f} {r['pre_C']:>8.4f} {r['post_C']:>8.4f} {r['delta_C']:>+8.4f} {arrow}")

    gdf.to_csv(out_dir / "se_pre_post_comparison.csv", index=False)
    print(f"\nSaved pre/post comparison to {out_dir / 'se_pre_post_comparison.csv'}")


if __name__ == "__main__":
    main()
