"""Modification 3: Sequential Predictive Conformal Inference (SPCI, Xu & Xie ICML 2023)
adapted to the 60-min delayed feedback setting using Exact Quantile Random Forest (QRF).

At each forecast issuance time t:
  - Feature vector z_t consists of the most recent L=12 confirmed residuals available at time t
    (i.e. issued <= t - 60 min, respecting the 6-step feedback delay).
  - Training pairs from the current confirmed residual buffer B_t (size <= W=2000) map
    (r_{k-6-L+1}, ..., r_{k-6}) -> r_k, matching the exact 6-step delay.
  - A RandomForestRegressor (n_estimators=50, max_depth=8, min_samples_leaf=10) is refit
    periodically (every 36 steps = 6 hours) and Meinshausen (2006) QRF leaf weights are used
    to compute conditional residual quantiles and select the minimum-width asymmetric interval
    over the same 100-point grid G as SWCP and ResCP.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(code_path('experiments/base', '')))
from engine import HOUR
from worker import original, MODELS

BASE = Path(str(data_path('base', '')))
OUT = Path(str(data_path('additional', 'phase2_mod3')))
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10
LAG = 12
DELAY_STEPS = 6
REFIT_EVERY = 36  # 6 hours
NQ = 100
BETA_GRID = np.linspace(0.001, 0.099, NQ)
PROBS_ASYM = np.r_[BETA_GRID, (1.0 - ALPHA) + BETA_GRID]


def weighted_quantiles(values, weights, probs):
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return np.interp(probs, cdf, v)


def build_lag_dataset(buf_vals):
    """Build (X, y) from confirmed residual buffer for 6-step-ahead residual prediction."""
    n = len(buf_vals)
    min_needed = LAG + DELAY_STEPS
    if n <= min_needed + 20:
        return None, None
    # Target index i runs from LAG + DELAY_STEPS - 1 to n - 1
    # Features for target i are buf[i - DELAY_STEPS - LAG + 1 : i - DELAY_STEPS + 1]
    n_samples = n - (LAG + DELAY_STEPS) + 1
    X = np.empty((n_samples, LAG), dtype=np.float32)
    y = np.empty(n_samples, dtype=np.float32)
    for idx in range(n_samples):
        t_idx = idx + LAG + DELAY_STEPS - 1
        end_feat = t_idx - DELAY_STEPS + 1
        X[idx] = buf_vals[end_feat - LAG : end_feat]
        y[idx] = buf_vals[t_idx]
    return X, y


def replay_spci(df, target, evaluation_start, window=2000):
    ts = pd.DatetimeIndex(df.ts)
    ns = ts.asi8
    first = int(np.searchsorted(ns, pd.Timestamp(evaluation_start).value))
    y_all = df["y_" + target].to_numpy(dtype=float)
    p_all = df["p_" + target].to_numpy(dtype=float)
    r_all = y_all - p_all

    residuals = deque(maxlen=window)
    next_obs = 0

    n_eval = len(df) - first
    lo_out = np.empty(n_eval, dtype=float)
    hi_out = np.empty(n_eval, dtype=float)

    rf = None
    train_leaves = None
    train_y = None
    steps_since_fit = REFIT_EVERY

    for k in range(len(df)):
        while next_obs < k and ns[next_obs] + HOUR <= ns[k]:
            residuals.append(float(r_all[next_obs]))
            next_obs += 1

        if k >= first:
            idx = k - first
            rb = np.asarray(residuals, dtype=float)
            if steps_since_fit >= REFIT_EVERY:
                X_tr, y_tr = build_lag_dataset(rb)
                if X_tr is not None:
                    rf = RandomForestRegressor(
                        n_estimators=50,
                        max_depth=8,
                        min_samples_leaf=10,
                        random_state=0,
                        n_jobs=1,
                    )
                    rf.fit(X_tr, y_tr)
                    train_leaves = rf.apply(X_tr)  # (n_train, n_trees)
                    train_y = y_tr
                steps_since_fit = 0
            steps_since_fit += 1

            if rf is not None and len(rb) >= LAG:
                x_now = rb[-LAG:].reshape(1, -1).astype(np.float32)
                test_leaves = rf.apply(x_now)[0]  # (n_trees,)
                # Exact Meinshausen QRF weights across trees
                matches = (train_leaves == test_leaves[None, :])  # (n_train, n_trees)
                leaf_counts = matches.sum(axis=0)  # (n_trees,)
                # Normalize each tree's contribution equally
                w = np.sum(matches / np.maximum(leaf_counts[None, :], 1), axis=1)
                w_sum = w.sum()
                if w_sum > 0:
                    qs = weighted_quantiles(train_y, w / w_sum, PROBS_ASYM)
                    j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                    lo, hi = float(qs[j]), float(qs[NQ + j])
                else:
                    qs = np.quantile(rb, PROBS_ASYM)
                    j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                    lo, hi = float(qs[j]), float(qs[NQ + j])
            else:
                qs = np.quantile(rb, PROBS_ASYM)
                j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                lo, hi = float(qs[j]), float(qs[NQ + j])

            lo_out[idx] = p_all[k] + lo
            hi_out[idx] = p_all[k] + hi

    return ts[first:], y_all[first:], lo_out, hi_out


def eval_metrics(y, lo, hi):
    cov = ((y >= lo) & (y <= hi)).astype(float)
    w = hi - lo
    isc = w + (2.0 / ALPHA) * (np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi))
    return {
        "cov": float(np.mean(cov)) * 100.0,
        "width": float(np.mean(w)),
        "is": float(np.mean(isc)),
        "lower_miss": float(np.mean(y < lo)) * 100.0,
        "upper_miss": float(np.mean(y > hi)) * 100.0,
    }


def run_measured_one(args):
    source, model, seed, target = args
    df, _, first, _ = original(source, model, seed)
    _, y, lo, hi = replay_spci(df, target, first)
    m = eval_metrics(y, lo, hi)
    return {"dataset": source, "model": model, "seed": f"seed{seed}", "target": target, "method": "spci", **m}


def run_sim_one(args):
    cond, model, seed, target = args
    cid = cond["id"]
    year = cond["year"]
    cts = pd.Timestamp(cond["change_at"])
    df = pd.read_parquet(BASE / "predictions" / cid / model / f"seed{seed}" / "pred.parquet")
    ts, y, lo, hi = replay_spci(df, target, pd.Timestamp(cond["evaluation_start"]))
    periods = {
        "first_24h": (ts >= cts) & (ts < cts + pd.Timedelta(hours=24)),
        "first_7d": (ts >= cts) & (ts < cts + pd.Timedelta(days=7)),
        "next_21d": (ts >= cts + pd.Timedelta(days=7)) & (ts < cts + pd.Timedelta(days=28)),
    }
    rows = []
    for pname, mask in periods.items():
        m = eval_metrics(y[mask], lo[mask], hi[mask])
        rows.append({
            "year": year, "condition": cid, "type": cond["type"], "scale": cond["scale"],
            "model": model, "seed": f"seed{seed}", "target": target, "period": pname,
            "method": "spci", **m
        })
    return rows


def main():
    t0 = time.time()
    m_jobs = [(ds, m, s, t) for ds in ["kangwon", "agc1_ref"] for m in MODELS for s in range(5) for t in ["T", "RH"]]
    print(f"Running SPCI on {len(m_jobs)} measured jobs across 20 workers...", flush=True)
    m_rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(run_measured_one, j) for j in m_jobs]):
            m_rows.append(f.result())
    df_m = pd.DataFrame(m_rows)
    df_m.to_csv(OUT / "mod3_spci_measured_per_run.csv", index=False)
    print(f"Measured SPCI done in {time.time() - t0:.1f}s.", flush=True)
    print(df_m.groupby(["dataset", "target"])[["cov", "width", "is"]].mean().round(2).to_string())

    t1 = time.time()
    conds = json.loads((BASE / "conditions.json").read_text())
    change_conds = [c for c in conds if c["change_at"] is not None]
    s_jobs = [(c, m, s, t) for c in change_conds for m in ["lgbm", "gru"] for s in range(5) for t in ["T", "RH"]]
    print(f"Running SPCI on {len(s_jobs)} simulation jobs across 20 workers...", flush=True)
    s_rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(run_sim_one, j) for j in s_jobs]):
            s_rows.extend(f.result())
    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(OUT / "mod3_spci_sim_per_run.csv", index=False)
    print(f"Simulation SPCI done in {time.time() - t1:.1f}s. Total: {time.time() - t0:.1f}s.", flush=True)
    print("\n=== MOD 3: SPCI SIMULATION SUMMARY (2011+2012 Combined) ===")
    print(df_s.groupby(["target", "period"])[["cov", "width", "is", "lower_miss", "upper_miss"]].mean().round(2).to_string())
    print("\n=== MOD 3: SPCI SIMULATION SUMMARY (By Year) ===")
    print(df_s.groupby(["year", "target", "period"])[["cov", "width", "is"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
