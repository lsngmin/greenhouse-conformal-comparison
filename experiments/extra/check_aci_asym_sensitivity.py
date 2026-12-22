"""Quick sensitivity check of ACI-asym vs ResCP across:
  1) Buffer sizes W in {144, 500, 1000, 2000} (with 2010 validation gamma selection per W)
  2) Early evaluation windows {1h, 6h, 24h, 3d, 7d} and next_21d
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(code_path('experiments/base', '')))
from engine import HOUR
from worker import original

BASE = Path(str(data_path('base', '')))
MOD11_CSV = Path(str(data_path('additional', 'phase2_mod11/mod11_buffer_W_summary.csv')))
MOD13_CSV = Path(str(data_path('additional', 'phase1/mod13_17_early_windows_summary.csv')))

ALPHA = 0.10
GAMMAS = [0.001, 0.005, 0.01, 0.05]
WINDOWS = [144, 500, 1000, 2000]
MODELS = ["lgbm", "gru"]
SEEDS = [0, 1, 2, 3, 4]


def replay_aci_asym(df, target, eval_start_ns, gamma, window):
    ns = pd.DatetimeIndex(df["ts"]).asi8
    y = df["y_" + target].to_numpy(dtype=float)
    p = df["p_" + target].to_numpy(dtype=float)
    r = y - p
    first = int(np.searchsorted(ns, eval_start_ns))

    residuals = deque(maxlen=window)
    pending = {}
    a_lo = ALPHA / 2.0
    a_hi = ALPHA / 2.0
    j = 0
    n_tot = len(df)

    lo_out = np.full(n_tot, np.nan)
    hi_out = np.full(n_tot, np.nan)

    for i in range(n_tot):
        now_ns = int(ns[i])
        while j < i and int(ns[j]) + HOUR <= now_ns:
            t_j = int(ns[j])
            item = pending.pop(t_j)
            r_j = float(r[j])
            if item[1] is not None:
                lo_j, hi_j = item[1]
                a_lo = float(np.clip(a_lo + gamma * (ALPHA / 2.0 - float(r_j < lo_j)), 0.0025, 0.25))
                a_hi = float(np.clip(a_hi + gamma * (ALPHA / 2.0 - float(r_j > hi_j)), 0.0025, 0.25))
            if item[0]:
                residuals.append(r_j)
            j += 1

        has_seen = (j > 0)
        iv = None
        if i >= first:
            rb = np.asarray(residuals, dtype=float)
            n = len(rb)
            p_hi = min(1.0, np.ceil((n + 1) * (1.0 - a_hi)) / n)
            p_lo = max(0.0, 1.0 - min(1.0, np.ceil((n + 1) * (1.0 - a_lo)) / n))
            lo = float(np.quantile(rb, p_lo))
            hi = float(np.quantile(rb, p_hi))
            if lo > hi:
                mid = 0.5 * (lo + hi)
                lo, hi = mid, mid
            iv = (lo, hi)
            lo_out[i] = p[i] + lo
            hi_out[i] = p[i] + hi

        pending[now_ns] = (has_seen, iv)

    return ns, y, lo_out, hi_out


def metrics_slice(y, lo, hi, mask):
    ym, lom, him = y[mask], lo[mask], hi[mask]
    cov = np.mean((ym >= lom) & (ym <= him)) * 100.0
    w = np.mean(him - lom)
    isc = np.mean((him - lom) + (2.0 / ALPHA) * np.maximum(lom - ym, 0.0) + (2.0 / ALPHA) * np.maximum(ym - him, 0.0))
    return cov, w, isc


def select_gamma_2010(window):
    sel = {}
    for model in MODELS:
        dfs_info = [original("sim_baseline", model, s) for s in SEEDS]
        for target in ["T", "RH"]:
            cands = []
            for g in GAMMAS:
                covs, iscs = [], []
                for df, first_cal, _, _ in dfs_info:
                    dfc = df.loc[df.split == "calib"].reset_index(drop=True)
                    eval_start = (first_cal + pd.Timedelta(days=7)).value
                    ns, y, lo, hi = replay_aci_asym(dfc, target, eval_start, g, window)
                    m = ns >= eval_start
                    c, _, isc = metrics_slice(y, lo, hi, m)
                    covs.append(c)
                    iscs.append(isc)
                cands.append((g, float(np.mean(covs)), float(np.mean(iscs))))
            feas = [x for x in cands if x[1] >= 89.0]
            if feas:
                best = min(feas, key=lambda x: x[2])
            else:
                best = max(cands, key=lambda x: x[1])
            sel[(model, target)] = best[0]
    return sel


def eval_one_job(args):
    cond_id, change_ts_str, year, model, seed, window, gamma_T, gamma_RH = args
    df = pd.read_parquet(BASE / f"predictions/{cond_id}/{model}/seed{seed}/pred.parquet")
    eval_start = pd.Timestamp(f"{year}-11-02 00:00:00").value
    chg = pd.Timestamp(change_ts_str).value

    rows = []
    for target, gamma in [("T", gamma_T), ("RH", gamma_RH)]:
        ns, y, lo, hi = replay_aci_asym(df, target, eval_start, gamma, window)
        slices = {
            "post_1h": (ns >= chg) & (ns < chg + 1 * HOUR),
            "post_6h": (ns >= chg) & (ns < chg + 6 * HOUR),
            "post_24h": (ns >= chg) & (ns < chg + 24 * HOUR),
            "post_3d": (ns >= chg) & (ns < chg + 3 * 24 * HOUR),
            "first_7d": (ns >= chg) & (ns < chg + 7 * 24 * HOUR),
            "next_21d": (ns >= chg + 7 * 24 * HOUR) & (ns < chg + 28 * 24 * HOUR),
        }
        for pname, m in slices.items():
            if window != 2000 and pname not in ["first_7d", "next_21d"]:
                continue
            c, w, isc = metrics_slice(y, lo, hi, m)
            rows.append((window, target, pname, c, w, isc))
    return rows


def main():
    conds = json.loads((BASE / "conditions.json").read_text())
    changed = [c for c in conds if c["type"] != "baseline"]
    assert len(changed) == 36, f"Expected 36 changed conditions, got {len(changed)}"

    sel_by_w = {}
    for w in WINDOWS:
        sel_by_w[w] = select_gamma_2010(w)
        print(f"W={w:4d} selected gamma on 2010:", sel_by_w[w])

    jobs = []
    for w in WINDOWS:
        sel = sel_by_w[w]
        for c in changed:
            for model in MODELS:
                for seed in SEEDS:
                    jobs.append((
                        c["id"], c["change_at"], c["year"],
                        model, seed, w,
                        sel[(model, "T")], sel[(model, "RH")],
                    ))

    all_rows = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(eval_one_job, jobs, chunksize=8):
            all_rows.extend(res)

    df_aci = pd.DataFrame(all_rows, columns=["window", "target", "period", "cov", "width", "isc"])
    agg = df_aci.groupby(["target", "period", "window"], as_index=False).mean()
    agg.to_csv(str(data_path('extra', 'aci_asym_sensitivity_summary.csv')), index=False)

    print("\n=== PART 1: EARLY WINDOWS AT W=2000 (ACI-asym vs ResCP) ===")
    m13 = pd.read_csv(MOD13_CSV)
    for target in ["T", "RH"]:
        print(f"\n--- Target: {target} (W=2000) ---")
        print(f"{'Window':10s} | {'ACI-asym Cov':>12s} {'W':>6s} {'IS':>6s} | {'ResCP Cov':>10s} {'W':>6s} {'IS':>6s} | {'Winner (Cov / IS)'}")
        for p_aci, p_m13 in [("post_1h", "post_1h"), ("post_6h", "post_6h"), ("post_24h", "post_24h"), ("post_3d", "post_3d"), ("first_7d", "post_7d")]:
            a = agg[(agg["target"] == target) & (agg["period"] == p_aci) & (agg["window"] == 2000)].iloc[0]
            r = m13[(m13["target"] == target) & (m13["window"] == p_m13) & (m13["method"] == "rescp")].iloc[0]
            w_cov = "ACI-asym" if a["cov"] > r["cov_mean"] else "ResCP"
            w_is = "ACI-asym" if a["isc"] < r["is_fin_mean"] else "ResCP"
            print(f"{p_aci:10s} | {a['cov']:11.2f}% {a['width']:6.2f} {a['isc']:6.2f} | {r['cov_mean']:9.2f}% {r['width_fin_mean']:6.2f} {r['is_fin_mean']:6.2f} | {w_cov} / {w_is}")

    print("\n=== PART 2: BUFFER SIZE W SENSITIVITY (ACI-asym vs ResCP) ===")
    m11 = pd.read_csv(MOD11_CSV)
    for target in ["T", "RH"]:
        for period in ["first_7d", "next_21d"]:
            print(f"\n--- Target: {target} | Period: {period} ---")
            print(f"{'W':>5s} | {'ACI-asym Cov':>12s} {'W':>6s} {'IS':>6s} | {'ResCP Cov':>10s} {'W':>6s} {'IS':>6s} | {'Winner (Cov / W / IS)'}")
            for w in WINDOWS:
                a = agg[(agg["target"] == target) & (agg["period"] == period) & (agg["window"] == w)].iloc[0]
                r = m11[(m11["target"] == target) & (m11["period"] == period) & (m11["window"] == w) & (m11["method"] == "rescp")].iloc[0]
                w_cov = "ACI-asym" if a["cov"] > r["cov"] else "ResCP"
                w_wid = "ACI-asym" if a["width"] < r["width_fin"] else "ResCP"
                w_is = "ACI-asym" if a["isc"] < r["is_fin"] else "ResCP"
                print(f"{w:5d} | {a['cov']:11.2f}% {a['width']:6.2f} {a['isc']:6.2f} | {r['cov']:9.2f}% {r['width_fin']:6.2f} {r['is_fin']:6.2f} | {w_cov} / {w_wid} / {w_is}")


if __name__ == "__main__":
    main()
