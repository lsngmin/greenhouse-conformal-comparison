"""Modification 12 (Part 2): Forecast (using frozen 2010 LightGBM & GRU) and calibrate
on all 36 opposite-direction control change trajectories.

Evaluates SWCP, ACI, Time-decay CP (nexcp), DtACI, ResCP, and aci_asym using
the exact same 2010-selected parameters (no re-tuning on 2011/2012).
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(code_path('experiments/base', '')))
sys.path.insert(0, str(code_path('experiments/forecasting', '')))
sys.path.insert(0, str(code_path("experiments/phase2_mod6")))
from common import INP
from engine import replay, specs_from_params
from worker import forecaster
from mod6_sym_asym_experiment import replay_mod6

BASE = Path(str(data_path('base', '')))
OUT = Path(str(data_path('additional', 'phase3_mod12')))
TRAJ_DIR = OUT / "trajectories"
PRED_DIR = OUT / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10


def eval_arr(y, lo, hi):
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    is_empty = lo > hi
    is_unb = (~is_empty) & (~np.isfinite(lo) | ~np.isfinite(hi))
    is_fin = (~is_empty) & (~is_unb)
    cov = np.where(is_empty, 0.0, ((y >= lo) & (y <= hi)).astype(float))
    w = np.where(is_empty, 0.0, np.where(is_unb, np.inf, hi - lo))
    isc = np.full(len(y), np.inf, dtype=float)
    if np.any(is_fin):
        yf, lof, hif = y[is_fin], lo[is_fin], hi[is_fin]
        wf = hif - lof
        isc[is_fin] = wf + (2.0 / ALPHA) * (np.maximum(0.0, lof - yf) + np.maximum(0.0, yf - hif))
    return {
        "cov": float(np.mean(cov)) * 100.0,
        "width_fin": float(np.mean(w[is_fin])) if np.any(is_fin) else np.nan,
        "is_fin": float(np.mean(isc[is_fin])) if np.any(is_fin) else np.nan,
        "unb_pct": float(np.mean(is_unb)) * 100.0,
        "lower_miss": float(np.mean(np.where(is_empty, 1.0, (y < lo).astype(float)))) * 100.0,
        "upper_miss": float(np.mean(np.where(is_empty, 1.0, (y > hi).astype(float)))) * 100.0,
    }


def forecast_all(conds):
    """Generate frozen 2010 LightGBM and GRU predictions for all 36 opposite trajectories."""
    torch.set_num_threads(4)
    for model in ["lgbm", "gru"]:
        for seed in range(5):
            pred_fn = forecaster(model, seed)
            for c in conds:
                cid = c["id"]
                dest = PRED_DIR / cid / model / f"seed{seed}" / "pred.parquet"
                if dest.exists():
                    continue
                df = pd.read_parquet(TRAJ_DIR / f"{cid}.parquet")
                x = df[INP].to_numpy(dtype=np.float32)
                ix = np.arange(5, len(df) - 6)
                ts = df.index[ix]
                mask = (ts >= pd.Timestamp(f"{c['year']}-10-19")) & (ts < pd.Timestamp(c["evaluation_end"]))
                ix = ix[mask]
                ts = ts[mask]
                X = x[ix[:, None] + np.arange(-5, 1)]
                y = np.stack([df[v].to_numpy()[ix[:, None] + np.arange(1, 7)].max(1) for v in ["T_in", "RH_in"]], axis=1).astype(np.float32)
                p = pred_fn(X)
                out_df = pd.DataFrame(dict(
                    ts=ts,
                    split=np.where(ts < pd.Timestamp(c["evaluation_start"]), "calib", "test"),
                    y_T=y[:, 0], y_RH=y[:, 1], p_T=p[:, 0], p_RH=p[:, 1]
                ))
                dest.parent.mkdir(parents=True, exist_ok=True)
                out_df.to_parquet(dest, index=False)


def calibrate_one(args):
    torch.set_num_threads(1)
    cond, model, seed, target, orig_params, aci_asym_gamma = args
    cid = cond["id"]
    year = cond["year"]
    cts = pd.Timestamp(cond["change_at"])
    df = pd.read_parquet(PRED_DIR / cid / model / f"seed{seed}" / "pred.parquet")
    first = pd.Timestamp(cond["evaluation_start"])

    specs = specs_from_params(orig_params, ablations=False)
    frame, _, _, _ = replay(df, target, first, specs, diagnostics=False, change=cond["change_at"])
    frame_aa = replay_mod6(df, target, first, [{"name": "aci_asym", "kind": "aci_asym", "gamma": aci_asym_gamma}])
    frame["aci_asym_lo"] = frame_aa["aci_asym_lo"].to_numpy()
    frame["aci_asym_hi"] = frame_aa["aci_asym_hi"].to_numpy()

    ts = pd.to_datetime(frame["ts"])
    periods = {
        "first_24h": (ts >= cts) & (ts < cts + pd.Timedelta(hours=24)),
        "first_7d": (ts >= cts) & (ts < cts + pd.Timedelta(days=7)),
        "next_21d": (ts >= cts + pd.Timedelta(days=7)) & (ts < cts + pd.Timedelta(days=28)),
    }
    rows = []
    for pname, mask in periods.items():
        sub = frame.loc[mask]
        y = sub["y"].to_numpy()
        res_mean = float(np.mean(y - sub["p"].to_numpy()))
        for mname in ["swcp", "aci", "nexcp", "dtaci", "rescp", "aci_asym"]:
            m = eval_arr(y, sub[f"{mname}_lo"], sub[f"{mname}_hi"])
            rows.append({
                "year": year, "condition": cid, "type": cond["type"], "scale": cond["scale"],
                "model": model, "seed": f"seed{seed}", "target": target, "period": pname,
                "method": mname, "res_mean": res_mean, **m
            })
    return rows


def main():
    t0 = time.time()
    conds = json.loads((OUT / "conditions_opp.json").read_text())
    print("Step 1: Generating frozen 2010 forecasts on 36 opposite trajectories...", flush=True)
    forecast_all(conds)
    print(f"Forecasts done in {time.time() - t0:.1f}s.", flush=True)

    # Load frozen 2010-selected parameters
    mod6_sel = json.loads(Path(str(data_path('additional', 'phase2_mod6/mod6_selected_params.json'))).read_text())
    jobs = []
    for c in conds:
        for model in ["lgbm", "gru"]:
            for target in ["T", "RH"]:
                orig_p = json.loads((BASE / "selected" / "sim_baseline" / model / f"{target}.json").read_text())["parameters"]
                aa_gamma = mod6_sel[f"sim_baseline|{model}|{target}"]["gamma"]
                for seed in range(5):
                    jobs.append((c, model, seed, target, orig_p, aa_gamma))

    t1 = time.time()
    print(f"Step 2: Calibrating {len(jobs)} opposite-direction jobs across 16 workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for f in as_completed([ex.submit(calibrate_one, j) for j in jobs]):
            rows.extend(f.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mod12_opp_per_run.csv", index=False)
    print(f"Calibration done in {time.time() - t1:.1f}s. Total: {time.time() - t0:.1f}s.", flush=True)

    sum_all = df.groupby(["target", "period", "method"], sort=False)[
        ["cov", "width_fin", "is_fin", "unb_pct", "lower_miss", "upper_miss", "res_mean"]
    ].mean().reset_index()
    sum_all.to_csv(OUT / "mod12_opp_summary.csv", index=False)

    sum_type = df[df["period"] == "first_7d"].groupby(["target", "type", "method"], sort=False)[
        ["cov", "width_fin", "is_fin", "unb_pct", "lower_miss", "upper_miss", "res_mean"]
    ].mean().reset_index()
    sum_type.to_csv(OUT / "mod12_opp_by_type_first7d.csv", index=False)

    print("\n=== MOD 12: OPPOSITE-DIRECTION CONTROL CHANGES (2011+2012 Combined) ===")
    print(sum_all.round(2).to_string(index=False))
    print("\n=== MOD 12: BY OPPOSITE CHANGE TYPE (First 7 days) ===")
    print(sum_type.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
