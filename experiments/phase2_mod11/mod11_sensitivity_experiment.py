"""Modification 11 & 20(ESS): Buffer size W sensitivity (144, 500, 1000 vs 2000)
and target coverage level sensitivity (80%, 95% vs 90%) on simulation change conditions.

Also extracts the completed 25-seed RNG sensitivity summary from rescp_rng_20261125.
Uses shared reservoir state replay and 20 workers for fast full-scale evaluation.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(code_path('experiments/base', '')))
from engine import HOUR, TENMIN, GAMMAS, reservoir_parameters, nexcp_quantile, dt_quantiles, dt_beta
from worker import original

BASE = Path(str(data_path('base', '')))
OUT = Path(str(data_path('additional', 'phase2_mod11')))
OUT.mkdir(parents=True, exist_ok=True)


def dt_update_alpha(alphas, weights, issued_alphas, beta, alpha):
    eta = math.sqrt(3 * (math.log(2 * 8 * 500) + 1) / (500 * ((1.0 - alpha) ** 2) * (alpha ** 2)))
    u = beta - issued_alphas
    losses = alpha * u - np.minimum(u, 0.0)
    logw = np.log(weights) - eta * losses
    logw -= logw.max()
    w = np.exp(logw)
    w = w / w.sum()
    w = 0.999 * w + 0.001 / len(w)
    return alphas + GAMMAS * (alpha - (issued_alphas > beta)), w / w.sum()


def compute_reservoir_stream(df, target, evaluation_start):
    """Precompute delayed residual stream and reservoir unit states once per (df, target)."""
    ts = pd.DatetimeIndex(df.ts)
    ns = ts.asi8
    first = int(np.searchsorted(ns, pd.Timestamp(evaluation_start).value))
    y = df["y_" + target].to_numpy(dtype=float)
    p = df["p_" + target].to_numpy(dtype=float)
    r = y - p
    known = (np.arange(len(df)) < first) & (ns + HOUR <= ns[first])
    mu = float(r[known].mean())
    sd = float(r[known].std() + 1e-8)

    W_mat, U_mat = reservoir_parameters()
    h = torch.zeros((1, 512))
    n_seen = 0
    pending_state = {}
    issue_states = [None] * len(df)
    matured_events = [[] for _ in range(len(df))]

    next_obs = 0
    for k in range(len(df)):
        while next_obs < k and ns[next_obs] + HOUR <= ns[k]:
            st = pending_state.pop(ns[next_obs])
            x = torch.tensor([[(r[next_obs] - mu) / sd]], dtype=torch.float32)
            h = 0.2 * h + torch.tanh(W_mat @ h.T + U_mat @ x.T).T
            n_seen += 1
            matured_events[k].append((int(ns[next_obs]), float(r[next_obs]), st))
            next_obs += 1
        q = (h[0] / torch.linalg.norm(h[0]).clamp_min(1e-12)).clone() if n_seen else None
        pending_state[int(ns[k])] = q
        issue_states[k] = q

    return ts, ns, first, y, p, issue_states, matured_events


def replay_config(ts, ns, first, y, p, issue_states, matured_events, window, alpha, specs):
    """Replay one (window, alpha) configuration using precomputed reservoir states."""
    residuals = deque(maxlen=window)
    states = deque(maxlen=window)
    times = deque(maxlen=window)
    pending_int = {}
    pending_dt = {}

    aci_clip_lo = min(0.005, alpha / 10.0)
    aci_clip_hi = min(0.5, max(0.5, 2.5 * alpha))
    aci_state = {s["name"]: alpha for s in specs if s["kind"] == "aci"}
    dt_state = {s["name"]: (np.full(8, alpha), np.full(8, 1.0 / 8.0)) for s in specs if s["kind"] == "dtaci"}
    gens = {s["name"]: torch.Generator(device="cpu").manual_seed(0) for s in specs if s["kind"] in ["rescp", "time_only"]}

    nq = 100
    beta = np.linspace(0.001, alpha - 0.001, nq)
    lb = torch.tensor(beta, dtype=torch.float32)
    ub = (1.0 - alpha) + lb
    probs_swcp = np.r_[beta, (1.0 - alpha) + beta]

    n_eval = len(ts) - first
    out_lo = {s["name"]: np.empty(n_eval, dtype=float) for s in specs}
    out_hi = {s["name"]: np.empty(n_eval, dtype=float) for s in specs}
    out_ess = {s["name"]: np.empty(n_eval, dtype=float) for s in specs if s["kind"] in ["rescp", "time_only"]}

    spec_map = {s["name"]: s for s in specs}

    for k in range(len(ts)):
        for issued_ns, r_val, st in matured_events[k]:
            if issued_ns in pending_int:
                ints = pending_int.pop(issued_ns)
                for name, a in aci_state.items():
                    if name in ints:
                        lo, hi = ints[name]
                        aci_state[name] = float(np.clip(a + spec_map[name]["gamma"] * (alpha - float(r_val < lo or r_val > hi)), aci_clip_lo, aci_clip_hi))
            if issued_ns in pending_dt:
                dts = pending_dt.pop(issued_ns)
                for name, (alphas, weights) in dt_state.items():
                    if name in dts:
                        old = dts[name]
                        b = dt_beta(old["scores"], abs(r_val))
                        dt_state[name] = dt_update_alpha(alphas, weights, old["alphas"], b, alpha)
            if st is not None:
                residuals.append(r_val)
                states.append(st)
                times.append(issued_ns)

        if k >= first:
            idx = k - first
            now_ns = int(ns[k])
            rb = np.asarray(residuals, dtype=float)
            absrb = np.abs(rb)
            n_buf = len(rb)
            tt = np.asarray(times, dtype=np.int64)
            sortedabs = np.sort(absrb)
            need_torch = any(s["kind"] in ["rescp", "time_only"] for s in specs)
            if need_torch:
                rt = torch.as_tensor(rb, dtype=torch.float32)
                linear = torch.arange(1, n_buf + 1, dtype=torch.float32)
            need_res = any(s["kind"] == "rescp" for s in specs)
            if need_res:
                statebuf = torch.stack(list(states))
                cos = statebuf @ issue_states[k]

            ints_now = {}
            dts_now = {}
            for s in specs:
                name = s["name"]
                kind = s["kind"]
                if kind == "swcp":
                    qs = np.quantile(rb, probs_swcp)
                    j = int(np.argmin(qs[nq:] - qs[:nq]))
                    lo, hi = float(qs[j]), float(qs[nq + j])
                elif kind == "aci":
                    a = aci_state[name]
                    level = min(1.0, np.ceil((n_buf + 1) * (1.0 - a)) / n_buf)
                    z = float(np.quantile(absrb, level))
                    lo, hi = -z, z
                elif kind == "nexcp":
                    z, _, _ = nexcp_quantile(absrb, tt, now_ns, s["lambda"], alpha=alpha)
                    lo, hi = -z, z
                elif kind == "dtaci":
                    a, w = dt_state[name]
                    mean_a = float(w @ a)
                    qs = dt_quantiles(sortedabs, np.r_[mean_a, a])
                    z = float(qs[0])
                    lo, hi = -z, z
                    dts_now[name] = {"scores": sortedabs.copy(), "alphas": a.copy()}
                elif kind == "rescp":
                    sim = torch.softmax(cos / s["temperature"], dim=0)
                    w = sim * linear
                    w = w / w.sum()
                    out_ess[name][idx] = float(1.0 / torch.sum(w * w))
                    samples = rt[torch.multinomial(w, 2000, replacement=True, generator=gens[name])]
                    qs = torch.quantile(samples, torch.cat([lb, ub]))
                    j = int(torch.argmin(qs[nq:] - qs[:nq]))
                    lo, hi = float(qs[j]), float(qs[nq + j])
                elif kind == "time_only":
                    w = linear / linear.sum()
                    out_ess[name][idx] = float(1.0 / torch.sum(w * w))
                    samples = rt[torch.multinomial(w, 2000, replacement=True, generator=gens[name])]
                    qs = torch.quantile(samples, torch.cat([lb, ub]))
                    j = int(torch.argmin(qs[nq:] - qs[:nq]))
                    lo, hi = float(qs[j]), float(qs[nq + j])
                else:
                    raise ValueError(kind)

                ints_now[name] = (lo, hi)
                out_lo[name][idx] = p[k] + lo
                out_hi[name][idx] = p[k] + hi

            pending_int[now_ns] = ints_now
            if dts_now:
                pending_dt[now_ns] = dts_now

    return ts[first:], y[first:], out_lo, out_hi, out_ess


def eval_arr(y, lo, hi, alpha):
    is_empty = lo > hi
    is_unb = (~is_empty) & (~np.isfinite(lo) | ~np.isfinite(hi))
    is_fin = (~is_empty) & (~is_unb)
    cov = np.where(is_empty, 0.0, ((y >= lo) & (y <= hi)).astype(float))
    w = np.where(is_empty, 0.0, np.where(is_unb, np.inf, hi - lo))
    isc = np.full(len(y), np.inf, dtype=float)
    if np.any(is_fin):
        yf, lof, hif = y[is_fin], lo[is_fin], hi[is_fin]
        wf = hif - lof
        isc[is_fin] = wf + (2.0 / alpha) * (np.maximum(0.0, lof - yf) + np.maximum(0.0, yf - hif))
    return {
        "cov": float(np.mean(cov)) * 100.0,
        "width_fin": float(np.mean(w[is_fin])) if np.any(is_fin) else np.nan,
        "is_fin": float(np.mean(isc[is_fin])) if np.any(is_fin) else np.nan,
        "unb_pct": float(np.mean(is_unb)) * 100.0,
        "is_all_inf": bool(np.any(np.isinf(isc))),
    }


def cand_specs():
    specs = [{"name": "swcp", "kind": "swcp"}, {"name": "dtaci", "kind": "dtaci"}]
    specs += [{"name": f"aci_{i}", "kind": "aci", "gamma": v} for i, v in enumerate([0.001, 0.005, 0.01, 0.05])]
    specs += [{"name": f"nexcp_{i}", "kind": "nexcp", "lambda": v} for i, v in enumerate([0.95, 0.98, 0.99, 0.995, 0.999])]
    specs += [{"name": f"rescp_{i}", "kind": "rescp", "temperature": v} for i, v in enumerate([0.1, 0.3, 1.0, 3.0])]
    return specs


# Configs to run:
# (tag, window, alpha)
CONFIGS = [
    ("W144_a10", 144, 0.10),
    ("W500_a10", 500, 0.10),
    ("W1000_a10", 1000, 0.10),
    ("W2000_a20", 2000, 0.20),  # 80% target
    ("W2000_a05", 2000, 0.05),  # 95% target
]


def tune_one(args):
    torch.set_num_threads(1)
    model, seed, target = args
    df, first_cal, _, _ = original("sim_baseline", model, seed)
    df = df.loc[df.split == "calib"].reset_index(drop=True)
    first = first_cal + pd.Timedelta(days=7)
    stream = compute_reservoir_stream(df, target, first)
    specs = cand_specs()
    rows = []
    for tag, win, alpha in CONFIGS:
        _, y_ev, out_lo, out_hi, _ = replay_config(*stream, win, alpha, specs)
        for i, s in enumerate(specs):
            m = eval_arr(y_ev, out_lo[s["name"]], out_hi[s["name"]], alpha)
            # Match original selection rule: infinite IS counts as inf
            is_sel = np.inf if m["is_all_inf"] else m["is_fin"]
            w_sel = np.inf if m["unb_pct"] > 0 else m["width_fin"]
            rows.append({
                "tag": tag, "window": win, "alpha": alpha, "model": model, "seed": seed, "target": target,
                "order": i, "name": s["name"], "kind": s["kind"], "spec": s,
                "cov": m["cov"], "width_sel": w_sel, "is_sel": is_sel,
            })
    return rows


def select_params(tune_df):
    selected = {}
    for (tag, model, target), g in tune_df.groupby(["tag", "model", "target"]):
        alpha = float(g["alpha"].iloc[0])
        thresh = (1.0 - alpha) * 100.0 - 1.0  # 79% for 80%, 89% for 90%, 94% for 95%
        avg = g.groupby(["order", "name", "kind"], sort=False).agg(
            cov=("cov", "mean"),
            width_sel=("width_sel", lambda s: np.inf if np.any(np.isinf(s)) else float(np.mean(s))),
            is_sel=("is_sel", lambda s: np.inf if np.any(np.isinf(s)) else float(np.mean(s))),
        ).reset_index()
        spec_map = {r["name"]: r["spec"] for _, r in g.drop_duplicates("name").iterrows()}
        chosen = {}
        for kind in ["aci", "nexcp", "rescp"]:
            sub = avg[avg["kind"] == kind].to_dict("records")
            valid = [r for r in sub if r["cov"] >= thresh]
            if valid:
                best = min(valid, key=lambda r: (r["is_sel"], r["width_sel"], r["order"]))
            else:
                best = min(sub, key=lambda r: (-r["cov"], r["is_sel"], r["width_sel"], r["order"]))
            chosen[kind] = spec_map[best["name"]]
        selected[(tag, model, target)] = {
            "gamma": chosen["aci"]["gamma"],
            "lambda": chosen["nexcp"]["lambda"],
            "temperature": chosen["rescp"]["temperature"],
        }
    return selected


def eval_sim_one(args):
    torch.set_num_threads(1)
    cond, model, seed, target, sel_for_mt = args
    cid = cond["id"]
    year = cond["year"]
    cts = pd.Timestamp(cond["change_at"])
    src = BASE / "predictions" / cid / model / f"seed{seed}" / "pred.parquet"
    df = pd.read_parquet(src)
    first = pd.Timestamp(cond["evaluation_start"])
    stream = compute_reservoir_stream(df, target, first)

    rows = []
    for tag, win, alpha in CONFIGS:
        p_cfg = sel_for_mt[tag]
        specs = [
            {"name": "swcp", "kind": "swcp"},
            {"name": "aci", "kind": "aci", "gamma": p_cfg["gamma"]},
            {"name": "nexcp", "kind": "nexcp", "lambda": p_cfg["lambda"]},
            {"name": "dtaci", "kind": "dtaci"},
            {"name": "rescp", "kind": "rescp", "temperature": p_cfg["temperature"]},
            {"name": "time_only", "kind": "time_only"},
        ]
        ts_ev, y_ev, out_lo, out_hi, out_ess = replay_config(*stream, win, alpha, specs)
        periods = {
            "first_24h": (ts_ev >= cts) & (ts_ev < cts + pd.Timedelta(hours=24)),
            "first_7d": (ts_ev >= cts) & (ts_ev < cts + pd.Timedelta(days=7)),
            "next_21d": (ts_ev >= cts + pd.Timedelta(days=7)) & (ts_ev < cts + pd.Timedelta(days=28)),
        }
        for pname, mask in periods.items():
            ym = y_ev[mask]
            for s in specs:
                name = s["name"]
                m = eval_arr(ym, out_lo[name][mask], out_hi[name][mask], alpha)
                ess_val = float(np.mean(out_ess[name][mask])) if name in out_ess else (float(win) if name == "swcp" else np.nan)
                rows.append({
                    "tag": tag, "window": win, "alpha": alpha, "year": year, "condition": cid,
                    "type": cond["type"], "scale": cond["scale"], "model": model, "seed": f"seed{seed}",
                    "target": target, "period": pname, "method": name, "ess_mean": ess_val,
                    "cov": m["cov"], "width_fin": m["width_fin"], "is_fin": m["is_fin"], "unb_pct": m["unb_pct"],
                })
    return rows


def main():
    t0 = time.time()
    # 1. Tune on 2010 sim_baseline (2 models x 5 seeds x 2 targets = 20 jobs)
    tune_jobs = [(m, s, t) for m in ["lgbm", "gru"] for s in range(5) for t in ["T", "RH"]]
    print(f"Running {len(tune_jobs)} tuning jobs (5 configs each) across 20 workers...", flush=True)
    tune_rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(tune_one, j) for j in tune_jobs]):
            tune_rows.extend(f.result())
    tune_df = pd.DataFrame(tune_rows)
    selected = select_params(tune_df)
    (OUT / "mod11_selected_params.json").write_text(json.dumps({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in selected.items()}, indent=2))
    print(f"Tuning done in {time.time() - t0:.1f}s.", flush=True)

    # 2. Evaluate on all 36 change conditions (720 jobs across 20 workers)
    t1 = time.time()
    conds = json.loads((BASE / "conditions.json").read_text())
    change_conds = [c for c in conds if c["change_at"] is not None]
    jobs = []
    for c in change_conds:
        for m in ["lgbm", "gru"]:
            for s in range(5):
                for t in ["T", "RH"]:
                    sel_mt = {tag: selected[(tag, m, t)] for tag, _, _ in CONFIGS}
                    jobs.append((c, m, s, t, sel_mt))

    print(f"Running {len(jobs)} simulation jobs across 20 workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(eval_sim_one, j) for j in jobs]):
            rows.extend(f.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mod11_sim_per_run.csv", index=False)
    print(f"Simulation done in {time.time() - t1:.1f}s. Total: {time.time() - t0:.1f}s.", flush=True)

    # Merge with baseline W=2000, alpha=0.10 from Phase 1
    p1 = pd.read_csv(str(data_path('additional', 'phase1/mod8_sim_per_run.csv')))
    p1_ref = p1.rename(columns={"cov_all": "cov", "width_finite_mean": "width_fin", "is_finite_mean": "is_fin", "unbounded_pct": "unb_pct"})
    p1_ref["tag"] = "W2000_a10"
    p1_ref["window"] = 2000
    p1_ref["alpha"] = 0.10
    p1_ref["ess_mean"] = np.nan

    # Summary for W sensitivity (alpha=0.10)
    w_df = pd.concat([
        df[df["alpha"] == 0.10][["window", "target", "period", "method", "cov", "width_fin", "is_fin", "unb_pct", "ess_mean"]],
        p1_ref[["window", "target", "period", "method", "cov", "width_fin", "is_fin", "unb_pct", "ess_mean"]],
    ], ignore_index=True)
    w_sum = w_df.groupby(["target", "period", "window", "method"], sort=False)[["cov", "width_fin", "is_fin", "unb_pct", "ess_mean"]].mean().reset_index()
    w_sum.to_csv(OUT / "mod11_buffer_W_summary.csv", index=False)

    # Summary for Alpha sensitivity (W=2000)
    a_df = pd.concat([
        df[df["window"] == 2000][["alpha", "target", "period", "method", "cov", "width_fin", "is_fin", "unb_pct"]],
        p1_ref[["alpha", "target", "period", "method", "cov", "width_fin", "is_fin", "unb_pct"]],
    ], ignore_index=True)
    a_sum = a_df.groupby(["target", "period", "alpha", "method"], sort=False)[["cov", "width_fin", "is_fin", "unb_pct"]].mean().reset_index()
    a_sum.to_csv(OUT / "mod11_alpha_summary.csv", index=False)

    print("\n=== MOD 11: BUFFER SIZE W SENSITIVITY (First 7 days, alpha=0.10) ===")
    print(w_sum[w_sum["period"] == "first_7d"].round(2).to_string(index=False))

    print("\n=== MOD 11: TARGET COVERAGE (1-alpha) SENSITIVITY (First 7 days, W=2000) ===")
    print(a_sum[a_sum["period"] == "first_7d"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
