"""Modification 6: Controlled Symmetric vs Asymmetric Interval Calibration Experiment.

Compares matched symmetric and asymmetric variants under identical point forecasts,
60-min feedback delay, buffer size W=2000, and validation-based parameter selection:
  - swcp_sym    : Symmetric SWCP (unweighted |r| 0.90 quantile) vs original asymmetric SWCP
  - rescp_sym   : Symmetric ResCP (same reservoir+linear weights & draws, |samples| 0.90 quantile) vs original asymmetric ResCP
  - nexcp_asym  : Asymmetric Time-decay CP (same elapsed-time exponential weights, min-width signed quantile) vs original symmetric Time-decay CP
  - aci_asym    : Two-sided Asymmetric ACI (separate lower/upper alpha_lo, alpha_hi updates at alpha/2=0.05) vs original symmetric ACI

Uses existing predictions and validation splits from rescp_experiment_20261119 without modifying any original files.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import copy
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(code_path('experiments/base', '')))
from engine import HOUR, TENMIN, reservoir_parameters
from worker import original, MODELS

BASE = Path(str(data_path('base', '')))
OUT = Path(str(data_path('additional', 'phase2_mod6')))
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10


def weighted_quantiles_sorted(values, weights, probs):
    """Exact weighted linear-interpolated quantiles on sorted values."""
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    # Center-of-mass or standard step/linear interpolation; use standard weighted CDF interpolation
    return np.interp(probs, cdf, v)


class Mod6Calibrators:
    def __init__(self, mu, sd, specs, window=2000, draws=2000, nq=100):
        self.mu = float(mu)
        self.sd = float(sd)
        self.specs = copy.deepcopy(specs)
        self.window = window
        self.draws = draws
        self.nq = nq
        self.W, self.U = reservoir_parameters()
        self.h = torch.zeros((1, 512))
        self.n_seen = 0
        self.residuals = deque(maxlen=window)
        self.states = deque(maxlen=window)
        self.times = deque(maxlen=window)
        self.pending = {}
        self.aci_asym = {s["name"]: [ALPHA / 2.0, ALPHA / 2.0] for s in specs if s["kind"] == "aci_asym"}
        self.generators = {
            s["name"]: torch.Generator(device="cpu").manual_seed(0)
            for s in specs
            if s["kind"] == "rescp_sym"
        }
        self.beta = np.linspace(0.001, 0.099, nq)
        self.probs_asym = np.r_[self.beta, (1.0 - ALPHA) + self.beta]
        self.last_issue = None
        self.last_maturity = None

    def _spec(self, name):
        return next(s for s in self.specs if s["name"] == name)

    def observe(self, issued_ns, residual, now_ns):
        issued_ns = int(issued_ns)
        now_ns = int(now_ns)
        assert issued_ns + HOUR <= now_ns
        assert self.last_maturity is None or issued_ns > self.last_maturity
        item = self.pending.pop(issued_ns)
        r = float(residual)

        for name, (a_lo, a_hi) in self.aci_asym.items():
            if name in item["intervals"]:
                lo, hi = item["intervals"][name]
                gamma = self._spec(name)["gamma"]
                # Two-sided independent tail updates (target alpha/2 = 0.05 per tail)
                new_lo = float(np.clip(a_lo + gamma * (ALPHA / 2.0 - float(r < lo)), 0.0025, 0.25))
                new_hi = float(np.clip(a_hi + gamma * (ALPHA / 2.0 - float(r > hi)), 0.0025, 0.25))
                self.aci_asym[name] = [new_lo, new_hi]

        x = torch.tensor([[(r - self.mu) / self.sd]], dtype=torch.float32)
        self.h = 0.2 * self.h + torch.tanh(self.W @ self.h.T + self.U @ x.T).T
        self.n_seen += 1
        if item["state"] is not None:
            self.residuals.append(r)
            self.states.append(item["state"])
            self.times.append(issued_ns)
        self.last_maturity = issued_ns

    def issue(self, now_ns, prediction, evaluate):
        now_ns = int(now_ns)
        q = (self.h[0] / torch.linalg.norm(self.h[0]).clamp_min(1e-12)).clone() if self.n_seen else None
        item = {"state": q, "intervals": {}}
        values = {}
        if evaluate:
            rb = np.asarray(self.residuals, dtype=float)
            absrb = np.abs(rb)
            n = len(rb)
            tt = np.asarray(self.times, dtype=np.int64)
            need_res = any(s["kind"] == "rescp_sym" for s in self.specs)
            if need_res:
                rt = torch.as_tensor(rb, dtype=torch.float32)
                linear = torch.arange(1, n + 1, dtype=torch.float32)
                statebuf = torch.stack(list(self.states))
                cos = statebuf @ q

            for spec in self.specs:
                name = spec["name"]
                kind = spec["kind"]
                if kind == "swcp_sym":
                    z = float(np.quantile(absrb, 1.0 - ALPHA))
                    lo, hi = -z, z
                elif kind == "aci_asym":
                    a_lo, a_hi = self.aci_asym[name]
                    # Finite-sample adjusted tail quantile levels matching symmetric ACI convention
                    p_hi = min(1.0, np.ceil((n + 1) * (1.0 - a_hi)) / n)
                    p_lo = max(0.0, 1.0 - min(1.0, np.ceil((n + 1) * (1.0 - a_lo)) / n))
                    lo = float(np.quantile(rb, p_lo))
                    hi = float(np.quantile(rb, p_hi))
                    if lo > hi:
                        mid = 0.5 * (lo + hi)
                        lo, hi = mid, mid
                elif kind == "nexcp_asym":
                    lam = spec["lambda"]
                    w = np.power(lam, (now_ns - tt) / TENMIN)
                    w_sum = w.sum()
                    if w_sum <= 0 or not np.isfinite(w_sum):
                        lo, hi = -np.inf, np.inf
                    else:
                        qs = weighted_quantiles_sorted(rb, w / w_sum, self.probs_asym)
                        j = int(np.argmin(qs[self.nq:] - qs[: self.nq]))
                        lo, hi = float(qs[j]), float(qs[self.nq + j])
                elif kind == "rescp_sym":
                    sim = torch.softmax(cos / spec["temperature"], dim=0)
                    weights = sim * linear
                    weights = weights / weights.sum()
                    idx = torch.multinomial(weights, self.draws, replacement=True, generator=self.generators[name])
                    samples_abs = rt[idx].abs()
                    z = float(torch.quantile(samples_abs, 1.0 - ALPHA))
                    lo, hi = -z, z
                else:
                    raise ValueError(kind)

                item["intervals"][name] = (lo, hi)
                values[name] = (prediction + lo, prediction + hi)

        self.pending[now_ns] = item
        self.last_issue = now_ns
        return values


def replay_mod6(df, target, evaluation_start, specs):
    ts = pd.DatetimeIndex(df.ts)
    ns = ts.asi8
    first = int(np.searchsorted(ns, pd.Timestamp(evaluation_start).value))
    r = (df["y_" + target] - df["p_" + target]).to_numpy()
    p = df["p_" + target].to_numpy()
    known = (np.arange(len(df)) < first) & (ns + HOUR <= ns[first])
    mu = float(r[known].mean())
    sd = float(r[known].std() + 1e-8)
    engine = Mod6Calibrators(mu, sd, specs)
    next_obs = 0
    records = []
    for k in range(len(df)):
        while next_obs < k and ns[next_obs] + HOUR <= ns[k]:
            engine.observe(ns[next_obs], r[next_obs], ns[k])
            next_obs += 1
        bounds = engine.issue(ns[k], float(p[k]), k >= first)
        if k >= first:
            row = {"ts": ts[k], "y": float(df["y_" + target].iloc[k]), "p": float(p[k])}
            for name, (lo, hi) in bounds.items():
                row[name + "_lo"] = lo
                row[name + "_hi"] = hi
            records.append(row)
    return pd.DataFrame(records)


def eval_metrics(y, lo, hi):
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    cov = ((y >= lo) & (y <= hi)).astype(float)
    w = hi - lo
    isc = w + (2.0 / ALPHA) * (np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi))
    return {
        "n": len(y),
        "coverage": float(np.mean(cov)),
        "width": float(np.mean(w)),
        "interval_score": float(np.mean(isc)),
        "lower_miss": float(np.mean(y < lo)),
        "upper_miss": float(np.mean(y > hi)),
    }


def mod6_candidates():
    specs = [{"name": "swcp_sym", "kind": "swcp_sym"}]
    specs += [{"name": f"aci_asym_{i}", "kind": "aci_asym", "gamma": v} for i, v in enumerate([0.001, 0.005, 0.01, 0.05])]
    specs += [{"name": f"nexcp_asym_{i}", "kind": "nexcp_asym", "lambda": v} for i, v in enumerate([0.95, 0.98, 0.99, 0.995, 0.999])]
    specs += [{"name": f"rescp_sym_{i}", "kind": "rescp_sym", "temperature": v} for i, v in enumerate([0.1, 0.3, 1.0, 3.0])]
    return specs


def tune_worker(args):
    torch.set_num_threads(1)
    source, model, seed, target = args
    df, first_cal, first_test, _ = original(source, model, seed)
    df = df.loc[df.split == "calib"].reset_index(drop=True)
    if source != "sim_baseline":
        df = df.loc[df.ts + pd.Timedelta(hours=1) <= first_test].reset_index(drop=True)
    first = first_cal + pd.Timedelta(days=7)
    specs = mod6_candidates()
    frame = replay_mod6(df, target, first, specs)
    y = frame["y"].to_numpy()
    out_rows = []
    for i, s in enumerate(specs):
        m = eval_metrics(y, frame[s["name"] + "_lo"], frame[s["name"] + "_hi"])
        out_rows.append({"source": source, "model": model, "seed": seed, "target": target,
                         "order": i, "name": s["name"], "kind": s["kind"], "spec": s, **m})
    return out_rows


def select_mod6_params(tune_df):
    selected = {}
    for (source, model, target), g in tune_df.groupby(["source", "model", "target"]):
        avg = g.groupby(["order", "name", "kind"], sort=False)[["coverage", "width", "interval_score"]].mean().reset_index()
        spec_map = {r["name"]: r["spec"] for _, r in g.drop_duplicates("name").iterrows()}
        chosen = {}
        fallback = {}
        for kind in ["aci_asym", "nexcp_asym", "rescp_sym"]:
            sub = avg[avg["kind"] == kind].to_dict("records")
            valid = [r for r in sub if r["coverage"] >= 0.89]
            fallback[kind] = not bool(valid)
            if valid:
                best = min(valid, key=lambda r: (r["interval_score"], r["width"], r["order"]))
            else:
                best = min(sub, key=lambda r: (-r["coverage"], r["interval_score"], r["width"], r["order"]))
            chosen[kind] = {**best, "spec": spec_map[best["name"]]}
        selected[(source, model, target)] = {
            "gamma": chosen["aci_asym"]["spec"]["gamma"],
            "lambda": chosen["nexcp_asym"]["spec"]["lambda"],
            "temperature": chosen["rescp_sym"]["spec"]["temperature"],
            "fallback": fallback,
        }
    return selected


def eval_measured_worker(args):
    torch.set_num_threads(1)
    source, model, seed, target, params = args
    df, _, first, _ = original(source, model, seed)
    specs = [
        {"name": "swcp_sym", "kind": "swcp_sym"},
        {"name": "aci_asym", "kind": "aci_asym", "gamma": params["gamma"]},
        {"name": "nexcp_asym", "kind": "nexcp_asym", "lambda": params["lambda"]},
        {"name": "rescp_sym", "kind": "rescp_sym", "temperature": params["temperature"]},
    ]
    frame = replay_mod6(df, target, first, specs)
    y = frame["y"].to_numpy()
    rows = []
    for s in specs:
        m = eval_metrics(y, frame[s["name"] + "_lo"], frame[s["name"] + "_hi"])
        rows.append({"dataset": source, "model": model, "seed": f"seed{seed}", "target": target, "method": s["name"], **m})
    return rows


def eval_sim_worker(args):
    torch.set_num_threads(1)
    cond, model, seed, target, params = args
    cid = cond["id"]
    year = cond["year"]
    cts = pd.Timestamp(cond["change_at"])
    src = BASE / "predictions" / cid / model / f"seed{seed}" / "pred.parquet"
    df = pd.read_parquet(src)
    first = pd.Timestamp(cond["evaluation_start"])
    specs = [
        {"name": "swcp_sym", "kind": "swcp_sym"},
        {"name": "aci_asym", "kind": "aci_asym", "gamma": params["gamma"]},
        {"name": "nexcp_asym", "kind": "nexcp_asym", "lambda": params["lambda"]},
        {"name": "rescp_sym", "kind": "rescp_sym", "temperature": params["temperature"]},
    ]
    frame = replay_mod6(df, target, first, specs)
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
        for s in specs:
            m = eval_metrics(y, sub[s["name"] + "_lo"], sub[s["name"] + "_hi"])
            rows.append({
                "year": year, "condition": cid, "type": cond["type"], "scale": cond["scale"],
                "model": model, "seed": f"seed{seed}", "target": target, "period": pname,
                "method": s["name"], **m
            })
    return rows


def main():
    t0 = time.time()
    # 1. Tuning jobs
    tune_jobs = []
    for source in ["kangwon", "agc1_ref"]:
        for model in MODELS:
            for seed in range(5):
                for target in ["T", "RH"]:
                    tune_jobs.append((source, model, seed, target))
    for model in ["lgbm", "gru"]:
        for seed in range(5):
            for target in ["T", "RH"]:
                tune_jobs.append(("sim_baseline", model, seed, target))

    print(f"Running {len(tune_jobs)} tuning jobs across 8 workers...", flush=True)
    tune_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(tune_worker, j) for j in tune_jobs]
        for f in as_completed(futs):
            tune_rows.extend(f.result())
    tune_df = pd.DataFrame(tune_rows)
    selected = select_mod6_params(tune_df)

    # Save selected params
    sel_serial = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in selected.items()}
    (OUT / "mod6_selected_params.json").write_text(json.dumps(sel_serial, indent=2))
    print(f"Tuning done in {time.time() - t0:.1f}s. Sim selected params:", flush=True)
    for k, v in selected.items():
        if k[0] == "sim_baseline":
            print(f"  {k}: {v}", flush=True)

    # 2. Measured evaluation
    t1 = time.time()
    m_jobs = []
    for source in ["kangwon", "agc1_ref"]:
        for model in MODELS:
            for seed in range(5):
                for target in ["T", "RH"]:
                    m_jobs.append((source, model, seed, target, selected[(source, model, target)]))
    print(f"Running {len(m_jobs)} measured evaluation jobs...", flush=True)
    m_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(eval_measured_worker, j) for j in m_jobs]):
            m_rows.extend(f.result())
    df_m = pd.DataFrame(m_rows)
    df_m.to_csv(OUT / "mod6_measured_per_run.csv", index=False)
    print(f"Measured eval done in {time.time() - t1:.1f}s.", flush=True)

    # 3. Simulation evaluation (36 change conditions)
    t2 = time.time()
    conds = json.loads((BASE / "conditions.json").read_text())
    change_conds = [c for c in conds if c["change_at"] is not None]
    s_jobs = []
    for c in change_conds:
        for model in ["lgbm", "gru"]:
            for seed in range(5):
                for target in ["T", "RH"]:
                    s_jobs.append((c, model, seed, target, selected[("sim_baseline", model, target)]))
    print(f"Running {len(s_jobs)} simulation evaluation jobs...", flush=True)
    s_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(eval_sim_worker, j) for j in s_jobs]):
            s_rows.extend(f.result())
    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(OUT / "mod6_sim_per_run.csv", index=False)
    print(f"Simulation eval done in {time.time() - t2:.1f}s. Total: {time.time() - t0:.1f}s.", flush=True)

    # 4. Combine with original methods for side-by-side comparison
    orig_m = pd.read_csv(str(data_path('additional', 'phase1/mod8_measured_per_run.csv')))
    orig_m = orig_m[orig_m["method"].isin(["swcp", "aci", "nexcp", "rescp"])].copy()
    orig_m = orig_m.rename(columns={"cov_all": "cov_pct", "width_finite_mean": "width", "is_finite_mean": "interval_score"})
    df_m["cov_pct"] = df_m["coverage"] * 100.0
    comb_m = pd.concat([
        orig_m[["dataset", "target", "method", "cov_pct", "width", "interval_score"]],
        df_m[["dataset", "target", "method", "cov_pct", "width", "interval_score"]],
    ], ignore_index=True)
    order_m = ["swcp_sym", "swcp", "aci", "aci_asym", "nexcp", "nexcp_asym", "rescp_sym", "rescp"]
    comb_m["method"] = pd.Categorical(comb_m["method"], categories=order_m, ordered=True)
    sum_m = comb_m.groupby(["dataset", "target", "method"], observed=True)[["cov_pct", "width", "interval_score"]].mean().reset_index()
    sum_m.to_csv(OUT / "mod6_measured_comparison.csv", index=False)

    orig_s = pd.read_csv(str(data_path('additional', 'phase1/mod8_sim_per_run.csv')))
    orig_s = orig_s[orig_s["method"].isin(["swcp", "aci", "nexcp", "rescp"])].copy()
    orig_s = orig_s.rename(columns={"cov_all": "cov_pct", "width_finite_mean": "width", "is_finite_mean": "interval_score"})
    df_s["cov_pct"] = df_s["coverage"] * 100.0
    df_s_main = df_s[df_s["period"].isin(["first_7d", "next_21d"])].copy()
    comb_s = pd.concat([
        orig_s[["year", "period", "target", "method", "cov_pct", "width", "interval_score"]],
        df_s_main[["year", "period", "target", "method", "cov_pct", "width", "interval_score"]],
    ], ignore_index=True)
    comb_s["method"] = pd.Categorical(comb_s["method"], categories=order_m, ordered=True)
    sum_s = comb_s.groupby(["target", "period", "method"], observed=True)[["cov_pct", "width", "interval_score"]].mean().reset_index()
    sum_s.to_csv(OUT / "mod6_sim_comparison_combined.csv", index=False)

    sum_s_yr = comb_s.groupby(["year", "target", "period", "method"], observed=True)[["cov_pct", "width", "interval_score"]].mean().reset_index()
    sum_s_yr.to_csv(OUT / "mod6_sim_comparison_by_year.csv", index=False)

    print("\n=== MOD 6: MEASURED SYM vs ASYM COMPARISON ===")
    print(sum_m.round(2).to_string(index=False))
    print("\n=== MOD 6: SIMULATION SYM vs ASYM COMPARISON (2011+2012 Combined) ===")
    print(sum_s.round(2).to_string(index=False))

    # Also print first_24h for new variants
    sum_24 = df_s[df_s["period"] == "first_24h"].groupby(["target", "method"], sort=False)[["cov_pct", "width", "interval_score", "lower_miss", "upper_miss"]].mean().reset_index()
    sum_24["lower_miss"] *= 100.0
    sum_24["upper_miss"] *= 100.0
    sum_24.to_csv(OUT / "mod6_sim_first24h_new.csv", index=False)
    print("\n=== MOD 6: NEW VARIANTS FIRST 24H ===")
    print(sum_24.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
