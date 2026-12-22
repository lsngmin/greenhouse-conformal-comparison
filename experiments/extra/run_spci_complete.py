"""Complete SPCI evaluation:
1. Equivalence verification against mod3_spci_experiment.py (tol < 1e-12)
2. Measured SPCI (LightGBM & GRU, 40 runs) + exact calendar-block bootstrap (ResCP - SPCI)
3. Basic-direction simulation SPCI (36 change + 2 baseline, 760 runs) + exact block bootstrap (ResCP - SPCI)
4. Opposite-direction simulation SPCI (36 opposite conditions, 720 runs) full metrics
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse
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
sys.path.insert(0, str(code_path("experiments/phase2_mod3")))

from engine import HOUR
from worker import original
from analyze import components, bootstrap
from mod3_spci_experiment import replay_spci as replay_spci_ref

BASE = Path(str(data_path('base', '')))
MOD3_DIR = Path(str(data_path('additional', 'phase2_mod3')))
MOD12_DIR = Path(str(data_path('additional', 'phase3_mod12')))
OUT = Path(str(data_path('spci_complete', '')))
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10
LAG = 12
DELAY_STEPS = 6
REFIT_EVERY = 36
NQ = 100
BETA_GRID = np.linspace(0.001, 0.099, NQ)
PROBS_ASYM = np.r_[BETA_GRID, (1.0 - ALPHA) + BETA_GRID]


def build_lag_dataset_fast(buf_vals):
    n = len(buf_vals)
    min_needed = LAG + DELAY_STEPS
    if n <= min_needed + 20:
        return None, None
    n_samples = n - min_needed + 1
    # Vectorized stride view matching exact loop in mod3_spci_experiment.py
    arr = np.asarray(buf_vals, dtype=np.float32)
    idx = np.arange(n_samples)[:, None] + np.arange(LAG)[None, :]
    X = arr[idx]
    y = arr[min_needed - 1 : n]
    return X, y


def weighted_quantiles_fast(v_sorted, w_sorted, probs):
    cdf = np.cumsum(w_sorted)
    cdf /= cdf[-1]
    return np.interp(probs, cdf, v_sorted)


def replay_spci_fast(df, target, evaluation_start, window=2000):
    """Mathematically identical to mod3_spci_experiment.replay_spci, faster via batched apply & pre-sorted train_y."""
    ts = pd.DatetimeIndex(df.ts)
    ns = ts.asi8
    first = int(np.searchsorted(ns, pd.Timestamp(evaluation_start).value))
    y_all = df["y_" + target].to_numpy(dtype=float)
    p_all = df["p_" + target].to_numpy(dtype=float)
    r_all = y_all - p_all

    # Precompute confirmed residual buffer state at every k via pointer
    n_total = len(df)
    n_eval = n_total - first
    lo_out = np.empty(n_eval, dtype=float)
    hi_out = np.empty(n_eval, dtype=float)

    # Track confirmed count at each k
    confirmed_end = np.empty(n_total, dtype=np.int64)
    next_obs = 0
    for k in range(n_total):
        while next_obs < k and ns[next_obs] + HOUR <= ns[k]:
            next_obs += 1
        confirmed_end[k] = next_obs

    # Process evaluation steps in blocks of REFIT_EVERY
    for blk_start in range(0, n_eval, REFIT_EVERY):
        blk_end = min(blk_start + REFIT_EVERY, n_eval)
        k0 = first + blk_start
        c0 = int(confirmed_end[k0])
        rb0 = r_all[max(0, c0 - window) : c0]
        X_tr, y_tr = build_lag_dataset_fast(rb0)

        rf = None
        if X_tr is not None:
            rf = RandomForestRegressor(
                n_estimators=50,
                max_depth=8,
                min_samples_leaf=10,
                random_state=0,
                n_jobs=1,
            )
            rf.fit(X_tr, y_tr)
            order = np.argsort(y_tr, kind="mergesort")
            train_y_sorted = y_tr[order]
            train_leaves = rf.apply(X_tr)[order]  # (n_train, n_trees)
            n_train, n_trees = train_leaves.shape

            # Precompute per-tree leaf inverse counts and sparse CSR-like lookup
            max_node = int(train_leaves.max()) + 1
            # For each tree t, build dict leaf_id -> (row_indices, inv_count)
            tree_maps = []
            for t in range(n_trees):
                col = train_leaves[:, t]
                u_leaves, inv_idx, counts = np.unique(col, return_inverse=True, return_counts=True)
                # Group row indices by unique leaf
                sort_u = np.argsort(inv_idx, kind="mergesort")
                splits = np.cumsum(counts)[:-1]
                groups = np.split(sort_u, splits)
                tree_maps.append({int(lv): (grp, 1.0 / float(cnt)) for lv, grp, cnt in zip(u_leaves, groups, counts)})

            # Batch rf.apply for all valid steps in this block
            valid_offsets = []
            X_test_rows = []
            for idx in range(blk_start, blk_end):
                k = first + idx
                ck = int(confirmed_end[k])
                if ck - max(0, ck - window) >= LAG:
                    valid_offsets.append(idx)
                    X_test_rows.append(r_all[ck - LAG : ck].astype(np.float32))

            test_leaves_map = {}
            if X_test_rows:
                X_blk = np.vstack(X_test_rows)
                tl_blk = rf.apply(X_blk)
                for pos, idx in enumerate(valid_offsets):
                    test_leaves_map[idx] = tl_blk[pos]

            for idx in range(blk_start, blk_end):
                k = first + idx
                if idx in test_leaves_map:
                    tl = test_leaves_map[idx]
                    w = np.zeros(n_train, dtype=np.float64)
                    for t in range(n_trees):
                        entry = tree_maps[t].get(int(tl[t]))
                        if entry is not None:
                            grp, inv_c = entry
                            w[grp] += inv_c
                    w_sum = w.sum()
                    if w_sum > 0.0:
                        qs = weighted_quantiles_fast(train_y_sorted, w / w_sum, PROBS_ASYM)
                        j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                        lo, hi = float(qs[j]), float(qs[NQ + j])
                    else:
                        ck = int(confirmed_end[k])
                        rb = r_all[max(0, ck - window) : ck]
                        qs = np.quantile(rb, PROBS_ASYM)
                        j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                        lo, hi = float(qs[j]), float(qs[NQ + j])
                else:
                    ck = int(confirmed_end[k])
                    rb = r_all[max(0, ck - window) : ck]
                    qs = np.quantile(rb, PROBS_ASYM)
                    j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                    lo, hi = float(qs[j]), float(qs[NQ + j])
                lo_out[idx] = p_all[k] + lo
                hi_out[idx] = p_all[k] + hi
        else:
            for idx in range(blk_start, blk_end):
                k = first + idx
                ck = int(confirmed_end[k])
                rb = r_all[max(0, ck - window) : ck]
                qs = np.quantile(rb, PROBS_ASYM)
                j = int(np.argmin(qs[NQ:] - qs[:NQ]))
                lo_out[idx] = p_all[k] + float(qs[j])
                hi_out[idx] = p_all[k] + float(qs[NQ + j])

    return ts[first:], y_all[first:], lo_out, hi_out


def eval_metrics_full(y, lo, hi):
    cov = ((y >= lo) & (y <= hi)).astype(float)
    w = hi - lo
    isc = w + (2.0 / ALPHA) * (np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi))
    return {
        "cov": float(np.mean(cov)) * 100.0,
        "width": float(np.mean(w)),
        "is": float(np.mean(isc)),
        "width_fin": float(np.mean(w)),
        "is_fin": float(np.mean(isc)),
        "unb_pct": 0.0,
        "lower_miss": float(np.mean(y < lo)) * 100.0,
        "upper_miss": float(np.mean(y > hi)) * 100.0,
    }


def spci_components_from_arrays(y, lo, hi):
    width = hi - lo
    score = width + 20.0 * np.maximum(lo - y, 0.0) + 20.0 * np.maximum(y - hi, 0.0)
    return np.stack([((y >= lo) & (y <= hi)).astype(float), width, score], axis=1)


def test_equivalence():
    print("Testing mathematical equivalence against mod3_spci_experiment.replay_spci...", flush=True)
    df, _, first, _ = original("kangwon", "lgbm", 0)
    t0 = time.time()
    ts1, y1, lo1, hi1 = replay_spci_ref(df, "T", first)
    t_ref = time.time() - t0
    t0 = time.time()
    ts2, y2, lo2, hi2 = replay_spci_fast(df, "T", first)
    t_fast = time.time() - t0
    assert ts1.equals(ts2)
    diff_lo = float(np.max(np.abs(lo1 - lo2)))
    diff_hi = float(np.max(np.abs(hi1 - hi2)))
    print(f"  Measured kangwon/lgbm/s0/T: ref={t_ref:.2f}s, fast={t_fast:.2f}s (speedup={t_ref/t_fast:.2f}x), max_diff=({diff_lo:.2e}, {diff_hi:.2e})", flush=True)
    assert diff_lo < 1e-10 and diff_hi < 1e-10

    conds = json.loads((BASE / "conditions.json").read_text())
    c0 = [c for c in conds if c["change_at"] is not None][0]
    df_s = pd.read_parquet(BASE / "predictions" / c0["id"] / "lgbm" / "seed0" / "pred.parquet")
    t0 = time.time()
    ts1, y1, lo1, hi1 = replay_spci_ref(df_s, "RH", pd.Timestamp(c0["evaluation_start"]))
    t_ref = time.time() - t0
    t0 = time.time()
    ts2, y2, lo2, hi2 = replay_spci_fast(df_s, "RH", pd.Timestamp(c0["evaluation_start"]))
    t_fast = time.time() - t0
    diff_lo = float(np.max(np.abs(lo1 - lo2)))
    diff_hi = float(np.max(np.abs(hi1 - hi2)))
    print(f"  Sim {c0['id']}/lgbm/s0/RH: ref={t_ref:.2f}s, fast={t_fast:.2f}s (speedup={t_ref/t_fast:.2f}x), max_diff=({diff_lo:.2e}, {diff_hi:.2e})", flush=True)
    assert diff_lo < 1e-10 and diff_hi < 1e-10
    print("Equivalence test PASSED!", flush=True)


def run_measured_job(args):
    source, model, seed, target = args
    df, _, first, _ = original(source, model, seed)
    ts, y, lo, hi = replay_spci_fast(df, target, first)
    m = eval_metrics_full(y, lo, hi)
    comp = spci_components_from_arrays(y, lo, hi)
    return (source, model, seed, target, ts, comp, m)


def run_sim_job(args):
    cid, pred_path, eval_start, target = args
    df = pd.read_parquet(pred_path)
    ts, y, lo, hi = replay_spci_fast(df, target, pd.Timestamp(eval_start))
    comp = spci_components_from_arrays(y, lo, hi)
    return (cid, pred_path, target, ts, y, lo, hi, comp)


def run_opp_job(args):
    cond, model, seed, target = args
    cid = cond["id"]
    year = cond["year"]
    cts = pd.Timestamp(cond["change_at"])
    pred_path = MOD12_DIR / "predictions" / cid / model / f"seed{seed}" / "pred.parquet"
    df = pd.read_parquet(pred_path)
    ts, y, lo, hi = replay_spci_fast(df, target, pd.Timestamp(cond["evaluation_start"]))
    p_all = df.loc[df.ts >= pd.Timestamp(cond["evaluation_start"]), "p_" + target].to_numpy(dtype=float)
    periods = {
        "first_24h": (ts >= cts) & (ts < cts + pd.Timedelta(hours=24)),
        "first_7d": (ts >= cts) & (ts < cts + pd.Timedelta(days=7)),
        "next_21d": (ts >= cts + pd.Timedelta(days=7)) & (ts < cts + pd.Timedelta(days=28)),
    }
    rows = []
    for pname, mask in periods.items():
        m = eval_metrics_full(y[mask], lo[mask], hi[mask])
        res_mean = float(np.mean(y[mask] - p_all[mask]))
        rows.append({
            "year": year, "condition": cid, "type": cond["type"], "scale": cond["scale"],
            "model": model, "seed": f"seed{seed}", "target": target, "period": pname,
            "method": "spci", "res_mean": res_mean,
            "cov": m["cov"], "width_fin": m["width_fin"], "is_fin": m["is_fin"],
            "unb_pct": m["unb_pct"], "lower_miss": m["lower_miss"], "upper_miss": m["upper_miss"],
        })
    return rows


def run_all(workers=40):
    t_start = time.time()

    # 1. Measured SPCI + Bootstrap
    print(f"\n[1/3] Running Measured SPCI (40 jobs, {workers} workers)...", flush=True)
    m_jobs = [(ds, m, s, t) for ds in ["kangwon", "agc1_ref"] for m in ["lgbm", "gru"] for s in range(5) for t in ["T", "RH"]]
    m_results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(run_measured_job, j) for j in m_jobs]):
            source, model, seed, target, ts, comp, m = f.result()
            m_results[(source, model, seed, target)] = (ts, comp, m)

    # Verify against mod3_spci_measured_per_run.csv
    ref_m = pd.read_csv(MOD3_DIR / "mod3_spci_measured_per_run.csv")
    ref_m = ref_m[ref_m["model"].isin(["lgbm", "gru"])]
    max_cov_diff = 0.0
    max_is_diff = 0.0
    for _, r in ref_m.iterrows():
        s = int(r["seed"].replace("seed", ""))
        _, _, m = m_results[(r["dataset"], r["model"], s, r["target"])]
        max_cov_diff = max(max_cov_diff, abs(m["cov"] - r["cov"]))
        max_is_diff = max(max_is_diff, abs(m["is"] - r["is"]))
    print(f"  Measured verification vs mod3_spci_measured_per_run.csv: max_cov_diff={max_cov_diff:.2e}, max_is_diff={max_is_diff:.2e}", flush=True)
    assert max_cov_diff < 1e-9 and max_is_diff < 1e-9

    # Compute measured calendar-block bootstrap (ResCP - SPCI, ACI - SPCI, SWCP - SPCI)
    m_boot_rows = []
    for source in ["kangwon", "agc1_ref"]:
        for model in ["lgbm", "gru"]:
            for target in ["T", "RH"]:
                fs = [pd.read_parquet(BASE / "intervals" / source / model / f"seed{s}" / target / "raw.parquet").set_index("ts") for s in range(5)]
                idx = fs[0].index
                grid = pd.date_range(idx.min(), idx.max(), freq="10min")
                assert idx.isin(grid).all()

                v_rescp = np.stack([components(f, "rescp") for f in fs]).mean(axis=0)
                v_aci = np.stack([components(f, "aci") for f in fs]).mean(axis=0)
                v_swcp = np.stack([components(f, "swcp") for f in fs]).mean(axis=0)
                spci_comps = []
                for s in range(5):
                    ts_s, comp_s, _ = m_results[(source, model, s, target)]
                    assert ts_s.equals(idx)
                    spci_comps.append(comp_s)
                v_spci = np.stack(spci_comps).mean(axis=0)

                cols = [v_spci, v_rescp - v_spci, v_aci - v_spci, v_swcp - v_spci]
                names = (
                    [f"spci_{k}" for k in ["coverage", "width", "interval_score"]]
                    + [f"rescp_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                    + [f"aci_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                    + [f"swcp_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                )
                calendar = pd.DataFrame(np.concatenate(cols, axis=1), index=idx).reindex(grid).to_numpy()
                m_boot_rows.extend(bootstrap(calendar, names, dict(condition=source, model=model, target=target, period="all"), observed=grid.isin(idx)))
    df_m_boot = pd.DataFrame(m_boot_rows)
    df_m_boot.to_csv(OUT / "measured_spci_block_uncertainty.csv", index=False)
    print(f"  Measured SPCI + bootstrap done in {time.time() - t_start:.1f}s.", flush=True)

    # 2. Basic-direction Simulation SPCI (36 change + 2 baseline = 38 conditions x 20 = 760 jobs)
    t1 = time.time()
    conds = json.loads((BASE / "conditions.json").read_text())
    sim_jobs = []
    for c in conds:
        cid = c["id"]
        for model in ["lgbm", "gru"]:
            for seed in range(5):
                pred_path = str(BASE / "predictions" / cid / model / f"seed{seed}" / "pred.parquet")
                for target in ["T", "RH"]:
                    sim_jobs.append((cid, model, seed, target, pred_path, c["evaluation_start"]))
    print(f"\n[2/3] Running Basic-Direction Simulation SPCI ({len(sim_jobs)} jobs, {workers} workers)...", flush=True)

    def _run_sim_wrapped(j):
        cid, model, seed, target, pred_path, eval_start = j
        _, _, _, ts, y, lo, hi, comp = run_sim_job((cid, pred_path, eval_start, target))
        return (cid, model, seed, target, ts, y, lo, hi, comp)

    # Save per-condition results in memory (760 * 5000 * 3 * 8B ~ 90MB total, tiny!)
    s_results = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_sim_job, (j[0], j[4], j[5], j[3])) for j in sim_jobs]
        fut_to_meta = {f: j for f, j in zip(futs, sim_jobs)}
        for f in as_completed(futs):
            j = fut_to_meta[f]
            cid, model, seed, target = j[0], j[1], j[2], j[3]
            _, _, _, ts, y, lo, hi, comp = f.result()
            s_results[(cid, model, seed, target)] = (ts, comp, y, lo, hi)
            done += 1
            if done % 150 == 0 or done == len(sim_jobs):
                print(f"  Basic sim progress: {done}/{len(sim_jobs)} ({time.time()-t1:.1f}s)", flush=True)

    # Verify against mod3_spci_sim_per_run.csv
    ref_s = pd.read_csv(MOD3_DIR / "mod3_spci_sim_per_run.csv")
    cond_map = {c["id"]: c for c in conds}
    max_cov_diff = 0.0
    max_is_diff = 0.0
    for _, r in ref_s.iterrows():
        cid = r["condition"]
        s = int(r["seed"].replace("seed", ""))
        cts = pd.Timestamp(cond_map[cid]["change_at"])
        ts, _, y, lo, hi = s_results[(cid, r["model"], s, r["target"])]
        if r["period"] == "first_7d":
            mask = (ts >= cts) & (ts < cts + pd.Timedelta(days=7))
        elif r["period"] == "next_21d":
            mask = (ts >= cts + pd.Timedelta(days=7)) & (ts < cts + pd.Timedelta(days=28))
        else:
            mask = (ts >= cts) & (ts < cts + pd.Timedelta(hours=24))
        m = eval_metrics_full(y[mask], lo[mask], hi[mask])
        max_cov_diff = max(max_cov_diff, abs(m["cov"] - r["cov"]))
        max_is_diff = max(max_is_diff, abs(m["is"] - r["is"]))
    print(f"  Basic sim verification vs mod3_spci_sim_per_run.csv: max_cov_diff={max_cov_diff:.2e}, max_is_diff={max_is_diff:.2e}", flush=True)
    assert max_cov_diff < 1e-9 and max_is_diff < 1e-9

    # Compute exact paired block bootstrap (ResCP - SPCI and DiD) matching analyze.py
    p_boot_rows = []
    for c in conds:
        if not c["scale"]:
            continue
        change = pd.Timestamp(c["change_at"])
        cid = c["id"]
        base = f"{c['year']}_baseline"
        for model in ["lgbm", "gru"]:
            for target in ["T", "RH"]:
                fs = [pd.read_parquet(BASE / "intervals" / cid / model / f"seed{s}" / target / "raw.parquet").set_index("ts") for s in range(5)]
                bs = [pd.read_parquet(BASE / "intervals" / base / model / f"seed{s}" / target / "raw.parquet").set_index("ts").loc[fs[0].index] for s in range(5)]
                idx = fs[0].index

                v_rescp = np.stack([components(f, "rescp") for f in fs]).mean(axis=0)
                b_rescp = np.stack([components(b, "rescp") for b in bs]).mean(axis=0)

                spci_f_list, spci_b_list = [], []
                for s in range(5):
                    ts_f, comp_f, _, _, _ = s_results[(cid, model, s, target)]
                    assert ts_f.equals(idx)
                    spci_f_list.append(comp_f)
                    ts_b, comp_b, _, _, _ = s_results[(base, model, s, target)]
                    df_b_comp = pd.DataFrame(comp_b, index=ts_b).loc[idx].to_numpy()
                    spci_b_list.append(df_b_comp)
                v_spci = np.stack(spci_f_list).mean(axis=0)
                b_spci = np.stack(spci_b_list).mean(axis=0)

                for period, mask in [
                    ("early", (idx >= change) & (idx < change + pd.Timedelta(days=7))),
                    ("late", (idx >= change + pd.Timedelta(days=7)) & (idx < change + pd.Timedelta(days=28))),
                ]:
                    spci_delta = v_spci[mask] - b_spci[mask]
                    adv = v_rescp[mask] - v_spci[mask]
                    did = adv - (b_rescp[mask] - b_spci[mask])
                    cols = [spci_delta, adv, did]
                    names = (
                        [f"spci_change_minus_baseline_{k}" for k in ["coverage", "width", "interval_score"]]
                        + [f"rescp_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                        + [f"rescp_minus_spci_change_minus_baseline_{k}" for k in ["coverage", "width", "interval_score"]]
                    )
                    p_boot_rows.extend(bootstrap(np.concatenate(cols, axis=1), names, dict(condition=cid, model=model, target=target, period=period)))
    df_p_boot = pd.DataFrame(p_boot_rows)
    df_p_boot.to_csv(OUT / "paired_spci_block_uncertainty.csv", index=False)
    print(f"  Basic sim SPCI + bootstrap done in {time.time() - t1:.1f}s.", flush=True)

    # Free memory before step 3
    s_results.clear()

    # 3. Opposite-direction Simulation SPCI (36 opposite conditions x 20 = 720 jobs)
    t2 = time.time()
    opp_conds = json.loads((MOD12_DIR / "conditions_opp.json").read_text())
    opp_jobs = [(c, m, s, t) for c in opp_conds for m in ["lgbm", "gru"] for s in range(5) for t in ["T", "RH"]]
    print(f"\n[3/3] Running Opposite-Direction Simulation SPCI ({len(opp_jobs)} jobs, {workers} workers)...", flush=True)
    opp_rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(run_opp_job, j) for j in opp_jobs]):
            opp_rows.extend(f.result())
            done += 1
            if done % 150 == 0 or done == len(opp_jobs):
                print(f"  Opposite sim progress: {done}/{len(opp_jobs)} ({time.time()-t2:.1f}s)", flush=True)

    df_opp = pd.DataFrame(opp_rows)
    df_opp.to_csv(OUT / "spci_opp_per_run.csv", index=False)
    sum_opp = df_opp.groupby(["target", "period", "method"], sort=False)[
        ["cov", "width_fin", "is_fin", "unb_pct", "lower_miss", "upper_miss", "res_mean"]
    ].mean().reset_index()
    sum_opp.to_csv(OUT / "spci_opp_summary.csv", index=False)

    print(f"\nALL DONE in {time.time() - t_start:.1f}s!", flush=True)
    print("\n=== SUMMARY 1: MEASURED BOOTSTRAP (ResCP - SPCI, block=144) ===")
    m144 = df_m_boot[(df_m_boot.block_grid_positions == 144) & (df_m_boot.contrast.str.startswith("rescp_minus_spci_"))]
    for (tgt, con), g in m144.groupby(["target", "contrast"]):
        print(f"  {tgt} | {con}: below_0={(g.ci_high < 0).sum()}/{len(g)}, above_0={(g.ci_low > 0).sum()}/{len(g)}, cross_0={((g.ci_low <= 0) & (g.ci_high >= 0)).sum()}/{len(g)}")

    print("\n=== SUMMARY 2: BASIC SIM BOOTSTRAP (ResCP - SPCI, block=144) ===")
    p144 = df_p_boot[(df_p_boot.block_grid_positions == 144) & (df_p_boot.contrast.isin(["rescp_minus_spci_coverage", "rescp_minus_spci_width", "rescp_minus_spci_interval_score"]))]
    for (per, tgt, con), g in p144.groupby(["period", "target", "contrast"]):
        print(f"  {per:5s} | {tgt:2s} | {con}: below_0={(g.ci_high < 0).sum()}/{len(g)}, above_0={(g.ci_low > 0).sum()}/{len(g)}, cross_0={((g.ci_low <= 0) & (g.ci_high >= 0)).sum()}/{len(g)}")

    print("\n=== SUMMARY 3: OPPOSITE-DIRECTION SPCI (2011+2012 Combined) ===")
    print(sum_opp.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    if not args.skip_test:
        test_equivalence()
    if not args.test_only:
        run_all(workers=args.workers)
