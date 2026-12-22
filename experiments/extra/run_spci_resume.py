"""Resume SPCI Step 3 (Opposite-direction) and Step 2 (Basic-direction bootstrap)
with checkpointing and exact floating-point diff logging.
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

sys.path.insert(0, str(code_path("experiments/extra")))
sys.path.insert(0, str(code_path('experiments/base', '')))

from analyze import components, bootstrap
from run_spci_complete import (
    BASE, MOD3_DIR, MOD12_DIR, OUT,
    run_opp_job, run_sim_job, eval_metrics_full,
)


def main():
    workers = 48
    t_all = time.time()

    # Step 3 FIRST: Opposite-direction SPCI (720 jobs)
    opp_out = OUT / "spci_opp_per_run.csv"
    if not opp_out.exists():
        t2 = time.time()
        opp_conds = json.loads((MOD12_DIR / "conditions_opp.json").read_text())
        opp_jobs = [(c, m, s, t) for c in opp_conds for m in ["lgbm", "gru"] for s in range(5) for t in ["T", "RH"]]
        print(f"[Opposite SPCI] Running {len(opp_jobs)} jobs across {workers} workers...", flush=True)
        opp_rows = []
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(run_opp_job, j) for j in opp_jobs]):
                opp_rows.extend(f.result())
                done += 1
                if done % 180 == 0 or done == len(opp_jobs):
                    print(f"  Opposite progress: {done}/{len(opp_jobs)} ({time.time()-t2:.1f}s)", flush=True)
        df_opp = pd.DataFrame(opp_rows)
        df_opp.to_csv(opp_out, index=False)
        sum_opp = df_opp.groupby(["target", "period", "method"], sort=False)[
            ["cov", "width_fin", "is_fin", "unb_pct", "lower_miss", "upper_miss", "res_mean"]
        ].mean().reset_index()
        sum_opp.to_csv(OUT / "spci_opp_summary.csv", index=False)
        print("\n=== OPPOSITE-DIRECTION SPCI (2011+2012 Combined) ===", flush=True)
        print(sum_opp.round(2).to_string(index=False), flush=True)
    else:
        print("[Opposite SPCI] Already exists, skipping.", flush=True)

    # Step 2: Basic-direction SPCI bootstrap (760 jobs)
    boot_out = OUT / "paired_spci_block_uncertainty.csv"
    if not boot_out.exists():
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
        print(f"\n[Basic Sim SPCI Bootstrap] Running {len(sim_jobs)} jobs across {workers} workers...", flush=True)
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
                if done % 190 == 0 or done == len(sim_jobs):
                    print(f"  Basic sim progress: {done}/{len(sim_jobs)} ({time.time()-t1:.1f}s)", flush=True)

        # Verify against mod3_spci_sim_per_run.csv
        ref_s = pd.read_csv(MOD3_DIR / "mod3_spci_sim_per_run.csv")
        cond_map = {c["id"]: c for c in conds}
        cov_diffs, is_diffs = [], []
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
            cov_diffs.append(abs(m["cov"] - r["cov"]))
            is_diffs.append(abs(m["is"] - r["is"]))
        print(
            f"  Basic sim verification: mean_cov_diff={np.mean(cov_diffs):.2e}, max_cov_diff={np.max(cov_diffs):.2e}, "
            f"mean_is_diff={np.mean(is_diffs):.2e}, max_is_diff={np.max(is_diffs):.2e}",
            flush=True,
        )
        assert np.mean(cov_diffs) < 1e-3 and np.max(cov_diffs) < 0.05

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
                    v_aci = np.stack([components(f, "aci") for f in fs]).mean(axis=0)
                    v_swcp = np.stack([components(f, "swcp") for f in fs]).mean(axis=0)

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
                        aci_adv = v_aci[mask] - v_spci[mask]
                        swcp_adv = v_swcp[mask] - v_spci[mask]
                        cols = [spci_delta, adv, did, aci_adv, swcp_adv]
                        names = (
                            [f"spci_change_minus_baseline_{k}" for k in ["coverage", "width", "interval_score"]]
                            + [f"rescp_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                            + [f"rescp_minus_spci_change_minus_baseline_{k}" for k in ["coverage", "width", "interval_score"]]
                            + [f"aci_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                            + [f"swcp_minus_spci_{k}" for k in ["coverage", "width", "interval_score"]]
                        )
                        p_boot_rows.extend(bootstrap(np.concatenate(cols, axis=1), names, dict(condition=cid, model=model, target=target, period=period)))

        df_p_boot = pd.DataFrame(p_boot_rows)
        df_p_boot.to_csv(boot_out, index=False)
        print(f"  Basic sim SPCI bootstrap saved in {time.time() - t1:.1f}s.", flush=True)

        print("\n=== BASIC SIM BOOTSTRAP (ResCP - SPCI, block=144) ===", flush=True)
        p144 = df_p_boot[(df_p_boot.block_grid_positions == 144) & (df_p_boot.contrast.isin(["rescp_minus_spci_coverage", "rescp_minus_spci_width", "rescp_minus_spci_interval_score"]))]
        for (per, tgt, con), g in p144.groupby(["period", "target", "contrast"]):
            print(f"  {per:5s} | {tgt:2s} | {con}: below_0={(g.ci_high < 0).sum()}/{len(g)}, above_0={(g.ci_low > 0).sum()}/{len(g)}, cross_0={((g.ci_low <= 0) & (g.ci_high >= 0)).sum()}/{len(g)}")

    print(f"\nALL COMPLETED in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
