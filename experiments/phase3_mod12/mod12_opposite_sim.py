"""Modification 12: Opposite-direction control setting changes using GreenLight-Gym.

Branches from existing common baseline snapshots (branches/{year}_{md}.pkl) to test:
  - temp_down (scale 1, 2): heating & temp-ventilation setpoints -1°C, -2°C
  - hum_up    (scale 1, 2): RH ventilation threshold 90%, 95% (up from 85%)
  - comb_opp  (scale 1, 2): both applied simultaneously

All trajectories are saved to scratch/phase3_mod12/trajectories/ without modifying original outputs.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import casadi
import numpy as np
import pandas as pd

sys.path.insert(0, str(code_path('experiments/base', '')))
sys.path.insert(0, str(code_path('experiments/simulation', '')))
from calendar_adapter import synchronize_clock
from sim_common import ctx_of, record

BASE = Path(str(data_path('base', '')))
OUT = Path(str(data_path('additional', 'phase3_mod12')))
TRAJ_DIR = OUT / "trajectories"
TRAJ_DIR.mkdir(parents=True, exist_ok=True)


def load_snapshot(path):
    with casadi.global_pickle_context():
        pass
    with casadi.global_unpickle_context():
        return pickle.loads(Path(path).read_bytes())


def step_opp(env, ctl, rb, start, change, typ, scale):
    now = synchronize_clock(env, start)
    changed = scale > 0 and now >= change
    delta = -scale if changed and typ in ["temp_down", "comb_opp"] else 0
    ctl.temp_setpoint_day = rb["temp_setpoint_day"] + delta
    ctl.temp_setpoint_night = rb["temp_setpoint_night"] + delta
    ctl.rh_max = 85 + 5 * scale if changed and typ in ["hum_up", "comb_opp"] else 85
    u = ctl.predict(ctx_of(env))
    _, _, term, trunc, info = env.step(u.astype(np.float32))
    assert not term and not trunc, ("early_simulation_termination", now)
    at = synchronize_clock(env, start)
    row = record(env, ctl)
    row.update(
        ts=at,
        action_at=now,
        changed_action=changed,
        applied_heat_day=ctl.temp_setpoint_day,
        applied_heat_night=ctl.temp_setpoint_night,
        applied_rh=ctl.rh_max,
    )
    row.update({f"x_{i}": float(v) for i, v in enumerate(env.x)})
    row.update({f"u_{i}": float(v) for i, v in enumerate(env.u)})
    row.update({k: float(info[k]) for k in ["heat_cost", "elec_cost", "co2_cost", "revenue", "profit"]})
    assert np.isfinite(env.x).all()
    return row


def run_one(cond):
    cid = cond["id"]
    dest = TRAJ_DIR / f"{cid}.parquet"
    if dest.exists():
        return {"id": cid, "status": "cached"}
    t0 = time.time()
    year = cond["year"]
    start = pd.Timestamp(f"{year}-08-14")
    change = pd.Timestamp(cond["change_at"])
    end = pd.Timestamp(cond["evaluation_end"]) + pd.Timedelta(minutes=50)

    snap_path = BASE / "branches" / f"{year}_{change:%m-%d}.pkl"
    env, ctl, rb, rows = load_snapshot(snap_path)
    while synchronize_clock(env, start) < end:
        rows.append(step_opp(env, ctl, rb, start, change, cond["type"], cond["scale"]))
    df = pd.DataFrame(rows).set_index("ts")
    assert df.index[-1] == end
    assert df.index.is_unique and np.all(np.diff(df.index.asi8) == 600_000_000_000)
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    df.to_parquet(dest)
    env.close()
    return {"id": cid, "status": "ok", "n": len(df), "seconds": round(time.time() - t0, 1)}


def build_conditions():
    conds = []
    for year in [2011, 2012]:
        for md, end_md in [("11-09", "12-07"), ("11-16", "12-14"), ("11-23", "12-21")]:
            for typ in ["temp_down", "hum_up", "comb_opp"]:
                for scale in [1, 2]:
                    conds.append({
                        "id": f"{year}_{md}_{typ}_{scale}",
                        "year": year,
                        "change_at": f"{year}-{md}",
                        "type": typ,
                        "scale": scale,
                        "evaluation_start": f"{year}-11-02",
                        "evaluation_end": f"{year}-{end_md}",
                    })
    return conds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-one", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    conds = build_conditions()
    (OUT / "conditions_opp.json").write_text(json.dumps(conds, indent=2))
    if args.test_one:
        # Test most extreme opposite condition: 2011_11-09_comb_opp_2 (-2C, RH 95%)
        c = [x for x in conds if x["id"] == "2011_11-09_comb_opp_2"][0]
        res = run_one(c)
        print("TEST RESULT:", res, flush=True)
        return

    t0 = time.time()
    print(f"Simulating {len(conds)} opposite-direction trajectories with {args.workers} workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(run_one, c) for c in conds]):
            r = f.result()
            results.append(r)
    print(f"All {len(results)} trajectories done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
