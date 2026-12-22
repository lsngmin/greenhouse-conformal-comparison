"""
샘플 생성: data/splits/{name}.parquet -> data/samples/{name}_samples.npz

입력  X[i] : 과거 W=6 스텝(t-50min .. t, 끝 포함) x 9변수  -> (N, 6, 9)
타깃  y[i] : [T_in_max1h, RH_in_max1h] at t                -> (N, 2)
          T_in_max1h = max(T_in[t+10min .. t+60min]) (splits 파일에 이미 계산되어 있음)
유효  입력 54개 값과 타깃 2개 값이 모두 NaN 아님. 대치 없음.
분할  splits 파일의 split 컬럼 그대로 (train / calib / test)

실행: python make_samples.py --data ~/cp/data --out ~/cp/data/samples
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

INP = ["T_in", "RH_in", "T_out", "RH_out", "WS_out", "Light_out", "Vent", "hour_sin", "hour_cos"]
TGT = ["T_in_max1h", "RH_in_max1h"]
W = 6
STEP = pd.Timedelta(minutes=10)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    # 격자 검사: 10분 연속, 중복 없음
    d = np.diff(df.index.values).astype("timedelta64[m]").astype(int)
    assert (d == 10).all(), f"10분 격자 아님: unique diffs={np.unique(d)}"
    assert df.index.is_unique
    missing = [c for c in INP + TGT + ["split"] if c not in df.columns]
    assert not missing, f"컬럼 없음: {missing}"
    return df


def build(df: pd.DataFrame):
    Xall = df[INP].to_numpy(dtype=np.float32)          # (T, 9)
    yall = df[TGT].to_numpy(dtype=np.float32)          # (T, 2)
    T = len(df)
    # 윈도: 행 i 에 대해 Xall[i-W+1 : i+1]  (i >= W-1)
    idx = np.arange(W - 1, T)
    win = idx[:, None] + np.arange(-W + 1, 1)[None, :]  # (N, W)
    X = Xall[win]                                      # (N, W, 9)
    y = yall[idx]                                      # (N, 2)
    ts = df.index.values[idx]
    split = df["split"].to_numpy()[idx]
    valid = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(y).all(axis=1)
    return X, y, ts, split, valid, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--names", nargs="+", default=["kangwon", "agc1_ref"])
    a = ap.parse_args()
    data, out = Path(a.data).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    meta_all = {}
    for name in a.names:
        df = load(data / f"{name}.parquet")
        X, y, ts, split, valid, idx = build(df)

        # splits 파일의 valid 컬럼과 대조 (있을 때만)
        if "valid" in df.columns:
            v_file = df["valid"].to_numpy()[idx].astype(bool)
            mism = int((v_file != valid).sum())
            print(f"[{name}] valid 재계산 vs 파일: 불일치 {mism}행")
            if mism:
                bad = np.where(v_file != valid)[0][:10]
                print("   예:", [(str(ts[b])[:16], bool(v_file[b]), bool(valid[b])) for b in bad])

        labels = [s for s in ["train", "calib", "test"] if s in set(split)]
        unknown = set(split) - set(labels) - {None, "", np.nan}
        unknown = {u for u in unknown if isinstance(u, str)}
        assert not unknown, f"알 수 없는 split 라벨: {unknown}"

        arrays, meta = {}, {"inputs": INP, "targets": TGT, "window": W, "splits": {}}
        for s in labels:
            m = (split == s) & valid
            arrays[f"X_{s}"] = X[m]
            arrays[f"y_{s}"] = y[m]
            arrays[f"ts_{s}"] = ts[m].astype("datetime64[ns]")
            n_all = int((split == s).sum())
            meta["splits"][s] = {
                "rows": n_all,
                "valid": int(m.sum()),
                "start": str(ts[split == s].min())[:16],
                "end": str(ts[split == s].max())[:16],
            }
            print(f"[{name}] {s:5s} 행 {n_all:6d}  유효 {int(m.sum()):6d}  "
                  f"{meta['splits'][s]['start']} ~ {meta['splits'][s]['end']}")
            # 분할 경계: 윈도가 이전 분할 행을 입력으로 쓰는 샘플 수 (처음 W-1개 이하)
            first = np.where(split == s)[0][: W - 1]
            cross = int(sum(1 for f in first if f - W + 1 >= 0 and split[f - W + 1] != s))
            meta["splits"][s]["window_crosses_prev_split"] = cross

        # 타깃 기초 통계 (유효 샘플, 분할별)
        for s in labels:
            ys = arrays[f"y_{s}"]
            meta["splits"][s]["y_mean"] = [round(float(v), 3) for v in ys.mean(0)]
            meta["splits"][s]["y_max"] = [round(float(v), 3) for v in ys.max(0)]

        np.savez_compressed(out / f"{name}_samples.npz", **arrays)
        meta_all[name] = meta
        print(f"[{name}] X shape {X.shape} -> 저장 {out / (name + '_samples.npz')}")

    (out / "samples_meta.json").write_text(json.dumps(meta_all, ensure_ascii=False, indent=2))
    print("meta ->", out / "samples_meta.json")


if __name__ == "__main__":
    main()
