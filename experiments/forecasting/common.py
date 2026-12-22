"""
예측기 공통 모듈.
- 샘플 로드 (make_samples.py 산출 npz)
- 학습 73일 → 학습 66일 / 검증 7일 분할 (검증 = 학습 구간 마지막 7일, 00:00 기준)
- 표준화 통계 (학습 66일만)
- 예측 저장 형식 통일: results/<dataset>/<model>/seed<k>/pred.csv
    컬럼 ts, split(calib|test), y_T, y_RH, p_T, p_RH
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json
from pathlib import Path
import numpy as np
import pandas as pd

INP = ["T_in", "RH_in", "T_out", "RH_out", "WS_out", "Light_out", "Vent", "hour_sin", "hour_cos"]
TGT = ["T_in_max1h", "RH_in_max1h"]
VAL_DAYS = 7
SEEDS = [0, 1, 2, 3, 4]


class Samples:
    def __init__(self, root, name):
        z = np.load(Path(root).expanduser() / "samples" / f"{name}_samples.npz")
        self.name = name
        X, y, ts = z["X_train"], z["y_train"], pd.to_datetime(z["ts_train"])
        # 검증 = 학습 구간 마지막 7일 (마지막 날 00:00 기준으로 6일 전 00:00 부터)
        val_start = ts.max().normalize() - pd.Timedelta(days=VAL_DAYS - 1)
        m = ts >= val_start
        self.X_train, self.y_train, self.ts_train = X[~m], y[~m], ts[~m]
        self.X_val, self.y_val, self.ts_val = X[m], y[m], ts[m]
        self.X_calib, self.y_calib, self.ts_calib = z["X_calib"], z["y_calib"], pd.to_datetime(z["ts_calib"])
        self.X_test, self.y_test, self.ts_test = z["X_test"], z["y_test"], pd.to_datetime(z["ts_test"])
        # 표준화 통계: 학습 66일만
        flat = self.X_train.reshape(-1, self.X_train.shape[-1])
        self.x_mean, self.x_std = flat.mean(0), flat.std(0) + 1e-8
        self.y_mean, self.y_std = self.y_train.mean(0), self.y_train.std(0) + 1e-8

    def summary(self):
        f = lambda t: f"{t.min():%Y-%m-%d %H:%M} ~ {t.max():%Y-%m-%d %H:%M}"
        return {
            "train": [len(self.ts_train), f(self.ts_train)],
            "val": [len(self.ts_val), f(self.ts_val)],
            "calib": [len(self.ts_calib), f(self.ts_calib)],
            "test": [len(self.ts_test), f(self.ts_test)],
        }

    def norm_x(self, X):
        return (X - self.x_mean) / self.x_std

    def norm_y(self, y):
        return (y - self.y_mean) / self.y_std

    def denorm_y(self, y):
        return y * self.y_std + self.y_mean


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def save_pred(out_dir, S, p_calib, p_test, extra=None):
    """보정·평가 구간 예측을 통일 형식으로 저장하고 RMSE 반환."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, ts, y, p in [("calib", S.ts_calib, S.y_calib, p_calib), ("test", S.ts_test, S.y_test, p_test)]:
        df = pd.DataFrame({"ts": ts, "split": split, "y_T": y[:, 0], "y_RH": y[:, 1], "p_T": p[:, 0], "p_RH": p[:, 1]})
        rows.append(df)
    pd.concat(rows).to_csv(out_dir / "pred.csv", index=False)
    metrics = {
        "rmse_calib_T": rmse(S.y_calib[:, 0], p_calib[:, 0]), "rmse_calib_RH": rmse(S.y_calib[:, 1], p_calib[:, 1]),
        "rmse_test_T": rmse(S.y_test[:, 0], p_test[:, 0]), "rmse_test_RH": rmse(S.y_test[:, 1], p_test[:, 1]),
    }
    if extra:
        metrics.update(extra)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
