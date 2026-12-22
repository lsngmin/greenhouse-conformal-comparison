"""
ResCP (Reservoir Conformal Prediction, Neglia et al. ICLR 2026) 적용.
공식 구현(RobertoNeglia/reservoir-conformal-prediction)의 Reservoir 와 샘플링 규칙을 그대로 쓰되,
타깃이 1시간 뒤에 관측되는 지연(6스텝)을 반영해 "시점 k 에 관측된 잔차만" 사용하도록 버퍼 갱신을 수정.

입력  results/<name>/<model>/seed<k>/pred.csv  (ts, split, y_T, y_RH, p_T, p_RH)
출력  results/<name>/<model>/seed<k>/rescp_<target>.csv  (ts, y, p, lo, hi)  + rescp_metrics.json

규칙 (논문 Table 4 기본값)
  reservoir 512, leak 0.8, spectral radius 0.95, input scaling 0.25, connectivity 0.2
  잔차 표준화(보정 구간 통계) → reservoir → 상태 L2 정규화
  유사도 cosine, softmax 온도 0.1, 선형 시간 감쇠, 버퍼 1000, 샘플 1000, β 격자 100 (최소 폭 선택), ACI 없음(eta 0)
  시점 k: 질의 상태 H[k-6], 버퍼 = {(H[j-6], r[j]) : j ≤ k-6} 의 최근 1000개

실행: python run_rescp.py --name kangwon --model lgbm --T 0.3 --window 2000  (본실험: T 0.1 / 0.3, window 2000)
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / "rescp"))
from reservoir_conformal_prediction.src.torch_reservoir_computing.reservoir import Reservoir  # noqa: E402

LAG = 6                     # 타깃 관측 지연 (스텝)
TARGETS = {"T": ("y_T", "p_T"), "RH": ("y_RH", "p_RH")}
RES_HP = dict(n_internal_units=512, spectral_radius=0.95, leak=0.8, connectivity=0.2,
              input_scaling=0.25, noise_level=0.0, circle=False, seed=0)


def reservoir_states(r_std, dev):
    res = Reservoir(**RES_HP).to(dev)
    x = torch.as_tensor(r_std, dtype=torch.float32, device=dev)[None, :, None]   # (1, N, 1)
    H = res.get_states(x, bidir=False)[0]                                          # (N, 512)
    H = H / torch.linalg.norm(H, dim=1, keepdim=True).clamp_min(1e-12)
    return H


def rescp(y, p, n_cal, alpha, window, T, n_q, dev, seed=0):
    """y, p: 보정+평가 순서의 1차원 배열. 반환 lo, hi (평가 구간 길이)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    r = y - p
    mu, sd = r[:n_cal].mean(), r[:n_cal].std() + 1e-8
    H = reservoir_states((r - mu) / sd, dev)
    r_t = torch.as_tensor(r, dtype=torch.float32, device=dev)
    N = len(y)
    lower_b = torch.linspace(1e-3, alpha - 1e-3, n_q, device=dev)
    upper_b = 1 - alpha + lower_b
    lo = np.full(N - n_cal, np.nan); hi = np.full(N - n_cal, np.nan)
    for k in range(n_cal, N):
        avail = k - LAG                       # 시점 k 에 잔차가 관측된 마지막 인덱스
        j0 = max(LAG, avail - window + 1)     # 상태 H[j-LAG] 가 정의되는 j ≥ LAG
        js = torch.arange(j0, avail + 1, device=dev)
        states = H[js - LAG]                  # (n, 512) 잔차 r[j] 직전 dynamics
        q = H[avail]                          # 질의 상태
        sim = torch.softmax((states @ q) / T, dim=0)
        w = torch.arange(1, len(js) + 1, device=dev, dtype=torch.float32)   # 선형 감쇠 (오래된 것 작게)
        w = sim * (w / w.sum()); w = w / w.sum()
        samp = r_t[js][torch.multinomial(w, num_samples=window, replacement=True, generator=g)]
        ql = torch.quantile(samp, lower_b); qu = torch.quantile(samp, upper_b)
        i = torch.argmin(qu - ql)
        lo[k - n_cal] = p[k] + ql[i].item(); hi[k - n_cal] = p[k] + qu[i].item()
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="~/cp/results")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--T", type=float, default=0.1)
    ap.add_argument("--n_q", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    root = Path(a.results).expanduser() / a.name / a.model
    tag = f"a{int(round((1 - a.alpha) * 100))}_w{a.window}_T{a.T:g}"
    summary = {}
    for sd in sorted(root.glob("seed*")):
        df = pd.read_csv(sd / "pred.csv", parse_dates=["ts"])
        n_cal = int((df["split"] == "calib").sum())
        assert (df["split"].values[:n_cal] == "calib").all()
        met = {}
        for tg, (yc, pc) in TARGETS.items():
            t0 = time.time()
            y, p = df[yc].to_numpy(), df[pc].to_numpy()
            lo, hi = rescp(y, p, n_cal, a.alpha, a.window, a.T, a.n_q, dev)
            te = df.iloc[n_cal:].reset_index(drop=True)
            out = pd.DataFrame({"ts": te["ts"], "y": te[yc], "p": te[pc], "lo": lo, "hi": hi})
            out.to_csv(sd / f"rescp_{tg}_{tag}.csv", index=False)
            cov = float(((out.y >= out.lo) & (out.y <= out.hi)).mean())
            met[tg] = {"coverage": cov, "width": float((out.hi - out.lo).mean()),
                       "width_median": float((out.hi - out.lo).median()), "n": len(out), "sec": round(time.time() - t0, 1)}
            print(f"[{a.name}/{a.model}/{sd.name}] {tg}: coverage={cov:.3f} width={met[tg]['width']:.3f} ({met[tg]['sec']}s)", flush=True)
        mp = sd / "rescp_metrics.json"
        allm = json.loads(mp.read_text()) if mp.exists() else {}
        allm[tag] = met
        mp.write_text(json.dumps(allm, indent=2))
        summary[sd.name] = met
    # 시드 평균
    agg = {tg: {k: [float(np.mean([summary[s][tg][k] for s in summary])), float(np.std([summary[s][tg][k] for s in summary]))]
                for k in ["coverage", "width"]} for tg in TARGETS}
    (root / f"rescp_summary_{tag}.json").write_text(json.dumps({"seeds": summary, "mean_std": agg}, indent=2))
    for tg in TARGETS:
        print(f"[{a.name}/{a.model}] {tg}: coverage {agg[tg]['coverage'][0]:.3f}±{agg[tg]['coverage'][1]:.3f}  "
              f"width {agg[tg]['width'][0]:.3f}±{agg[tg]['width'][1]:.3f}")


if __name__ == "__main__":
    main()
