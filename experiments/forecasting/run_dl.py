"""GRU training with the final study input, tuning space and five model seeds."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse, json, sys, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import optuna
from common import Samples, SEEDS, rmse, save_pred

CODE = Path(__file__).resolve().parent
MAX_EPOCH, PATIENCE = 100, 10
SEQ_LEN, N_VAR, N_OUT = 6, 9, 2




# ----------------------------------------------------------------------------- 모델 정의


class GRUNet(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.rnn = nn.GRU(N_VAR, hp["d_model"], num_layers=hp["e_layers"], batch_first=True,
                          dropout=hp["dropout"] if hp["e_layers"] > 1 else 0.0)
        self.drop = nn.Dropout(hp["dropout"])
        self.head = nn.Linear(hp["d_model"], N_OUT)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(self.drop(h[:, -1]))


MODELS = {"gru": GRUNet}


# ----------------------------------------------------------------------------- 탐색 공간
def suggest(trial, model):
    hp = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch": trial.suggest_categorical("batch", [64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }
    if model != "gru":
        raise ValueError(model)
    hp["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128, 256])
    hp["e_layers"] = trial.suggest_int("e_layers", 1, 3)
    return hp


# ----------------------------------------------------------------------------- 학습 루프
def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_t(a, dev):
    return torch.as_tensor(a, dtype=torch.float32, device=dev)


@torch.no_grad()
def predict(net, X, dev, bs=1024):
    net.eval()
    out = [net(to_t(X[i:i + bs], dev)).float().cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def train_one(model, hp, S, seed, dev, log=None):
    """학습 66일 + 검증 조기 종료. 반환: (net, best_val_rmse[T,RH], epochs_run, best_epoch, n_params)"""
    set_seed(seed)
    net = MODELS[model](hp).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    Xtr, ytr = to_t(S.norm_x(S.X_train), dev), to_t(S.norm_y(S.y_train), dev)
    Xva = S.norm_x(S.X_val)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCH + 1):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        for i in range(0, len(perm), hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            loss = nn.functional.mse_loss(net(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        pv = S.denorm_y(predict(net, Xva, dev))
        vr = [rmse(S.y_val[:, j], pv[:, j]) for j in range(2)]
        score = sum(vr)
        if log: log(f"  ep{ep:3d} loss={loss.item():.4f} val T={vr[0]:.3f} RH={vr[1]:.3f}")
        if score < best - 1e-6:
            best, best_vr, best_ep, bad = score, vr, ep, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net, best_vr, ep, best_ep, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data_path("cp/data")))
    ap.add_argument("--out", default=str(data_path("cp/results")))
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 trial, 2 epoch, seed 1개")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    global MAX_EPOCH
    if a.smoke:
        MAX_EPOCH = 2
    S = Samples(a.data, a.name)
    print(f"[{a.model}/{a.name}] dev={dev}", json.dumps(S.summary(), ensure_ascii=False))
    out = Path(a.out).expanduser() / a.name / a.model
    out.mkdir(parents=True, exist_ok=True)

    # ---- 튜닝 ----
    def objective(trial):
        hp = suggest(trial, a.model)
        t0 = time.time()
        try:
            _, vr, ep, best_ep, n_params = train_one(a.model, hp, S, seed=0, dev=dev)
        except (RuntimeError, ValueError, AssertionError) as e:   # 비호환 조합 (예: 헤드 수 불일치)
            print(f"  trial {trial.number} 실패: {str(e)[:120]}")
            raise optuna.TrialPruned()
        trial.set_user_attr("val_rmse", vr); trial.set_user_attr("epochs", ep)
        trial.set_user_attr("best_epoch", best_ep); trial.set_user_attr("n_params", n_params)
        print(f"  trial {trial.number:2d} val T={vr[0]:.3f} RH={vr[1]:.3f} ep={best_ep}/{ep} "
              f"params={n_params} ({time.time() - t0:.0f}s)", flush=True)
        return sum(vr)

    t0 = time.time()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=1 if a.smoke else a.trials)
    best = study.best_trial
    best_hp = suggest(optuna.trial.FixedTrial(best.params), a.model)
    tune_info = {
        "n_trials": len(study.trials), "n_failed": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "best_value": best.value, "best_params": best.params, "best_val_rmse": best.user_attrs["val_rmse"],
        "best_epoch": best.user_attrs["best_epoch"], "n_params": best.user_attrs["n_params"],
        "tune_sec": round(time.time() - t0, 1),
        "trials": [{"n": t.number, "value": t.value, "params": t.params, "state": str(t.state)} for t in study.trials],
    }
    (out / "tuning.json").write_text(json.dumps(tune_info, indent=2))
    print(f"[tune] best val T={best.user_attrs['val_rmse'][0]:.3f} RH={best.user_attrs['val_rmse'][1]:.3f} "
          f"params={best.user_attrs['n_params']} ({tune_info['tune_sec']:.0f}s) {best.params}", flush=True)

    # ---- 최종: 시드 5 ----
    for seed in (SEEDS[:1] if a.smoke else SEEDS):
        net, vr, ep, best_ep, n_params = train_one(a.model, best_hp, S, seed, dev)
        p_ca = S.denorm_y(predict(net, S.norm_x(S.X_calib), dev))
        p_te = S.denorm_y(predict(net, S.norm_x(S.X_test), dev))
        met = save_pred(out / f"seed{seed}", S, p_ca, p_te,
                        extra={"val_rmse_T": vr[0], "val_rmse_RH": vr[1], "epochs_run": ep,
                               "best_epoch": best_ep, "n_params": n_params})
        torch.save(net.state_dict(), out / f"seed{seed}" / "model.pt")
        print(f"[seed {seed}] val T={vr[0]:.3f} RH={vr[1]:.3f} | calib T={met['rmse_calib_T']:.3f} RH={met['rmse_calib_RH']:.3f} "
              f"| test T={met['rmse_test_T']:.3f} RH={met['rmse_test_RH']:.3f} | ep={best_ep}/{ep}", flush=True)


if __name__ == "__main__":
    main()
