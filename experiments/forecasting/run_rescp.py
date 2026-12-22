"""Shared reservoir parameters and reference state calculation for the final calibrators."""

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

RES_HP = dict(n_internal_units=512, spectral_radius=0.95, leak=0.8, connectivity=0.2,
              input_scaling=0.25, noise_level=0.0, circle=False, seed=0)


def reservoir_states(r_std, dev):
    res = Reservoir(**RES_HP).to(dev)
    x = torch.as_tensor(r_std, dtype=torch.float32, device=dev)[None, :, None]   # (1, N, 1)
    H = res.get_states(x, bidir=False)[0]                                          # (N, 512)
    H = H / torch.linalg.norm(H, dim=1, keepdim=True).clamp_min(1e-12)
    return H
