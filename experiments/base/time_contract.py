"""Explicit observation-time and evaluation rules. No project files are modified."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
from dataclasses import dataclass
import numpy as np
import pandas as pd

HORIZON = pd.Timedelta(hours=1)
STEP = pd.Timedelta(minutes=10)

def available_indices(issued, now, model_available_at=None):
    issued = pd.DatetimeIndex(issued)
    if not issued.is_unique or not issued.is_monotonic_increasing:
        raise ValueError('Issue timestamps must be unique and sorted')
    valid = issued + HORIZON <= pd.Timestamp(now)
    if model_available_at is not None:
        valid &= issued >= pd.Timestamp(model_available_at)
    return np.flatnonzero(valid)

def target_class(issued, first_affected_observation):
    """Discrete observations t+10,...,t+60; action at c first affects c+10."""
    issued=pd.Timestamp(issued); first=pd.Timestamp(first_affected_observation)
    if issued+HORIZON < first: return 'pre'
    if issued+STEP >= first: return 'post'
    return 'crossing'

@dataclass
class MaturityQueue:
    issued: pd.DatetimeIndex
    next_index: int = 0

    def __post_init__(self):
        self.issued=pd.DatetimeIndex(self.issued)
        if not self.issued.is_unique or not self.issued.is_monotonic_increasing:
            raise ValueError('Issue timestamps must be unique and sorted')

    def release(self, now):
        end=int(np.searchsorted(self.issued.asi8+HORIZON.value,pd.Timestamp(now).value,side='right'))
        if end < self.next_index: raise ValueError('Clock cannot move backwards')
        result=np.arange(self.next_index,end)
        self.next_index=end
        return result
