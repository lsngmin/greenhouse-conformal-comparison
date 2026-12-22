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

def rolling_recovery(frame, change_at, threshold=.89, window_hours=24, sustained_hours=24, min_fraction=.9):
    """Descriptive retrospective recovery. Windows contain only post-change issuances.

    Return first qualifying window's exclusive end and later confirmation time.
    A 24h window needs >=130/144 known outcome rows. Missing calendar positions
    are retained. Every 10min endpoint for the next 24h must qualify.
    """
    start=pd.Timestamp(change_at)
    d=frame.copy(); d.index=pd.DatetimeIndex(d.index)
    if not d.index.is_unique: raise ValueError('Duplicate issue time')
    d=d.loc[d.index>=start].sort_index()
    if d.empty:return {'status':'insufficient_followup','onset':None,'confirmed_at':None}
    idx=pd.date_range(start,d.index.max(),freq='10min')
    d=d.reindex(idx); covered=d['covered'].astype(float)
    nwin=int(window_hours*6); nconfirm=int(sustained_hours*6)+1
    n=covered.rolling(nwin,min_periods=1).count()
    cov=covered.rolling(nwin,min_periods=1).mean()
    good=(cov>=threshold)&(n>=int(np.ceil(nwin*min_fraction)))
    good.iloc[:nwin-1]=False
    for j in range(nwin-1,len(good)-nconfirm+1):
        if bool(good.iloc[j:j+nconfirm].all()):
            window_end=idx[j]+STEP
            return {'status':'maintained_from_first_complete_window' if j==nwin-1 else 'recovered','onset':str(window_end),'confirmed_at':str(idx[j+nconfirm-1]+HORIZON),'hours_from_change':float((window_end-start)/pd.Timedelta(hours=1)),
                    'note':'confirmation includes horizon availability; descriptive, not a coverage guarantee'}
    return {'status':'not_recovered_in_observed_followup','onset':None,'confirmed_at':None,'last_observed_issuance':str(idx[-1])}
