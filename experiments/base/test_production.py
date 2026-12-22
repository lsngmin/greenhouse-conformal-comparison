"""Actual saved predictions, full buffer eviction, delayed ACI oracle, disk resume."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json,pickle,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from engine import *
torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent
OUT=data_path('base')
d=pd.read_csv(str(data_path('cp', 'results_sim/pred/sim_baseline/lgbm/seed0/pred.csv')),parse_dates=['ts']).iloc[5:2700].reset_index(drop=True)
first=d.loc[d.split=='test','ts'].iloc[0];specs=specs_from_params(dict(gamma=.01,**{'lambda':.99},temperature=.3),True)
cp=OUT/'checkpoints/test_driver.pkl';cp.unlink(missing_ok=True)
t0=time.time();f,diag,_,_=replay(d,'T',first,specs,True,checkpoint_path=cp,identity='test')
bundle=pickle.loads(cp.read_bytes());assert len(bundle['engine'].pending)==6
g,gd,_,_=replay(d,'T',first,specs,True,checkpoint_path=cp,identity='test')
assert f.equals(g) and diag.equals(gd)
assert diag.buffer_n.max()==2000
r=(d.y_T-d.p_T).to_numpy();p=d.p_T.to_numpy();ns=pd.DatetimeIndex(d.ts).asi8
alpha=.1;pending={};j=0;errors=[]
beta=np.linspace(.001,.099,100)
for k in range(len(d)):
    while j<k and ns[j]+HOUR<=ns[k]:
        if j in pending:
            lo,hi=pending.pop(j);alpha=np.clip(alpha+.01*(.1-float(r[j]<lo or r[j]>hi)),.005,.5)
        j+=1
    if d.ts[k]<first:continue
    # Index six is the first residual whose issuance had a defined causal state.
    eligible=np.arange(max(6,j-2000),j);rr=r[eligible];z=np.quantile(np.abs(rr),min(1,np.ceil((len(rr)+1)*(1-alpha))/len(rr)))
    pending[k]=(-z,z)
    i=int(np.searchsorted(f.ts.to_numpy(),d.ts[k].to_datetime64()))
    assert np.array_equal(f.loc[i,['aci_lo','aci_hi']].to_numpy(dtype=float),np.array([p[k]-z,p[k]+z]))
    qs=np.quantile(rr,np.r_[beta,.9+beta]);ib=np.argmin(qs[100:]-qs[:100])
    assert np.array_equal(f.loc[i,['swcp_lo','swcp_hi']].to_numpy(dtype=float),np.array([p[k]+qs[ib],p[k]+qs[100+ib]]))
cutoff=d.ts[2350];other=d.copy();other.loc[other.ts+pd.Timedelta(hours=1)>cutoff,'y_T']+=1234
h,hd,_,_=replay(other,'T',first,specs,True)
keep=f.ts<=cutoff
assert f.loc[keep,f.columns!='y'].equals(h.loc[keep,h.columns!='y']) and diag.loc[keep].equals(hd.loc[keep])
cp.unlink()
result=dict(passed=True,seconds=time.time()-t0,actual_saved_predictions=len(d),evaluation_issuances=len(f),full_buffer_eviction=True,disk_resume_pending_count=6,
            resumed_intervals_diagnostics_bitwise_equal=True,swcp_independent_oracle_equal=True,aci_delayed_feedback_independent_oracle_equal=True,all_eight_variants_future_invariant_at_full_buffer=True)
(OUT/'production_engine_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
