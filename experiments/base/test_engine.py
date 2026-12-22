
from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from engine import *

torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent
OUT=data_path('base')
OUT.mkdir(parents=True,exist_ok=True)
checks=[]
def check(name,ok,details=None):
    assert ok,(name,details)
    checks.append(dict(name=name,passed=True,details=details))
t0=time.time()
# Production dimensions, window, draws and grid; gaps prevent a six-row shortcut.
rng=np.random.default_rng(738)
ts=pd.date_range('2011-10-19',periods=460,freq='10min').delete([55,56,57,201,202,309])
d=pd.DataFrame(dict(ts=ts,p_T=np.sin(np.arange(len(ts))/9)))
d['y_T']=d.p_T+rng.normal(size=len(d))
specs=specs_from_params(dict(gamma=.01,**{'lambda':.99},temperature=.3),True)
start=ts[90]
base,diag,audit,_=replay(d,'T',start,specs,True,ts[270])
for cutoff in [ts[91],ts[202],ts[320]]:
    altered=d.copy();unknown=altered.ts+pd.Timedelta(hours=1)>cutoff
    altered.loc[unknown,'y_T']+=1000*rng.normal(size=unknown.sum())
    other,od,_,_=replay(altered,'T',start,specs,True,ts[270])
    keep=base.ts<=cutoff
    for s in specs:
        cols=[s['name']+'_lo',s['name']+'_hi']
        check('future_invariance_'+s['name']+'_'+str(cutoff),np.array_equal(base.loc[keep,cols],other.loc[keep,cols]))
    check('future_invariance_diagnostics_'+str(cutoff),diag.loc[keep].equals(od.loc[keep]))
for cut in [94,205,315]:
    resumed,rd,_,blob=replay(d,'T',start,specs,True,ts[270],cut,True)
    restored=Calibrators.restore(blob)
    check('snapshot_contains_pending_'+str(cut),len(restored.pending)>0)
    check('snapshot_bounds_equal_'+str(cut),base.equals(resumed))
    check('snapshot_diagnostics_equal_'+str(cut),diag.equals(rd))
    check('snapshot_all_rng_states_'+str(cut),len(restored.generators)==4)

# Independent literal translation of author R update, at zero delay.
a=np.full(8,.1);w=np.full(8,1/8);ra=a.copy();rw=np.ones(8)
maxerr=0.
for beta in np.r_[rng.uniform(size=1000),np.zeros(10),np.ones(10)]:
    losses=.1*(beta-ra)-np.minimum(beta-ra,0)
    nr=ra+GAMMAS*(.1-(ra>beta))
    bar=rw*np.exp(-ETA*losses);rw=.999*bar/bar.sum()+.001/8;ra=nr
    a,w=dt_update(a,w,a.copy(),beta)
    maxerr=max(maxerr,float(np.max(np.abs(a-ra))),float(np.max(np.abs(w-rw/rw.sum()))))
check('dtaci_author_R_equations_zero_delay',maxerr<1e-12,{'max_abs_error':maxerr,'native_R_executed':False})
for scores in [np.array([0.,0.,1.,1.,2.]),np.zeros(40),np.sort(rng.random(2000))]:
    alpha=np.r_[-.2,0.,.1,.9,1.,1.2,1-np.arange(len(scores)+1)/(len(scores)+1)]
    qs=dt_quantiles(scores,alpha)
    for y in np.r_[0.,scores,3.]:
        check('dtaci_beta_quantile_tie_identity',np.array_equal(alpha>dt_beta(scores,y),y>qs))
check('dtaci_domain_unbounded_and_empty',np.isposinf(dt_quantiles(np.array([1.,2.]),[0])[0]) and np.isneginf(dt_quantiles(np.array([1.,2.]),[1.1])[0]))

now=pd.Timestamp('2011-01-02').value
times=now-np.array([6,12,18])*TENMIN
q,w,m=nexcp_quantile(np.array([1.,2.,3.]),times,now,.95)
expected=.95**np.array([6,12,18]);total=1+expected.sum()
check('nexcp_elapsed_10min_units',np.allclose(w,expected/total,rtol=0,atol=1e-15))
check('nexcp_infinity_test_mass',np.isinf(q) and abs(m-1/total)<1e-15 and abs(w.sum()+m-1)<1e-15)
for n in [20,100,2000]:
    sc=rng.random(n);tt=now-np.arange(n,0,-1)*TENMIN
    for lam in [.95,.98,.99,.995,.999]:
        q,w,m=nexcp_quantile(sc,tt,now,lam)
        full=np.r_[sc,np.inf];ww=np.r_[lam**((now-tt)/TENMIN),1.];ix=np.argsort(full)
        oracle=full[ix][np.flatnonzero(np.cumsum(ww[ix])>=.9*ww.sum())[0]]
        check('nexcp_independent_augmented_cdf',q==oracle)

# Compare the recurrent states with the project's official Reservoir implementation.
from run_rescp import reservoir_states
values=rng.normal(size=120).astype(np.float32)
official=reservoir_states(values,torch.device('cpu'))
W,U=reservoir_parameters();h=torch.zeros((1,512));hist=[]
for x in values:
    h=.2*h+torch.tanh(W@h.T+U@torch.tensor([[x]])).T
    hist.append(h[0]/torch.linalg.norm(h[0]).clamp_min(1e-12))
err=float(torch.max(torch.abs(torch.stack(hist)-official)))
check('reservoir_official_state_parity',err<1e-6,err)
check('maturity_audit',bool((diag.last_available_issued_ns.to_numpy()+HOUR<=pd.DatetimeIndex(diag.ts).asi8).all()))
check('frozen_production_parameters',Calibrators(0,1,specs).window==2000 and Calibrators(0,1,specs).draws==2000)
report={'passed':True,'seconds':time.time()-t0,'checks':len(checks),'checks_detail':checks,'normalization_audit':audit,
        'reference_scope':'DtACI deterministic update matched to independently translated author R equations; native R not installed. NexCP split inverse CDF checked independently, not parity to full CP_LS refits.'}
(OUT/'calibrator_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='checks_detail'}),flush=True)
