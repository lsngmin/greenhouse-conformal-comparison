"""Paper summaries and paired calendar-block uncertainty."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import hashlib,json,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from engine import metrics
from worker import OUT,MODELS,write_json
MAIN=['swcp','aci','nexcp','dtaci','rescp']
DEST=OUT/'analysis';DEST.mkdir(exist_ok=True)

def components(f,method):
    lo=f[method+'_lo'].to_numpy();hi=f[method+'_hi'].to_numpy();y=f.y.to_numpy()
    empty=lo>hi;width=np.where(empty,0.,hi-lo);finite=~empty&np.isfinite(lo)&np.isfinite(hi)
    score=np.full(len(f),np.inf);score[finite]=width[finite]+20*np.maximum(lo[finite]-y[finite],0)+20*np.maximum(y[finite]-hi[finite],0)
    return np.stack([((y>=lo)&(y<=hi)).astype(float),width,score],axis=1)

def bootstrap(values,names,meta,observed=None):
    """Circular moving-block resampling of paired calendar positions, 2000 reps.

    Inputs have already been averaged across the same five model seeds.
    Never resample seed/weather pairs as independent 10-minute observations.
    Nonfinite contrast columns are marked undefined, never silently dropped rows.
    """
    out=[];n=len(values);observed=np.ones(n,dtype=bool) if observed is None else np.asarray(observed,dtype=bool)
    valid=np.isfinite(values[observed]).all(axis=0)
    for B in [144,36,288]:
        # Constant seed ensures matched resampling across methods/contrasts.
        rng=np.random.default_rng(20261119+B);k,rem=divmod(n,B)
        good=np.where(observed[:,None],values[:,valid],0.)
        means=np.full((2000,values.shape[1]),np.nan)
        if good.shape[1]:
            ext=np.concatenate([good,good[:B]],axis=0);sums=np.vstack([np.zeros((1,good.shape[1])),np.cumsum(ext,axis=0)])
            block=sums[np.arange(n)+B]-sums[np.arange(n)]
            sample=rng.integers(0,n,size=(2000,k));total=block[sample].sum(axis=1)
            counts=np.r_[0,np.cumsum(np.r_[observed,observed[:B]])];blockn=counts[np.arange(n)+B]-counts[np.arange(n)]
            denominator=blockn[sample].sum(axis=1)
            if rem:
                starts=rng.integers(0,n,size=2000);total+=sums[starts+rem]-sums[starts];denominator+=counts[starts+rem]-counts[starts]
            assert np.all(denominator>0)
            means[:,valid]=total/denominator[:,None]
        for j,name in enumerate(names):
            if valid[j]:low,high=np.quantile(means[:,j],[.025,.975]);point=float(values[observed,j].mean())
            else:low=high=point=None
            out.append(dict(**meta,contrast=name,block_grid_positions=B,replicates=2000,n_calendar_positions=n,n_observed_positions=int(observed.sum()),
                            estimate=point,ci_low=low,ci_high=high,status='finite' if valid[j] else 'undefined_nonfinite_contrast',
                            inference='conditional paired time-series uncertainty; five seeds averaged; not independent weather replication'))
    return out

def load(ident,model,seed,target):
    root=OUT/'intervals'/ident/model/f'seed{seed}'/target
    return pd.read_parquet(root/'raw.parquet').set_index('ts'),pd.read_parquet(root/'diagnostics.parquet').set_index('ts')

def summarize():
    rows=[];runtime=[]
    for path in sorted((OUT/'intervals').glob('*/*/seed*/*/complete.json')):
        r=json.loads(path.read_text());key={k:r[k] for k in ['condition','model','seed','target']}
        rows.extend({**key,**m} for m in r['metrics'])
        runtime.append({**key,'seconds':r['seconds'],'n':r['n']})
    assert len(runtime)==800,len(runtime)
    f=pd.DataFrame(rows);f.to_csv(DEST/'condition_seed_metrics.csv',index=False)
    f.groupby(['condition','model','target','period','method','family'],sort=False).agg(
        coverage_mean=('coverage','mean'),coverage_sd_across_seeds=('coverage','std'),width_mean=('width','mean'),interval_score_mean=('interval_score','mean'),
        upper_miss_mean=('upper_miss','mean'),lower_miss_mean=('lower_miss','mean'),empty_total=('empty_n','sum'),unbounded_total=('unbounded_n','sum'),seed_count=('seed','nunique')).reset_index().to_csv(DEST/'seed_summary.csv',index=False)

def main():
    summarize();conditions=json.loads((OUT/'conditions.json').read_text());paired=[];uncertainty=[]
    for c in conditions:
        if not c['scale']:continue
        change=pd.Timestamp(c['change_at']);cid=c['id'];base=f"{c['year']}_baseline"
        for model in ['lgbm','gru']:
            for target in ['T','RH']:
                frames=[];refs=[];diagnostics=[]
                for seed in range(5):
                    f,d=load(cid,model,seed,target);b,bd=load(base,model,seed,target);b=b.loc[f.index]
                    before=f.index<=change
                    # Targets crossing change legitimately differ before interval issuance changes.
                    assert f.loc[before,f.columns!='y'].equals(b.loc[before,b.columns!='y']),(cid,model,seed,target,'prechange intervals differ')
                    frames.append(f);refs.append(b);diagnostics.append(d)
                idx=frames[0].index
                assert all(f.index.equals(idx) for f in frames)
                values=np.stack([[components(f,m) for m in MAIN] for f in frames]).mean(axis=0)
                basevalues=np.stack([[components(f,m) for m in MAIN] for f in refs]).mean(axis=0)
                # method x timestamp x [coverage,width,score]
                for period,mask in [('pre',(idx>=change-pd.Timedelta(days=7))&(idx+pd.Timedelta(hours=1)<=change)),
                                    ('crossing',(idx<change)&(idx+pd.Timedelta(hours=1)>change)),
                                    ('early',(idx>=change)&(idx<change+pd.Timedelta(days=7))),
                                    ('late',(idx>=change+pd.Timedelta(days=7))&(idx<change+pd.Timedelta(days=28)))]:
                    for seed,(f,b) in enumerate(zip(frames,refs)):
                        for method in MAIN:
                            fm=metrics(f.loc[mask],method);bm=metrics(b.loc[mask],method)
                            with np.errstate(invalid='ignore'):
                                delta={k:float(np.float64(fm[k])-bm[k]) for k in ['coverage','width','interval_score','upper_miss','lower_miss']}
                            paired.append(dict(condition=cid,model=model,target=target,seed=seed,period=period,method=method,
                                               **{'changed_'+k:fm[k] for k in delta},**{'baseline_'+k:bm[k] for k in delta},**{'delta_'+k:v for k,v in delta.items()}))
                    if period not in ['early','late']:continue
                    cols=[];names=[]
                    for j,method in enumerate(MAIN):
                        with np.errstate(invalid='ignore'):v=values[j,mask]-basevalues[j,mask]
                        cols.append(v);names.extend(f'{method}_change_minus_baseline_{k}' for k in ['coverage','width','interval_score'])
                        if method!='rescp':
                            with np.errstate(invalid='ignore'):
                                advantage=values[4,mask]-values[j,mask]
                                did=advantage-(basevalues[4,mask]-basevalues[j,mask])
                            cols.extend([advantage,did]);names.extend(f'rescp_minus_{method}_{k}' for k in ['coverage','width','interval_score']);names.extend(f'rescp_minus_{method}_change_minus_baseline_{k}' for k in ['coverage','width','interval_score'])
                    uncertainty.extend(bootstrap(np.concatenate(cols,axis=1),names,dict(condition=cid,model=model,target=target,period=period)))
                print('analyzed',cid,model,target,flush=True)
        # Incremental, reviewable analysis survives interruption.
        pd.DataFrame(paired).to_csv(DEST/'paired_changes.csv',index=False)
        pd.DataFrame(uncertainty).to_csv(DEST/'paired_block_uncertainty.csv',index=False)
    measured=[]
    for source in ['kangwon','agc1_ref']:
        for model in MODELS:
            for target in ['T','RH']:
                fs=[load(source,model,s,target)[0] for s in range(5)];idx=fs[0].index
                assert all(f.index.equals(idx) for f in fs)
                grid=pd.date_range(idx.min(),idx.max(),freq='10min')
                # Missing original samples remain empty calendar positions in resampled blocks.
                assert idx.isin(grid).all()
                v=np.stack([[components(f,m) for m in MAIN] for f in fs]).mean(axis=0)
                cols=[];names=[]
                for j,m in enumerate(MAIN):
                    cols.append(v[j]);names.extend(f'{m}_{k}' for k in ['coverage','width','interval_score'])
                    if m!='rescp':
                        with np.errstate(invalid='ignore'):cols.append(v[4]-v[j])
                        names.extend(f'rescp_minus_{m}_{k}' for k in ['coverage','width','interval_score'])
                calendar=pd.DataFrame(np.concatenate(cols,axis=1),index=idx).reindex(grid).to_numpy()
                measured.extend(bootstrap(calendar,names,dict(condition=source,model=model,target=target,period='all'),observed=grid.isin(idx)))
    pd.DataFrame(measured).to_csv(DEST/'measured_block_uncertainty.csv',index=False)
    write_json(DEST/'complete.json',dict(passed=True,condition_seed_metrics=True,paired_deltas=True,bootstrap_replicates=2000,blocks=[144,36,288]))

if __name__=='__main__':main()
