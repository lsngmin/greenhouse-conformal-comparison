"""Independent forecast, calibration-selection and full evaluation work units."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from engine import replay,specs_from_params,metrics
HERE=Path(__file__).resolve().parent;OUT=data_path('base');CP=Path(str(data_path('cp', '')))
sys.path.insert(0,str(CP/'code'))
sys.path.insert(0,str(HERE.parent/'rescp_v2'))
from common import Samples,INP
from time_contract import rolling_recovery
torch.set_num_threads(1)
MODELS=['lgbm','gru']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(path)
def parquet(path,df):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');df.to_parquet(tmp,index=False);tmp.replace(path)
def saved_dir(source,model,seed):
    root=CP/'results_sim/pred' if source=='sim_baseline' else CP/'results'
    return root/source/model/f'seed{seed}'
def original(source,model,seed):
    path=saved_dir(source,model,seed)/'pred.csv';df=pd.read_csv(path,parse_dates=['ts'])
    npz=CP/('data_sim' if source=='sim_baseline' else 'data')/'samples'/f'{source}_samples.npz'
    with np.load(npz,allow_pickle=True) as z:available=pd.to_datetime(z['ts_train']).max()+pd.Timedelta(hours=1)
    first_cal=df.loc[df.split=='calib','ts'].min().normalize();first_test=df.loc[df.split=='test','ts'].min()
    eligible=df.loc[df.ts>=available].reset_index(drop=True)
    assert eligible.ts.is_unique and eligible.ts.is_monotonic_increasing
    return eligible,first_cal,first_test,{'source':str(path),'source_sha256':sha(path),'model_available':str(available),'excluded_before_model_available':len(df)-len(eligible)}

def forecaster(model,seed):
    S=Samples(CP/'data_sim','sim_baseline');saved=saved_dir('sim_baseline',model,seed)
    if model=='lgbm':
        import lightgbm as lgb
        nets=[lgb.Booster(model_file=str(saved/f'model_{j}.txt')) for j in range(2)]
        def predict(X):return np.stack([m.predict(X.reshape(len(X),-1),num_threads=1) for m in nets],axis=1)
        paths=[saved/f'model_{j}.txt' for j in range(2)]
    else:
        import optuna,run_dl
        hp=run_dl.suggest(optuna.trial.FixedTrial(json.loads((saved.parent/'tuning.json').read_text())['best_params']),model)
        dev=torch.device('cpu');net=run_dl.MODELS[model](hp).to(dev)
        net.load_state_dict(torch.load(saved/'model.pt',map_location=dev,weights_only=True));net.eval()
        def predict(X):return S.denorm_y(run_dl.predict(net,S.norm_x(X),dev))
        paths=[saved/'model.pt',saved.parent/'tuning.json']
    audit_path=OUT/'audits'/f'predictor_{model}_seed{seed}.json'
    if not audit_path.exists():
        ref=pd.read_csv(saved/'pred.csv').query("split=='calib'")
        p=predict(S.X_calib);dy=float(np.abs(ref[['y_T','y_RH']].to_numpy()-S.y_calib).max())
        dp=float(np.abs(ref[['p_T','p_RH']].to_numpy()-p).max())
        normalized=float(np.max(np.abs(ref[['p_T','p_RH']].to_numpy()-p)/S.y_std))
        assert dy<1e-4 and normalized<1e-3,(model,seed,dy,dp,normalized)
        write_json(audit_path,dict(passed=True,max_target_diff=dy,max_prediction_diff=dp,max_prediction_diff_by_target=np.abs(ref[['p_T','p_RH']].to_numpy()-p).max(axis=0).tolist(),max_training_standardized_diff=normalized,
                                  criterion='absolute error / training target standard deviation < 0.001; CPU/GPU predictions are not asserted bitwise equal',device='cpu',weights={str(p):sha(p) for p in paths}))
    return predict

def forecast(job):
    c=job['condition'];model=job['model'];seed=job['seed'];t0=time.time()
    out=OUT/'predictions'/c['id']/model/f'seed{seed}';done=out/'complete.json'
    if done.exists():return json.loads(done.read_text())
    src=OUT/'trajectories'/f"{c['id']}.parquet"
    meta=json.loads(src.with_suffix('.json').read_text());assert meta['last_target_complete'] and meta['sha256']==sha(src)
    df=pd.read_parquet(src);assert np.all(np.diff(df.index.asi8)==600_000_000_000)
    x=df[INP].to_numpy(dtype=np.float32);ix=np.arange(5,len(df)-6)
    ts=df.index[ix];mask=(ts>=pd.Timestamp(f"{c['year']}-10-19"))&(ts<pd.Timestamp(c['evaluation_end']));ix=ix[mask];ts=ts[mask]
    X=x[ix[:,None]+np.arange(-5,1)]
    y=np.stack([df[v].to_numpy()[ix[:,None]+np.arange(1,7)].max(1) for v in ['T_in','RH_in']],axis=1).astype(np.float32)
    assert ts[-1]+pd.Timedelta(hours=1)==df.index[-1] and np.isfinite(X).all() and np.isfinite(y).all()
    p=forecaster(model,seed)(X);assert np.isfinite(p).all()
    f=pd.DataFrame(dict(ts=ts,split=np.where(ts<pd.Timestamp(c['evaluation_start']),'calib','test'),y_T=y[:,0],y_RH=y[:,1],p_T=p[:,0],p_RH=p[:,1]))
    parquet(out/'pred.parquet',f)
    result=dict(stage='forecast',condition=c['id'],model=model,seed=seed,n=len(f),seconds=time.time()-t0,trajectory_sha256=sha(src),pred_sha256=sha(out/'pred.parquet'),model_source='sim_baseline_2010',retrained=False)
    write_json(done,result);return result

def candidates():
    specs=[dict(name='swcp',kind='swcp'),dict(name='dtaci',kind='dtaci')]
    specs += [dict(name=f'aci_{i}',kind='aci',gamma=v) for i,v in enumerate([.001,.005,.01,.05])]
    specs += [dict(name=f'nexcp_{i}',kind='nexcp',**{'lambda':v}) for i,v in enumerate([.95,.98,.99,.995,.999])]
    specs += [dict(name=f'rescp_{i}',kind='rescp',temperature=v) for i,v in enumerate([.1,.3,1.,3.])]
    return specs

def tune(job):
    source,model,seed,target=[job[k] for k in ['source','model','seed','target']];t0=time.time()
    out=OUT/'tuning'/source/model/f'seed{seed}'/target;done=out/'complete.json'
    if done.exists():return json.loads(done.read_text())
    df,first_cal,first_test,audit=original(source,model,seed)
    df=df.loc[df.split=='calib'].reset_index(drop=True)
    if source!='sim_baseline':df=df.loc[df.ts+pd.Timedelta(hours=1)<=first_test].reset_index(drop=True)
    first=first_cal+pd.Timedelta(days=7);specs=candidates()
    frame,diag,init,_=replay(df,target,first,specs)
    assert frame.ts.max()+pd.Timedelta(hours=1)<=first_test or source=='sim_baseline'
    parquet(out/'raw.parquet',frame)
    rows=[dict(name=s['name'],kind=s['kind'],parameters=s,**metrics(frame,s['name'])) for s in specs]
    result=dict(stage='tuning',source=source,model=model,seed=seed,target=target,seconds=time.time()-t0,metrics=rows,audit=audit,initialization=init,
                selection_available=str(frame.ts.max()+pd.Timedelta(hours=1)),validation_start=str(first),validation_end=str(frame.ts.max()))
    write_json(done,result);return result

def select(source,model,target):
    reports=[json.loads((OUT/'tuning'/source/model/f'seed{seed}'/target/'complete.json').read_text()) for seed in range(5)]
    specs=candidates();averages=[]
    for i,s in enumerate(specs):
        rows=[r['metrics'][i] for r in reports];assert all(r['name']==s['name'] for r in rows)
        averages.append(dict(**s,order=i,**{k:float(np.mean([r[k] for r in rows])) for k in ['coverage','width','interval_score']}))
    chosen={};fallback={}
    for kind in ['aci','nexcp','rescp']:
        subset=[r for r in averages if r['kind']==kind];valid=[r for r in subset if r['coverage']>=.89]
        fallback[kind]=not bool(valid)
        if valid:best=min(valid,key=lambda r:(r['interval_score'],r['width'],r['order']))
        else:best=min(subset,key=lambda r:(-r['coverage'],r['interval_score'],r['width'],r['order']))
        chosen[kind]=best
    result=dict(source=source,model=model,target=target,seeds=list(range(5)),averages=averages,chosen=chosen,fallback=fallback,
                parameters=dict(gamma=chosen['aci']['gamma'],**{'lambda':chosen['nexcp']['lambda']},temperature=chosen['rescp']['temperature']),
                selected_without_test_data=True,selection_available=max(r['selection_available'] for r in reports))
    write_json(OUT/'selected'/source/model/f'{target}.json',result);return result

def evaluate(job):
    model,seed,target=[job[k] for k in ['model','seed','target']];c=job.get('condition');t0=time.time()
    source='sim_baseline' if c else job['source'];ident=c['id'] if c else source
    out=OUT/'intervals'/ident/model/f'seed{seed}'/target;done=out/'complete.json'
    if done.exists():return json.loads(done.read_text())
    selected_path=OUT/'selected'/source/model/f'{target}.json';selected=json.loads(selected_path.read_text())
    if c:
        src=OUT/'predictions'/ident/model/f'seed{seed}'/'pred.parquet';df=pd.read_parquet(src)
        first=pd.Timestamp(c['evaluation_start']);audit={'source':str(src),'source_sha256':sha(src)}
    else:df,_,first,audit=original(source,model,seed)
    assert pd.Timestamp(selected['selection_available'])<=first
    specs=specs_from_params(selected['parameters'],ablations=bool(c))
    cp=OUT/'checkpoints'/f"cp_{ident}_{model}_{seed}_{target}.pkl"
    identity=dict(source=audit['source_sha256'],selected=sha(selected_path),engine=sha(HERE/'engine.py'),first=str(first),target=target,condition=c)
    changes=c['change_at'] if c else None
    if c and not c['scale']:changes={md.replace('-','_')+'_':f"{c['year']}-{md}" for md in ['11-09','11-16','11-23']}
    frame,diag,init,_=replay(df,target,first,specs,True,changes,checkpoint_path=cp,identity=identity)
    parquet(out/'raw.parquet',frame);parquet(out/'diagnostics.parquet',diag)
    periods={'all':np.ones(len(frame),dtype=bool)};recovery=[]
    if c and c['change_at']:
        change=pd.Timestamp(c['change_at']);ts=frame.ts
        periods.update(pre=(ts>=change-pd.Timedelta(days=7))&(ts+pd.Timedelta(hours=1)<=change),
                       crossing=(ts<change)&(ts+pd.Timedelta(hours=1)>change),
                       early=(ts>=change)&(ts<change+pd.Timedelta(days=7)),
                       late=(ts>=change+pd.Timedelta(days=7))&(ts<change+pd.Timedelta(days=28)))
        for s in specs:
            name=s['name'];cov=((frame.y>=frame[name+'_lo'])&(frame.y<=frame[name+'_hi'])).astype(float)
            f=pd.DataFrame({'covered':cov.to_numpy()},index=pd.DatetimeIndex(frame.ts))
            recovery.append(dict(method=name,**rolling_recovery(f.loc[f.index>=change],change)))
    rows=[]
    for period,mask in periods.items():
        f=frame.loc[mask];res=(f.y-f.p).to_numpy()
        for s in specs:
            rows.append(dict(period=period,method=s['name'],family='main' if s['name'] in ['swcp','aci','nexcp','dtaci','rescp'] else 'weight_ablation',
                             residual_mean=float(res.mean()),residual_sd=float(res.std()),residual_q05=float(np.quantile(res,.05)),residual_q95=float(np.quantile(res,.95)),**metrics(f,s['name'])))
    result=dict(stage='evaluation',condition=ident,model=model,seed=seed,target=target,seconds=time.time()-t0,metrics=rows,recovery=recovery,audit=audit,initialization=init,
                n=len(frame),last_issued=str(frame.ts.max()),raw_sha256=sha(out/'raw.parquet'),diagnostics_sha256=sha(out/'diagnostics.parquet'),selected_sha256=sha(selected_path))
    write_json(done,result);cp.unlink(missing_ok=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['forecast','tune','evaluate']);p.add_argument('--job',required=True);a=p.parse_args()
    result=globals()[a.stage](json.loads(a.job));print(json.dumps({k:v for k,v in result.items() if k not in ['metrics','recovery']}),flush=True)
