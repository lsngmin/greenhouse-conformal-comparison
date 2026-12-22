"""Calendar-corrected trajectories, common baseline snapshots and durable resume."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import argparse,hashlib,json,os,pickle,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import casadi
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rescp_v2'))
sys.path.insert(0,str(code_path('experiments/simulation', '')))
from calendar_adapter import CalendarWeatherRepository,synchronize_clock
from sim_common import make,ctx_of,record,RuleBasedController
OUT=data_path('base')

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with casadi.global_pickle_context():blob=pickle.dumps(value,protocol=5)
    tmp=path.with_suffix('.tmp');tmp.write_bytes(blob);tmp.replace(path)
def load(path):
    with casadi.global_unpickle_context():return pickle.loads(path.read_bytes())
def new_env(start,season=130):
    env,rb,scenario=make(start_day=start.dayofyear,year=start.year,season=season)
    env.weather_repository=CalendarWeatherRepository(str(code_path('third_party/GreenLight-Gym', 'gl_gym/data/weather')))
    env.reset(seed=0,options={'scenario':scenario})
    assert env.dt==600 and rb['temp_setpoint_day']==19.5 and rb['temp_setpoint_night']==16.5 and rb['rh_max']==85 and rb['heat_deadzone']==5
    return env,RuleBasedController(**rb),rb
def step(env,ctl,rb,start,change,typ,scale):
    now=synchronize_clock(env,start);changed=scale>0 and now>=change
    delta=scale if changed and typ in ['temperature','combined'] else 0
    ctl.temp_setpoint_day=rb['temp_setpoint_day']+delta;ctl.temp_setpoint_night=rb['temp_setpoint_night']+delta
    ctl.rh_max=85-5*scale if changed and typ in ['humidity','combined'] else 85
    u=ctl.predict(ctx_of(env))
    _,_,term,trunc,info=env.step(u.astype(np.float32))
    assert not term and not trunc,('early_simulation_termination',now)
    at=synchronize_clock(env,start)
    row=record(env,ctl)
    row.update(ts=at,action_at=now,changed_action=changed,applied_heat_day=ctl.temp_setpoint_day,applied_heat_night=ctl.temp_setpoint_night,applied_rh=ctl.rh_max)
    row.update({f'x_{i}':float(v) for i,v in enumerate(env.x)})
    row.update({f'u_{i}':float(v) for i,v in enumerate(env.u)})
    row.update({k:float(info[k]) for k in ['heat_cost','elec_cost','co2_cost','revenue','profit']})
    assert np.isfinite(env.x).all()
    return row

def run(condition):
    c=condition;ident=c['id'];year=c['year'];start=pd.Timestamp(f'{year}-08-14')
    change=pd.Timestamp(c['change_at']) if c['change_at'] else pd.Timestamp.max
    end=pd.Timestamp(c['evaluation_end'])+pd.Timedelta(minutes=50)
    out=OUT/'trajectories';out.mkdir(parents=True,exist_ok=True)
    dest=out/f'{ident}.parquet';meta=out/f'{ident}.json';cp=OUT/'checkpoints'/f'sim_{ident}.pkl'
    if meta.exists():
        m=json.loads(meta.read_text());assert hashlib.sha256(dest.read_bytes()).hexdigest()==m['sha256'];return m
    t0=time.time();restored=None
    if cp.exists():env,ctl,rb,rows=load(cp);restored='resume'
    elif c['scale']:
        env,ctl,rb,rows=load(OUT/'branches'/f'{year}_{change:%m-%d}.pkl');restored='common_baseline_snapshot'
    else:env,ctl,rb=new_env(start);rows=[]
    branch_dates={pd.Timestamp(f'{year}-{md}') for md in ['11-09','11-16','11-23']}
    while synchronize_clock(env,start)<end:
        now=synchronize_clock(env,start)
        if not c['scale'] and now in branch_dates:
            save(OUT/'branches'/f'{year}_{now:%m-%d}.pkl',(env,ctl,rb,rows))
        rows.append(step(env,ctl,rb,start,change,c['type'],c['scale']))
        if env.timestep%1008==0:save(cp,(env,ctl,rb,rows))
    df=pd.DataFrame(rows).set_index('ts')
    assert df.index[-1]==end and len(df)==int((end-start)/pd.Timedelta(minutes=10))
    assert df.index.is_unique and np.all(np.diff(df.index.asi8)==600_000_000_000)
    numeric=df.select_dtypes('number');assert np.isfinite(numeric.to_numpy()).all()
    expected_tail=pd.date_range(pd.Timestamp(c['evaluation_end']),end,freq='10min')
    assert len(expected_tail)==6 and expected_tail.isin(df.index).all()
    if c['scale']:
        base=pd.read_parquet(out/f'{year}_baseline.parquet')
        before=df.index<=change
        assert df.loc[before].equals(base.loc[df.index[before]]),'Prechange trajectory differs'
        assert df.loc[df.changed_action,'action_at'].iloc[0]==change
    tmp=dest.with_suffix('.tmp');df.to_parquet(tmp);tmp.replace(dest)
    m={**c,'n':len(df),'start_observation':str(df.index[0]),'last_observation':str(df.index[-1]),
       'last_forecast_issued':str(pd.Timestamp(c['evaluation_end'])-pd.Timedelta(minutes=10)),
       'last_target_complete':True,'completion':'all planned integration steps completed; administrative environment guard is 130 days',
       'seconds':time.time()-t0,'restored_from':restored,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    meta.write_text(json.dumps(m,indent=2));cp.unlink(missing_ok=True);env.close()
    print(json.dumps(m),flush=True);return m

def validate():
    start=pd.Timestamp('2011-11-08');change=start+pd.Timedelta(days=1)
    env,ctl,rb=new_env(start,3);rows=[]
    for _ in range(144):rows.append(step(env,ctl,rb,start,change,'baseline',0))
    path=OUT/'checkpoints/simulator_validation.pkl';save(path,(env,ctl,rb,rows))
    resumed,rc,rr,_=load(path)
    a=[];b=[]
    for _ in range(30):
        a.append(step(env,ctl,rb,start,change,'combined',2))
        b.append(step(resumed,rc,rr,start,change,'combined',2))
    assert pd.DataFrame(a).equals(pd.DataFrame(b))
    assert env.np_random.bit_generator.state==resumed.np_random.bit_generator.state
    baseline,bc,br,_=load(path)
    row=step(baseline,bc,br,start,change,'baseline',0)
    assert not np.array_equal(baseline.u,env.u)
    report={'passed':True,'actual_ode_steps':205,'checkpoint_pending_simulation_time':str(change),
            'resumed_state_action_record_equal':True,'simulator_rng_equal':True,'branch_from_identical_full_state':True,
            'full_period_completion_gate':'checked separately for every production trajectory before forecasting'}
    (OUT/'simulator_resume_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    path.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validate',action='store_true');p.add_argument('--condition');a=p.parse_args()
    if a.validate:validate()
    else:run(json.loads(a.condition))
