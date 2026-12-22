"""Five delayed calibrators and matched ablations; no future outcomes in state.

DtACI: deterministic mean expert of Gibbs/Candes Alg2; stale gradients and
losses use the alpha and score distribution saved at issuance. Empirical CP
inverse uses inclusive alpha critical values at mass-point ties.
Time CP: fixed model split CP, truncated to W eligible observations, elapsed
10-minute weights, and test-point mass 1 at +infinity. Not full CP_LS.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import copy, functools, math, pickle, sys
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import torch

HOUR=3_600_000_000_000
TENMIN=600_000_000_000
GAMMAS=np.array([.001,.002,.004,.008,.016,.032,.064,.128])
ETA=math.sqrt(3*(math.log(2*8*500)+1)/(500*.9**2*.1**2))

@functools.lru_cache(maxsize=1)
def reservoir_parameters():
    sys.path.insert(0,str(code_path('experiments/forecasting', '')))
    from run_rescp import Reservoir,RES_HP
    r=Reservoir(**RES_HP).to(torch.device('cpu'))
    r.get_states(torch.zeros((1,1,1)),bidir=False)
    return r._internal_weights.clone(),r._input_weights.clone()

def nexcp_quantile(scores,issued_ns,now_ns,lam,alpha=.1):
    weights=np.power(lam,(now_ns-np.asarray(issued_ns))/TENMIN)
    order=np.argsort(scores,kind='stable');v=np.asarray(scores)[order]
    total=weights.sum()+1.0
    cumulative=np.cumsum(weights[order])/total
    j=int(np.searchsorted(cumulative,1-alpha,side='left'))
    return (float(v[j]) if j<len(v) else np.inf),weights/total,1/total

def dt_quantiles(sorted_scores,alphas):
    n=len(sorted_scores)
    # q(a)=largest score whose critical alpha >=a, including +infinity.
    # This defines and tests ties explicitly instead of silently mixing CDFs.
    critical=1-np.arange(n+1,dtype=float)/(n+1)
    pos=np.searchsorted(-critical,-np.asarray(alphas),side='right')-1
    augmented=np.r_[sorted_scores,np.inf]
    return np.where(pos<0,-np.inf,augmented[np.maximum(pos,0)])

def dt_beta(sorted_scores,score):
    return 1-float(np.searchsorted(sorted_scores,score,side='left'))/(len(sorted_scores)+1)

def dt_update(alphas,weights,issued_alphas,beta):
    u=beta-issued_alphas
    losses=.1*u-np.minimum(u,0)
    logw=np.log(weights)-ETA*losses
    logw-=logw.max();w=np.exp(logw);w=w/w.sum()
    w=.999*w+.001/len(w)
    return alphas+GAMMAS*(.1-(issued_alphas>beta)),w/w.sum()

class Calibrators:
    def __init__(self,mu,sd,specs,window=2000,draws=2000,nq=100,diagnostics=False,change_ns=None):
        self.mu=float(mu);self.sd=float(sd);self.specs=copy.deepcopy(specs)
        self.window=window;self.draws=draws;self.nq=nq;self.diagnostics=diagnostics;self.change_ns=change_ns
        self.W,self.U=reservoir_parameters();self.h=torch.zeros((1,512));self.n_seen=0
        self.residuals=deque(maxlen=window);self.states=deque(maxlen=window);self.times=deque(maxlen=window)
        self.pending={};self.aci={s['name']:.1 for s in specs if s['kind']=='aci'}
        self.dt={s['name']:(np.full(8,.1),np.full(8,1/8)) for s in specs if s['kind']=='dtaci'}
        self.generators={s['name']:torch.Generator(device='cpu').manual_seed(0) for s in specs if s['kind'] in ['rescp','none_mc','time_only','similarity_only']}
        self.lb=torch.linspace(.001,.099,nq);self.ub=.9+self.lb;self.beta=np.linspace(.001,.099,nq)
        self.last_issue=None;self.last_maturity=None

    def observe(self,issued_ns,residual,now_ns):
        issued_ns=int(issued_ns);now_ns=int(now_ns)
        assert issued_ns+HOUR<=now_ns,'Premature target'
        assert self.last_maturity is None or issued_ns>self.last_maturity,'Out-of-order or repeated target'
        item=self.pending.pop(issued_ns)
        r=float(residual);assert np.isfinite(r)
        for name,a in self.aci.items():
            if name in item['intervals']:
                lo,hi=item['intervals'][name]
                self.aci[name]=float(np.clip(a+self._spec(name)['gamma']*(.1-float(r<lo or r>hi)),.005,.5))
        for name,(alphas,weights) in self.dt.items():
            if name in item['dt']:
                old=item['dt'][name];beta=dt_beta(old['scores'],abs(r))
                # Exact tie identity between emitted nested intervals and beta.
                assert np.array_equal(old['alphas']>beta,abs(r)>old['q'])
                self.dt[name]=dt_update(alphas,weights,old['alphas'],beta)
        x=torch.tensor([[(r-self.mu)/self.sd]],dtype=torch.float32)
        self.h=.2*self.h+torch.tanh(self.W@self.h.T+self.U@x.T).T
        self.n_seen+=1
        if item['state'] is not None:
            self.residuals.append(r);self.states.append(item['state']);self.times.append(issued_ns)
        self.last_maturity=issued_ns

    def _spec(self,name):return next(s for s in self.specs if s['name']==name)

    def issue(self,now_ns,prediction,evaluate):
        now_ns=int(now_ns)
        assert self.last_issue is None or now_ns>self.last_issue
        assert not self.pending or min(self.pending)+HOUR>now_ns,'Mature records must be delivered before issue'
        q=(self.h[0]/torch.linalg.norm(self.h[0]).clamp_min(1e-12)).clone() if self.n_seen else None
        item={'state':q,'intervals':{},'dt':{}}
        values={};diag={}
        if evaluate:
            rb=np.asarray(self.residuals,dtype=float);absrb=np.abs(rb);assert len(rb)>0
            tt=np.asarray(self.times,dtype=np.int64);sortedabs=np.sort(absrb)
            rt=torch.as_tensor(rb,dtype=torch.float32)
            linear=torch.arange(1,len(rb)+1,dtype=torch.float32)
            statebuf=torch.stack(list(self.states));cos=statebuf@q
            for spec in self.specs:
                name=spec['name'];kind=spec['kind'];weights=None
                if kind=='swcp':
                    qs=np.quantile(rb,np.r_[self.beta,.9+self.beta]);j=np.argmin(qs[self.nq:]-qs[:self.nq]);lo,hi=qs[j],qs[self.nq+j]
                elif kind=='aci':
                    a=self.aci[name];level=min(1.,np.ceil((len(rb)+1)*(1-a))/len(rb));z=np.quantile(absrb,level);lo,hi=-z,z
                    diag[name+'_alpha']=a
                elif kind=='nexcp':
                    z,w,test_mass=nexcp_quantile(absrb,tt,now_ns,spec['lambda']);lo,hi=-z,z
                    diag[name+'_test_mass']=test_mass
                elif kind=='dtaci':
                    a,w=self.dt[name];mean_a=float(w@a);qs=dt_quantiles(sortedabs,np.r_[mean_a,a]);z=qs[0];lo,hi=-z,z
                    item['dt'][name]={'scores':sortedabs.copy(),'alphas':a.copy(),'q':qs[1:].copy()}
                    diag[name+'_alpha']=mean_a;diag[name+'_mean_gamma']=float(w@GAMMAS)
                else:
                    sim=torch.softmax(cos/spec.get('temperature',.3),dim=0)
                    weights={'rescp':sim*linear,'none_mc':torch.ones_like(linear),'time_only':linear,'similarity_only':sim}[kind]
                    weights=weights/weights.sum()
                    samples=rt[torch.multinomial(weights,self.draws,replacement=True,generator=self.generators[name])]
                    qs=torch.quantile(samples,torch.cat([self.lb,self.ub]));j=torch.argmin(qs[self.nq:]-qs[:self.nq]);lo=float(qs[j]);hi=float(qs[self.nq+j])
                assert not np.isnan(lo) and not np.isnan(hi)
                item['intervals'][name]=(float(lo),float(hi));values[name]=(prediction+lo,prediction+hi)
                if self.diagnostics and weights is not None:
                    w=weights.numpy();mean=float(w@rb)
                    diag.update({name+'_ess':float(1/(w@w)),name+'_weighted_mean':mean,name+'_weighted_sd':float(np.sqrt(max(0,w@(rb*rb)-mean*mean))),name+'_age_hours':float(w@((now_ns-tt)/HOUR))})
                    if self.change_ns is not None:
                        # post condition: first target observation > changed action
                        changes=self.change_ns if isinstance(self.change_ns,dict) else {'':self.change_ns}
                        for tag,change in changes.items():
                            pre=tt+HOUR<=change;post=tt>=change;cross=~(pre|post)
                            for label,mask in [('pre',pre),('crossing',cross),('post',post)]:diag[name+'_'+tag+label+'_mass']=float(w[mask].sum())
            diag['buffer_n']=len(rb);diag['last_available_issued_ns']=int(tt[-1])
        self.pending[now_ns]=item;self.last_issue=now_ns
        return values,diag

    def checkpoint(self):return pickle.dumps(self,protocol=5)
    @staticmethod
    def restore(data):return pickle.loads(data)

def specs_from_params(params,ablations=False):
    specs=[{'name':'swcp','kind':'swcp'},{'name':'aci','kind':'aci','gamma':params['gamma']},
           {'name':'nexcp','kind':'nexcp','lambda':params['lambda']},{'name':'dtaci','kind':'dtaci'},
           {'name':'rescp','kind':'rescp','temperature':params['temperature']}]
    if ablations:
        specs += [{'name':k,'kind':k,'temperature':params['temperature']} for k in ['none_mc','time_only','similarity_only']]
    return specs

def replay(df,target,evaluation_start,specs,diagnostics=False,change=None,checkpoint_at=None,restore=False,checkpoint_path=None,identity=None):
    ts=pd.DatetimeIndex(df.ts);ns=ts.asi8
    assert ts.is_unique and ts.is_monotonic_increasing
    first=int(np.searchsorted(ns,pd.Timestamp(evaluation_start).value));assert first<len(df)
    r=(df['y_'+target]-df['p_'+target]).to_numpy();p=df['p_'+target].to_numpy()
    known=(np.arange(len(df))<first)&(ns+HOUR<=ns[first]);assert known.any()
    mu=float(r[known].mean());sd=float(r[known].std()+1e-8)
    change_ns={k:pd.Timestamp(v).value for k,v in change.items()} if isinstance(change,dict) else pd.Timestamp(change).value if change is not None else None
    engine=Calibrators(mu,sd,specs,diagnostics=diagnostics,change_ns=change_ns)
    next_obs=0;records=[];diags=[];snapshot=None;next_k=0
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        bundle=pickle.loads(Path(checkpoint_path).read_bytes())
        assert bundle['identity']==identity,'Checkpoint inputs/protocol differ'
        engine=bundle['engine'];next_obs=bundle['next_obs'];next_k=bundle['next_k'];records=bundle['records'];diags=bundle['diags']
    for k in range(next_k,len(df)):
        while next_obs<k and ns[next_obs]+HOUR<=ns[k]:
            engine.observe(ns[next_obs],r[next_obs],ns[k]);next_obs+=1
        bounds,diag=engine.issue(ns[k],float(p[k]),k>=first)
        if k>=first:
            row={'ts':ts[k],'y':float(df['y_'+target].iloc[k]),'p':float(p[k])}
            for name,(lo,hi) in bounds.items():row[name+'_lo']=lo;row[name+'_hi']=hi
            records.append(row);diags.append({'ts':ts[k],**diag})
        if checkpoint_at is not None and k==checkpoint_at:
            snapshot=engine.checkpoint()
            if restore:engine=Calibrators.restore(snapshot)
        if checkpoint_path is not None and (k+1)%1008==0:
            path=Path(checkpoint_path);path.parent.mkdir(parents=True,exist_ok=True)
            bundle=dict(identity=identity,engine=engine,next_obs=next_obs,next_k=k+1,records=records,diags=diags)
            tmp=path.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(bundle,protocol=5));tmp.replace(path)
    return pd.DataFrame(records),pd.DataFrame(diags),{'normalization_n':int(known.sum()),'mu':mu,'sd':sd,'normalization_last_available':str(ts[known][-1]+pd.Timedelta(hours=1)),'first_evaluation':str(ts[first])},snapshot

def metrics(frame,name):
    lo=frame[name+'_lo'].to_numpy();hi=frame[name+'_hi'].to_numpy();y=frame.y.to_numpy()
    empty=lo>hi;unbounded=~np.isfinite(lo)|~np.isfinite(hi)
    cov=(y>=lo)&(y<=hi);width=np.where(empty,0.,hi-lo)
    score=np.full(len(y),np.inf);finite=~empty&~unbounded
    score[finite]=width[finite]+20*np.maximum(lo[finite]-y[finite],0)+20*np.maximum(y[finite]-hi[finite],0)
    return {'n':len(y),'coverage':float(cov.mean()),'width':float(width.mean()),'interval_score':float(score.mean()),'upper_miss':float((y>hi).mean()),'lower_miss':float((y<lo).mean()),'empty_n':int(empty.sum()),'unbounded_n':int((unbounded&~empty).sum())}
