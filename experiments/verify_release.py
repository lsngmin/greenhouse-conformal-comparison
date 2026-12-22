"""Check the final package against saved results without rerunning model training."""
import hashlib,json,re
import numpy as np
import pandas as pd
from _paths import DATA,REPO
META=json.loads((REPO/'experiments/submission_manifest.json').read_text())
issues=[];checks=0
methods={'SWCP':'swcp','ACI':'aci','Time-decay CP':'nexcp','DtACI':'dtaci','ResCP':'rescp','SPCI':'spci','ACI-asym':'aci_asym','SWCP-sym':'swcp_sym','ResCP-sym':'rescp_sym','Time-decay CP-asym':'nexcp_asym'}
periods={'First 7 days':'first_7d','Next 21 days':'next_21d'}
def csv(p):return pd.read_csv(DATA/p)
def rows(label):
 item=next(x for x in META['tables'] if x['label']==label)
 for line in (DATA/item['file']).read_text().splitlines():
  if '&' not in line or not line.rstrip().endswith('\\\\'):continue
  cells=[c.strip() for c in line.rstrip()[:-2].split('&')]
  if any(c in methods for c in cells):yield cells

def verify(got,expected,where):
 global checks
 for i,(g,e) in enumerate(zip(got,expected)):
  if '\\infty' in g:v=np.inf
  elif g=='--':continue
  else:
   nums=re.findall(r'[+-]?\d+(?:\.\d+)?',g)
   if len(nums)!=1:raise ValueError((where,g))
   v=float(nums[0])
  checks+=1
  if not (np.isinf(v) and np.isinf(e)) and not abs(v-e)<=.00500001:issues.append({'where':where,'column':i,'manuscript':v,'source':float(e)})
assert len(META['tables'])==18
for item in META['figures']:
 assert hashlib.sha256((DATA/'figures'/item['file']).read_bytes()).hexdigest()==item['sha256']
# Measured aggregates include only the two final predictors.
a=csv('tables_data/measured_summary.csv');country=None
for c in rows('tab:measured_calibration'):
 if c[0]:country={'Korea':'kangwon','Netherlands':'agc1_ref'}[c[0]]
 m=methods[c[1]];expected=[]
 for target in ['T','RH']:
  z=a[(a.condition==country)&(a.target==target)&(a.method==m)].iloc[0]
  expected.extend(z[['cov','unb','width','is']])
 verify(c[2:],expected,f'measured {country} {m}')
a=csv('tables_data/simulation_by_year.csv');year=None;period=None
for c in rows('tab:results-simulation'):
 if c[0]:year=int(c[0])
 if c[1]:period=periods[c[1]]
 m=methods[c[2]];expected=[]
 for target in ['T','RH']:
  z=a[(a.year==year)&(a.period==period)&(a.target==target)&(a.method==m)].iloc[0]
  expected.extend(z[['cov','width','is']])
 verify(c[3:],expected,f'simulation {year} {period} {m}')
a=csv('tables_data/shape_comparison.csv');period=None
for c in rows('tab:results-symmetry'):
 if c[0]:period=periods[c[0]]
 m=methods[c[1]];expected=[]
 for target in ['T','RH']:
  z=a[(a.period==period)&(a.target==target)&(a.method==m)].iloc[0];expected.extend(z[['cov','width','is']])
 verify(c[2:],expected,f'shape {period} {m}')
a=pd.concat([csv('additional/phase3_mod12/mod12_opp_summary.csv'),csv('spci_complete/spci_opp_summary.csv')]);period=None
for c in rows('tab:results-opposite'):
 if c[0]:period=periods[c[0]]
 m=methods[c[1]];expected=[]
 for target in ['T','RH']:
  z=a[(a.period==period)&(a.target==target)&(a.method==m)].iloc[0]
  expected.extend([z['cov'],z.unb_pct,np.inf if z.unb_pct else z.width_fin,np.inf if z.unb_pct else z.is_fin])
 verify(c[2:],expected,f'opposite {period} {m}')
a=csv('additional/phase2_mod11/mod11_buffer_W_summary.csv');b=csv('extra/aci_asym_sensitivity_summary.csv');period=None;window=None
for c in rows('tab:buffer-sensitivity'):
 if c[0]:period=periods[c[0]]
 if c[1]:window=int(c[1].replace(',',''))
 m=methods[c[2]];expected=[]
 for target in ['T','RH']:
  if m=='aci_asym':z=b[(b.period==period)&(b.target==target)&(b.window==window)].iloc[0];expected.extend(z[['cov','width','isc']])
  else:z=a[(a.period==period)&(a.target==target)&(a.window==window)&(a.method==m)].iloc[0];expected.extend(z[['cov','width_fin','is_fin']])
 verify(c[3:],expected,f'buffer {period} {window} {m}')
a=csv('additional/phase1/mod13_17_early_windows_summary.csv');win=None
for c in rows('tab:early-windows'):
 if c[0]:win={'1~h':'post_1h','6~h':'post_6h','24~h':'post_24h','3~d':'post_3d','7~d':'post_7d'}[c[0].split(' ')[0]]
 m=methods[c[1]];expected=[]
 for target in ['T','RH']:
  if m=='aci_asym':z=b[(b.period==('first_7d' if win=='post_7d' else win))&(b.target==target)&(b.window==2000)].iloc[0];expected.extend(z[['cov','width','isc']])
  else:z=a[(a.window==win)&(a.target==target)&(a.method==m)].iloc[0];expected.extend(z[['cov_mean','width_fin_mean','is_fin_mean']])
 verify(c[2:],expected,f'early {win} {m}')
# Predictor-stratified means and sample SDs: first average scenarios within each seed.
a=csv('base/analysis/condition_seed_metrics.csv');a=a[a.model.isin(['lgbm','gru'])&a.period.isin(['early','late'])].copy();a['cov']=a.coverage*100;a['is']=a.interval_score;a['period']=a.period.map({'early':'first_7d','late':'next_21d'})
bb=csv('additional/phase2_mod6/mod6_sim_per_run.csv');bb=bb[bb.method=='aci_asym'].copy();bb['cov']=bb.coverage*100;bb['is']=bb.interval_score;bb['seed']=bb.seed.str.replace('seed','').astype(int)
a=pd.concat([a,bb]);a=a.groupby(['period','model','target','method','seed'])[['cov','width','is']].mean();a=a.groupby(['period','model','target','method']).agg(['mean','std']);period=None;model=None
for c in rows('tab:predictor-stratified'):
 if c[0]:period=periods[c[0]]
 if c[1]:model={'LightGBM':'lgbm','GRU':'gru'}[c[1]]
 m=methods[c[2]];expected=[]
 for target in ['T','RH']:expected.extend(a.loc[(period,model,target,m)].to_numpy())
 observed=[]
 for cell in c[3:]:observed.extend(re.findall(r'[+-]?\d+(?:\.\d+)?',cell))
 verify(observed,expected,f'stratified {period} {model} {m}')
result={'checked_numeric_cells':checks,'issues':issues,'submitted_tables':len(META['tables']),'exact_figure_files':len(META['figures']),'scope':'Tables 7-10 and 16-18 checked against archived result CSVs. Other tables are preserved manuscript extracts; no claim that all reported cells were independently recomputed.'}
print(json.dumps(result,indent=2))
raise SystemExit(bool(issues))
