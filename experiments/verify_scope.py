"""Audit the packaged experiment scope against the final manuscript."""
import csv
import hashlib
import json
import pyarrow.parquet as pq
from _paths import DATA, REPO

scope = json.loads((REPO / 'experiments/paper_scope.json').read_text())
assert scope == json.loads((DATA / 'paper_scope.json').read_text())
models = set(scope['predictors'])
methods = {m for e in scope['experiments'] for m in e['methods']}
excluded = ('none_mc', 'time_only', 'similarity_only')
issues = []
rows_checked = 0
parquet_checked = 0

def check(ok, location, detail):
    if not ok:
        issues.append({'file': str(location), 'detail': detail})

for path in sorted(DATA.rglob('*')):
    if not path.is_file():
        continue
    rel = path.relative_to(DATA).as_posix()
    check(not any(x in rel.lower() for x in ('recovery', 'alpha_summary', 'sim_2011', 'first24h_new', 'rng_')), rel, 'Unreported experiment file')
    check(not any(x in path.parts for x in ('xlstm', 'moderntcn', 'timemixer', 'patchtst', 'itransformer')), rel, 'Unreported predictor')
    if path.suffix == '.csv':
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            check(not any(any(c.startswith(x + '_') for x in excluded) for c in reader.fieldnames), rel, 'Unreported weight columns')
            for row in reader:
                rows_checked += 1
                check(not row.get('model') or row['model'] in models, rel, 'Predictor outside paper')
                check(not row.get('method') or row['method'] in methods, rel, 'Method outside paper')
                check(not any(x in row.get('contrast', '') for x in excluded), rel, 'Weight-ablation contrast')
                check(row.get('period') != 'first_24h', rel, 'Sub-day results belong only to the appendix early-window comparison')
                if 'phase2_mod11/' in rel:
                    check(row.get('method') in {'swcp', 'rescp'}, rel, 'Unreported buffer method')
                    check(not row.get('alpha') or float(row['alpha']) == .1, rel, 'Unreported target coverage')
                if 'mod13_17_early_windows' in rel:
                    check(row.get('method') in {'swcp', 'aci', 'rescp'} and row.get('window') != 'across_change', rel, 'Unreported early-window row')
                if rel == 'extra/aci_asym_sensitivity_summary.csv':
                    check(int(row['window']) == 2000 or row['period'] in {'first_7d', 'next_21d'}, rel, 'Unreported buffer/early-window cross-combination')
    if path.suffix == '.parquet' and rel.startswith('base/intervals/'):
        parquet_checked += 1
        columns = pq.read_schema(path).names
        check(not any(any(c.startswith(x + '_') for x in excluded) for c in columns), rel, 'Weight-ablation interval/diagnostic column')
        if path.name == 'raw.parquet':
            expected = {'ts', 'y', 'p'} | {m+s for m in scope['main_methods'] if m != 'spci' for s in ['_lo', '_hi']}
            check(set(columns) == expected, rel, 'Unexpected base interval schema')
    if path.name == 'mod6_selected_params.json':
        params = json.loads(path.read_text())
        check(len(params) == 4 and all(k.startswith('sim_baseline|') and k.split('|')[1] in models for k in params), rel, 'Unreported shape-selection dataset/model')
    if path.name == 'mod11_selected_params.json':
        params = json.loads(path.read_text())
        check(len(params) == 12 and all(k.split('|')[0] in {'W144_a10', 'W500_a10', 'W1000_a10'} and set(v) == {'temperature'} for k, v in params.items()), rel, 'Unreported buffer-selection parameters')

base = json.loads((DATA/'base/conditions.json').read_text())
opp = json.loads((DATA/'additional/phase3_mod12/conditions_opp.json').read_text())
check(len(base) == 38 and sum(bool(c['scale']) for c in base) == 36, 'base/conditions.json', 'Expected 36 changed and two maintained conditions')
check(len(opp) == 36, 'conditions_opp.json', 'Expected 36 opposite conditions')
check(len(list((DATA/'base/intervals').rglob('raw.parquet'))) == 800, 'base/intervals', 'Expected 800 dataset/predictor/seed/target runs')
check(parquet_checked == 1600, 'base/intervals', 'Expected interval and diagnostic files for 800 runs')

if (DATA/'manifest.json').exists():
    entries = json.loads((DATA/'manifest.json').read_text())['files']
    listed = {e['path'] for e in entries}
    actual = {p.relative_to(DATA).as_posix() for p in DATA.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    check(listed == actual, 'manifest.json', 'File list differs from release manifest')
    for entry in entries:
        p = DATA/entry['path']
        if not p.exists():
            continue
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(2**20), b''):
                h.update(chunk)
        check(h.hexdigest() == entry['sha256'], entry['path'], 'SHA-256 mismatch')

print(json.dumps({'passed': not issues, 'csv_rows_checked': rows_checked,
                  'interval_and_diagnostic_files_checked': parquet_checked,
                  'issues': issues[:30]}, indent=2))
raise SystemExit(bool(issues))
