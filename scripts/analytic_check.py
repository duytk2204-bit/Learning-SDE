import _bootstrap, seminar, torch, json
from pathlib import Path
folder = Path('results-quick/analytic')
folder.mkdir(exist_ok=True,parents=True)
for key in ('baselines','counterexample','bayes','tail_floor','ext_bayes','geometry','interpolation','properties','truncation','olr_floor','gen_floor'):
    print(key,flush=True)
    kw = {'gen_floor':dict(n_outer=20,n_inner=4,keys=['paper_mean']),'bayes':dict(n_outer=20,n_inner=4),'tail_floor':dict(n_outer=20,n_inner=4),
          'ext_bayes':dict(n_outer=20,n_inner=4,keys=['ou_pi','mat']),
          'olr_floor':dict(n_datasets=2,fine_grid=False),'truncation':dict(max_depth=5)}.get(key,{})
    file=folder/(key+'.json')
    if not file.exists():
        seminar.ea.ANALYTIC[key](str(folder),torch.device('cuda'),**kw)
    assert json.loads(file.read_text())
print('ANALYTIC_OK')
