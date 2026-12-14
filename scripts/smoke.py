"""Reduced training with production feature, variant and model code."""
import _bootstrap
import json
from pathlib import Path
import numpy as np
import torch
import seminar
from logsig_rnn import pen
from logsig_rnn.seminar import data, equations, variants, models
from logsig_rnn.seminar import experiments_train as et

device=torch.device('cuda')
assert 'T4' in torch.cuda.get_device_name()
out=Path('results-quick')
out.mkdir(exist_ok=True)
checks={}

def record(name, value):
    assert np.isfinite(value) and value>=0, (name,value)
    checks[name]=float(value)
    print(name,value,flush=True)
    (out/'reduced.json').write_text(json.dumps(checks,indent=2))

def sample(horizon):
    t,w,y,i=data.simulate_dual(128,horizon,2019,n_steps=2000,keep_every=2)
    return data.GridData(t,w,{'strat':y,'ito':i},96,horizon,2019)

def test(d,key,variant=et.CLEAN,model='logsig_rnn',**opts):
    t,w,_=variants.build(d,variant)
    assert np.isfinite(w).all()
    spec=models.model_spec(model,**opts)
    x=models.model_inputs(spec,t,w,device)
    y=torch.as_tensor(d.y['strat'],dtype=torch.float64)
    r=models.fit_evaluate(spec,x,y,d.n_train,0,device,train_cfg={'max_iters':5})
    assert len(r['test_pred'])==d.n_samples-d.n_train
    record(key,r['test_mse'])

d=sample(1.)
for model in et.FIVE:
    test(d,model,model=model)
for fill in sorted(set(et.FILLS6+et.FILLS9)):
    test(d,'fill/'+fill,et.missing_variant('mcar',.2,True,fill))
for v in et.mechanism_variants()+et.denoise_variants()+[et.dose_variant(.3),et.endonly_variant(.2),
        et.missing_variant('mcar',.5,False,'linear'),seminar.eh.tail_variant(5)]:
    test(d,'variant/'+v['name'],v)
for n,m in [(1,2),(8,3),(16,4)]:
    test(d,f'grid/{n}/{m}',n_segments=n,depth=m)
for k in (10,200,500):
    test(d,f'steps/{k}',model='lstm0',steps=k)
test(sample(10.),'T10',n_segments=16)
for key,eq in equations.EQUATIONS.items():
    t,w,y=equations.simulate(eq,48,2019,n_steps=2000,keep_every=2)
    if y.ndim==2:
        y=y[:,0]
    ext=data.GridData(t,w,{'strat':y},36,1.,2019,{'hurst':eq.hurst,'label':eq.label})
    test(ext,'eq/'+key)
    if key in seminar.eg.KRIG:
        test(ext,'kriging/'+key,et.missing_variant('mcar',.2,True,seminar.eg.KRIG[key]))

tr,y=pen.load_pendigits_orig('data/pen/pendigits-orig.tra')
te,z=pen.load_pendigits_orig('data/pen/pendigits-orig.tes')
assert (len(tr),len(te))==(7494,3498)
for mode in ['time','index','raw','zero']:
    def features(paths,drop):
        if mode=='zero':
            return pen.pen_zero_fill(paths,drop,777)
        if mode=='raw':
            return pen.pen_paths(paths,drop,777)
        return pen.pen_logsig_job(paths,drop,777,4,4,mode=='time')
    scores=pen.pen_classifier_job(features(tr[:256],0.),y[:256],
        [features(te[:64],r) for r in (0.,.2)],z[:64],epochs=2,raw=mode in ('raw','zero'))
    for i,v in enumerate(scores['acc']):
        assert v<=100
        record(f'pen/{mode}/{i}',v)
print('SMOKE_OK',len(checks))
