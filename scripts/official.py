"""Five full-size clean models, official seed 0. Independent of the training cache."""
import _bootstrap, seminar
from logsig_rnn.seminar.runner import execute
import torch
assert 'T4' in torch.cuda.get_device_name()
for j in reversed(seminar.et.jobs_clean([0])[:5]):
    j['extra']=[]
    print(j['model'],flush=True)
    for result in execute(j,root='validation/official'):
        print(result['test_mse'],flush=True)
