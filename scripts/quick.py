"""Exercise simulation, features, regression and GPU training on a tiny split."""
import _bootstrap
import json
from pathlib import Path
import torch
import seminar
from logsig_rnn.seminar.data import simulate_dual
from logsig_rnn.seminar.features import global_signature

assert "T4" in torch.cuda.get_device_name()
torch.manual_seed(2019)
t,w,y,_ = simulate_dual(96,1.,2019,n_steps=200,keep_every=4)
x = global_signature(t,w,3,torch.device("cuda")).float().cuda()
target = torch.as_tensor(y,device="cuda",dtype=torch.float32).reshape(-1,1)
model = torch.nn.Linear(x.size(1),1).cuda()
opt = torch.optim.Adam(model.parameters(),lr=.01)
for _ in range(50):
    opt.zero_grad()
    loss = (model(x[:72])-target[:72]).square().mean()
    loss.backward()
    opt.step()
mse = (model(x[72:])-target[72:]).square().mean()
assert torch.isfinite(mse)
jobs=seminar._jobs(seminar.ALL_JOBS)
assert len(seminar.ext.jobs_long()) == 32
result=dict(device=torch.cuda.get_device_name(),jobs=len(jobs),quick_mse=mse.item())
Path("results-quick").mkdir(exist_ok=True)
Path("results-quick/smoke.json").write_text(json.dumps(result,indent=2))
print(result)
