"""Colab CLI transport. Only file transfer and orchestration run on the client."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile

mode=sys.argv[1]
session=os.getenv("SDE_SESSION","sde-"+str(int(time.time())))
exe=shutil.which("colab")
if not exe:
    exe=str(Path(sysconfig.get_path("scripts",scheme=sysconfig.get_preferred_scheme("user")))/("colab.exe" if os.name=="nt" else "colab"))
if not Path(exe).is_file():
    sys.exit("Install google-colab-cli and sign in with colab sessions.")
cli=[exe]
if os.getenv("COLAB_AUTH"):
    cli.extend(["--auth",os.environ["COLAB_AUTH"]])

def call(action,*args,code=None):
    r=subprocess.run([*cli,action,"-s",session,*args],input=code,text=True,encoding="utf8",
                     stdout=subprocess.PIPE if code else None,check=True)
    if code:
        print(r.stdout,flush=True)
        return r.stdout

def remote(code):
    return call("exec","--timeout","180",code=code)

owned="SDE_SESSION" not in os.environ
if owned:
    call("new","--gpu","T4")
print("Session",session,flush=True)
try:
    with tempfile.TemporaryDirectory() as tmp:
        payload=Path(tmp)/"payload.zip"
        with zipfile.ZipFile(payload,"w",zipfile.ZIP_DEFLATED) as z:
            for base in ("src","scripts","configs","tests","legacy","references","data","outputs","run_all.sh","requirements.txt"):
                p=Path(base)
                for f in ([p] if p.is_file() else p.rglob("*")):
                    if not f.is_file() or "__pycache__" in f.parts:
                        continue
                    if base=="outputs" and f.suffix not in (".json",".complete") and not (mode=="--validate" and f.name=="bang6_N4.json.part"):
                        continue
                    if base=="data" and f.suffix not in (".json",".tes",".tra",".names"):
                        continue
                    z.write(f,"replication/"+f.as_posix())
        call("upload",str(payload),"/content/sde-upload.zip")
        start=remote(f"""
import os, zipfile, subprocess, pathlib
with zipfile.ZipFile('/content/sde-upload.zip') as z:
    z.extractall('/content')
p=pathlib.Path('/content/replication')
(p/'exit-code').unlink(missing_ok=True)
job=subprocess.Popen(['bash','-c','SDE_REMOTE=1 bash run_all.sh {mode}; echo $? >exit-code'],
 cwd=p,stdout=open(p/'run.log','w'),stderr=-2,start_new_session=True)
print('STARTED',job.pid)
""")
        if "STARTED" not in start:
            raise RuntimeError("Could not start remote job")
        while True:
            time.sleep(40 if mode=="--validate" else 12 if mode in ("--quick","--paper","--render","--validate") else 300)
            status=remote("""
from pathlib import Path
import zipfile
base=Path('/content/replication')
done=base/'exit-code'
print((base/'run.log').read_text(errors='replace')[-900:])
with zipfile.ZipFile('/content/sde-progress.zip','w',zipfile.ZIP_DEFLATED) as z:
    for root in ['outputs','results','results-paper','results-quick','validation','run.log','legacy.log']:
        folder=base/root
        for f in ([folder] if folder.is_file() else folder.rglob('*')):
            if f.is_file() and (root!='outputs' or f.suffix in ('.json','.complete')):
                z.write(f,f.relative_to(base))
print('EXIT='+done.read_text().strip() if done.exists() else 'RUNNING')
""")
            dest=Path(tmp)/"progress.zip"
            dest.unlink(missing_ok=True)
            call("download","/content/sde-progress.zip",str(dest))
            with zipfile.ZipFile(dest) as z:
                z.extractall(".")
            if "EXIT=0" in status:
                break
            if "RUNNING" not in status:
                sys.exit("Remote run failed. See run.log and legacy.log.")
finally:
    if owned:
        call("stop")
