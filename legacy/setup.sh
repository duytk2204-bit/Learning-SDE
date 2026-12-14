set -eo pipefail
curl -fLsS https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
[ -x py37/bin/python ] || ./bin/micromamba create -y -q -p $PWD/py37 -c conda-forge python=3.7 pip
P=$PWD/py37/bin/python
$P -m pip install -q numpy==1.16.5
$P -m pip install -q tensorflow==1.14.0 Keras==2.2.4 h5py==2.10.0 protobuf==3.19.6 scipy==1.3.3 \
    scikit-learn==0.20.3 matplotlib==2.2.4 pandas==0.25.3 seaborn==0.9.0 tqdm fbm==0.3.0
$P -m pip install -q --no-build-isolation esig==0.6.31

