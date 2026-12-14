#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-python3}"
if ! "$py" -V >/dev/null 2>&1; then py=python; fi
case "${1:-}" in
  ""|--train|--quick|--validate|--render|--paper) ;;
  *) echo "Usage: bash run_all.sh [--quick|--validate|--paper|--render]"; exit 2 ;;
esac
if [[ ! -d /content || ! -f /usr/local/bin/colab_kernel_launcher.py && -z "${COLAB_RELEASE_TAG:-}" && -z "${SDE_REMOTE:-}" ]]; then
  exec "$py" scripts/colab.py "${1:---train}"
fi
if [[ "${1:-}" == --quick || "${1:-}" == --validate ]]; then
  "$py" scripts/quick.py
  "$py" scripts/smoke.py
  [[ "$1" == --quick ]] && exit 0
  "$py" scripts/official.py
  "$py" scripts/analytic_check.py
  "$py" scripts/compare_sample.py
  set -- --paper
fi
if [[ "${1:-}" != --paper && "${1:-}" != --render ]]; then
  "$py" -c 'import torch; assert "T4" in torch.cuda.get_device_name()'
  bash scripts/legacy.sh >legacy.log 2>&1 &
  legacy=$!
  "$py" -u scripts/train.py
  wait "$legacy"
fi
"$py" scripts/report.py data results-paper
"$py" tests/check.py results-paper
if [[ "${1:-}" != --paper ]]; then
  "$py" scripts/report.py outputs results
  "$py" tests/check.py results
  "$py" scripts/verify.py results
fi
