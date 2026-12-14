#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND=Agg
mkdir -p .legacy outputs/pen
if [[ ! -f .legacy/ready ]]; then
  (cd .legacy && bash ../legacy/setup.sh && touch ready)
fi
cd legacy
for suffix in tra tes; do cp "../data/pen/pendigits-orig.$suffix" "pendigits-orig.$suffix.txt"; done
run_pen() {
  local name="$1" script="$2"
  shift 2
  local dest="../outputs/pen/$name.json"
  if [[ ! -s "$dest" ]]; then
    if [[ "$script" == pen_bang6.py ]]; then
      ../.legacy/py37/bin/python -u "$script" 4 "$dest.part" "$@"
    else
      ../.legacy/py37/bin/python -u "$script" "$dest.part" "$@"
    fi
    if grep -q 'LOI:' "$dest.part"; then echo "Failed evaluation $name"; exit 1; fi
    mv "$dest.part" "$dest"
  fi
}
run_pen bang6_N4 pen_bang6.py 2,3,4,5,6 0
run_pen tho pen_tho.py 60 0
run_pen tho_seed0_40epoch pen_tho.py 40 0
run_pen tho_seed1 pen_tho.py 60 1
