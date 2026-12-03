#!/usr/bin/env bash
# Compute every method on every molecule in work/molecules.json, then build the game database.
# Everything is resumable: rerun to pick up where it stopped (finished molecules are skipped).
#
# Usage (from the is-it-planar env):  bash run_all.sh
#
# Order: force-field parameterization; the force fields and GFN2-xTB (cheap, in parallel)
# alongside AIMNet2 (the reference); then ANI-2x and MACE-OFF small; MACE-OFF medium last,
# as it is by far the slowest. Each method does: main scan (run_method.py), scan extension
# (extend_scan.py), planar re-check (replanar.py). Only one process per method runs at a time.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
log() { echo "$(date '+%H:%M:%S') $*"; }
ALL=$(python -c "import json; print(' '.join(e['id'] for e in json.load(open('work/molecules.json'))))")

full() {  # full <method> [threads]
  local m=$1 t=${2:-1}
  log "$m: start"
  python run_method.py "$m" --threads "$t" >> "logs/$m.log" 2>&1
  python extend_scan.py "$m" --ids $ALL --threads "$t" >> "logs/ext_$m.log" 2>&1
  python replanar.py "$m" >> "logs/replanar_$m.log" 2>&1
  log "$m: done"
}

log "parameterizing force fields (AM1-BCC charges + OpenMM systems)"
python parameterize_ffs.py --workers 3 > logs/parameterize.log 2>&1

for m in parsley-1.3 sage-2.0 sage-2.2 sage-2.3 openff-3.0-rc1 gaff2 mmff94 gfn2-xtb; do full "$m" & done
full aimnet2 2
wait
python build_db.py
full ani-2x 2 &
full mace-off 3 &
wait
python build_db.py
full mace-off-medium 6
python build_db.py
log "all done"
