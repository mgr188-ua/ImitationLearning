#!/usr/bin/env bash
HERE=$(cd "$(dirname "$0")" && pwd)
MAPS=${MAPS:-"sala_vacia puerta estrecho slalom obstaculos trampa_u pasillo_l pasillo_s oficina"}
mkdir -p "$HERE/logs"
[ "$MAPS" = gen ] && MAPS=$(ls "$HERE"/worlds/rand_*.sdf | xargs -n1 basename | sed 's/\.sdf$//' | tr '\n' ' ')
set -- $MAPS
if [ -n "${TOTAL_MINUTES:-}" ]; then
  export MAX_MINUTES=$(( TOTAL_MINUTES / $# ))
  [ "$MAX_MINUTES" -lt 1 ] && export MAX_MINUTES=1
fi
trap 'exit 130' TERM INT
for m in $MAPS; do
  echo "$(date) start $m" | tee -a "$HERE/logs/maps.log"
  WORLD=$m bash "$HERE/run_collection.sh"
  code=$?
  echo "$(date) end $m code=$code" | tee -a "$HERE/logs/maps.log"
done
shopt -s nullglob
files=("$HERE"/data/maps/*/episodes/ep_*.npz)
[ "${#files[@]}" -gt 0 ] && python3 "$HERE/merge_datasets.py" "${files[@]}" \
  --output "${ALL:-$HERE/data/dataset_mapas.npz}" | tee -a "$HERE/logs/merge.log"
