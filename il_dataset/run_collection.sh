#!/usr/bin/env bash
source /opt/ros/jazzy/setup.bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
WORLD=${WORLD:-warehouse}
if [ "$WORLD" = warehouse ]; then
  OUT=${OUT:-$HERE/data/episodes}
  FINAL=${FINAL:-$HERE/data/dataset_v1.npz}
else
  OUT=${OUT:-$HERE/data/maps/$WORLD/episodes}
  FINAL=${FINAL:-$HERE/data/maps/$WORLD/dataset.npz}
fi
LOGS=${LOGS:-$HERE/logs}
SPAWN=(0.0 0.0 0.0)
[ -f "$HERE/worlds/$WORLD.spawn" ] && read -r -a SPAWN < "$HERE/worlds/$WORLD.spawn"
RENDER=${RENDER:-xvfb}
TARGET_SAMPLES=${TARGET_SAMPLES:-50000}
MAX_MINUTES=${MAX_MINUTES:-0}
MAX_RESTARTS=${MAX_RESTARTS:-20}
IMAGES=${IMAGES:-0}
EXTRA=${EXTRA:-}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
export TURTLEBOT4_MODEL=standard
if [ -f "$HERE/worlds/$WORLD.yaml" ]; then
  MAP=${MAP:-$HERE/worlds/$WORLD.yaml}
else
  MAP=${MAP:-$(ros2 pkg prefix turtlebot4_navigation)/share/turtlebot4_navigation/maps/$WORLD.yaml}
fi
[ -f "$MAP" ] || { echo "map not found: $MAP"; ls "$(dirname "$MAP")"; exit 1; }
if [ "$RENDER" = "xvfb" ]; then
  command -v xvfb-run >/dev/null || { echo "xvfb-run missing: rebuild the image with the Dockerfile block 7b"; exit 1; }
  export LIBGL_ALWAYS_SOFTWARE=1
elif [ "$RENDER" = "host" ]; then
  [ -n "${DISPLAY:-}" ] || { echo "RENDER=host needs DISPLAY (pass --env DISPLAY and mount /tmp/.X11-unix)"; exit 1; }
fi
mkdir -p "$OUT" "$LOGS"

STOP=0
SIM_PID=""
COL_PID=""
trap 'STOP=1; [ -n "$COL_PID" ] && kill -TERM "$COL_PID" 2>/dev/null' TERM INT

start_sim() {
  local wrap=""
  [ "$RENDER" = "xvfb" ] && wrap="xvfb-run -a -s '-screen 0 1280x720x24'"
  eval "setsid $wrap ros2 launch '$HERE/sim_headless.launch.py' world:='$WORLD' map:='$MAP' render:='$RENDER' \
    x:='${SPAWN[0]}' y:='${SPAWN[1]}' yaw:='${SPAWN[2]}' \
    > '$LOGS/sim_$(date +%s).log' 2>&1 &"
  SIM_PID=$!
}

stop_sim() {
  [ -n "$SIM_PID" ] && kill -INT -- "-$SIM_PID" 2>/dev/null
  sleep 5
  [ -n "$SIM_PID" ] && kill -KILL -- "-$SIM_PID" 2>/dev/null
  pkill -KILL -f "gz sim" 2>/dev/null
  wait 2>/dev/null
  SIM_PID=""
  clean_shm
}

clean_shm() {
  rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null
}

clean_shm

START=$(date +%s)
restarts=0
fast_fail=0
code=0
while [ "$STOP" = 0 ]; do
  args=(--out-dir "$OUT" --target-samples "$TARGET_SAMPLES"
        --init-x "${SPAWN[0]}" --init-y "${SPAWN[1]}" --init-yaw "${SPAWN[2]}")
  if [ "$MAX_MINUTES" -gt 0 ]; then
    left=$(( MAX_MINUTES * 60 - ($(date +%s) - START) ))
    [ "$left" -le 0 ] && break
    args+=(--max-seconds "$left")
  fi
  [ "$IMAGES" = 1 ] && args+=(--images)
  run_start=$(date +%s)
  start_sim
  python3 "$HERE/collect_dataset.py" "${args[@]}" $EXTRA >> "$LOGS/collector.log" 2>&1 &
  COL_PID=$!
  simdead=0
  while kill -0 "$COL_PID" 2>/dev/null; do
    if ! kill -0 "$SIM_PID" 2>/dev/null; then
      simdead=1
      kill -TERM "$COL_PID" 2>/dev/null
      break
    fi
    sleep 2
  done
  wait "$COL_PID"
  code=$?
  COL_PID=""
  stop_sim
  if [ "$simdead" = 1 ]; then
    code=3
    echo "$(date) simulation died; see $LOGS/sim_*.log" | tee -a "$LOGS/collector.log"
    if [ $(( $(date +%s) - run_start )) -lt 150 ]; then
      fast_fail=$((fast_fail + 1))
    else
      fast_fail=0
    fi
    if [ "$fast_fail" -ge 3 ]; then
      echo "simulation crashes at startup 3 times in a row, giving up" | tee -a "$LOGS/collector.log"
      code=1
      break
    fi
  fi
  [ "$code" -ne 3 ] && break
  restarts=$((restarts + 1))
  echo "$(date) restart $restarts" | tee -a "$LOGS/collector.log"
  [ "$restarts" -gt "$MAX_RESTARTS" ] && break
done

shopt -s nullglob
files=("$OUT"/ep_*.npz)
if [ "${#files[@]}" -gt 0 ]; then
  python3 "$HERE/merge_datasets.py" "${files[@]}" --output "$FINAL" | tee -a "$LOGS/merge.log"
fi
exit "$code"
