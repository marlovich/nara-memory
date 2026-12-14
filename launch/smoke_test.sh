#!/usr/bin/env bash
# Teste de fumaça: Gazebo sem interface + NARA + Nav2; envia uma meta e registra o resultado.
set +u
source "${VLA_HOME:-$HOME/vla_rag}/env.sh"
_R="$(cd "$(dirname "$0")/.." && pwd)"; [ -f "$_R/install/setup.bash" ] && . "$_R/install/setup.bash"   # pacotes compilados com colcon na raiz do repositório
export VLA_ROBOT=nara
OUT=${1:-${NARA_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}/logs/smoke}; mkdir -p "$OUT"
pgrep -f "Xvfb :9" >/dev/null || (Xvfb :9 -screen 0 640x480x24 >/dev/null 2>&1 &)
export DISPLAY=:9
ros2 launch vla_rag_nav sim.launch.py engine:=ogre profile:=${PROF:-v2} ${WORLD:+world:=$WORLD} ${MAPS:+maps:=$MAPS} > "$OUT/launch.log" 2>&1 &
LP=$!
sleep 45
ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: -1.0, y: 0.0}, orientation: {w: 1.0}}, covariance: [0.05,0,0,0,0,0, 0,0.05,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.03]}}" > /dev/null
sleep 8
timeout 150 ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: ${GX:-1.5}, y: ${GY:-0.0}}, orientation: {w: 1.0}}}}" > "$OUT/goal.log" 2>&1
echo "send_goal exit $?" >> "$OUT/goal.log"
kill $LP; sleep 3; pkill -f "gz sim"; pkill -9 -f "envs/ros"; pkill -9 -f "gz sim"; true
tail -5 "$OUT/goal.log"
