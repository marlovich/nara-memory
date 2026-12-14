#!/usr/bin/env bash
# Patrulha de um dia do mundo W1: sobe o mundo do dia, grava quadros-chave (memory_builder do v2) e roda a ronda.
# Uso: patrol_day.sh <dia> [semente_da_ronda]
set +u
source "${VLA_HOME:-$HOME/vla_rag}/env.sh"
_R="$(cd "$(dirname "$0")/.." && pwd)"; [ -f "$_R/install/setup.bash" ] && . "$_R/install/setup.bash"   # pacotes compilados com colcon na raiz do repositório
export VLA_ROBOT=nara DISPLAY=:9
D=$1; S=${2:-$1}; R="$(cd "$(dirname "$0")/.." && pwd)"; B="${NARA_DATA:-$R/data}"; OUT=$B/W1/day$D; mkdir -p $OUT $B/logs/patrol
pgrep -f "Xvfb :9" >/dev/null || (Xvfb :9 -screen 0 640x480x24 >/dev/null 2>&1 &)
ros2 launch vla_rag_nav sim.launch.py engine:=ogre profile:=${PATROL_PROFILE:-v2} world:=$R/config/worlds/W1/day$D.sdf maps:=$R/config/worlds/W1/maps > $B/logs/patrol/launch_d$D.log 2>&1 &
LP=$!; sleep 45
ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: -1.0, y: 0.0}, orientation: {w: 1.0}}, covariance: [0.05,0,0,0,0,0, 0,0.05,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.03]}}" > /dev/null
sleep 5
ros2 run vla_rag_nav memory_builder --ros-args -p use_sim_time:=true -p out:=$OUT > $B/logs/patrol/builder_d$D.log 2>&1 &
MB=$!; sleep 5
TOUR_TIMEOUT=120 ros2 run vla_rag_nav tour $S > $B/logs/patrol/tour_d$D.log 2>&1
sleep 3; kill -INT $MB; sleep 3
kill $LP; sleep 3; pkill -9 -f "envs/ros"; pkill -9 -f "gz sim"; true
echo "dia $D: $(python3 -c "import json;print(len(json.load(open('$OUT/frames.json'))))") quadros"
