#!/usr/bin/env bash
# Sobe a simulação com um perfil do Nav2 (v2 ou real) e executa metas com o run_goals.py do v2. Retomável.
# Uso: run_profile.sh <perfil> <metas.json> <saida.jsonl>
set +u
source "${VLA_HOME:-$HOME/vla_rag}/env.sh"
_R="$(cd "$(dirname "$0")/.." && pwd)"; [ -f "$_R/install/setup.bash" ] && . "$_R/install/setup.bash"   # pacotes compilados com colcon na raiz do repositório
export VLA_ROBOT=nara DISPLAY=:9
PROF=$1; METAS=$2; OUT=$3; LOG=$(dirname "$OUT")/launch_$PROF.log; mkdir -p "$(dirname "$OUT")"
pgrep -f "Xvfb :9" >/dev/null || (Xvfb :9 -screen 0 640x480x24 >/dev/null 2>&1 &)
ros2 launch vla_rag_nav sim.launch.py engine:=ogre profile:=$PROF > "$LOG" 2>&1 &
LP=$!; sleep 45
python3 "${VLA_RAG_NAV:-$(dirname "$0")/../src/vla_rag_nav}/v2/run_goals.py" "$METAS" "$OUT"
kill $LP; sleep 3; pkill -f "gz sim"; pkill -9 -f "envs/ros"; true
