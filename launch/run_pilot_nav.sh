#!/usr/bin/env bash
# Ensaios de navegação do piloto: mundo do dia 3, perfil real da cadeira, metas decididas por decide_w1.py.
# Retomável: run_goals_w1.py pula (id, condição) já gravados. Roda em blocos de condições para caber no tempo da sessão.
# Uso: run_pilot_nav.sh <decide.json> <resultados.jsonl> [condições, ex. OR,C1]
set +u
source "${VLA_HOME:-$HOME/vla_rag}/env.sh"
_R="$(cd "$(dirname "$0")/.." && pwd)"; [ -f "$_R/install/setup.bash" ] && . "$_R/install/setup.bash"   # pacotes compilados com colcon na raiz do repositório
export VLA_ROBOT=nara DISPLAY=:9
R="$(cd "$(dirname "$0")/.." && pwd)"; B="${NARA_DATA:-$R/data}"; mkdir -p $B/logs/nav
pgrep -f "Xvfb :9" >/dev/null || (Xvfb :9 -screen 0 640x480x24 >/dev/null 2>&1 &)
ros2 launch vla_rag_nav sim.launch.py engine:=ogre profile:=${PROFILE:-real_re} camera:=${CAMERA:-true} world:=$R/config/worlds/W1/day3.sdf maps:=$R/config/worlds/W1/maps > $B/logs/nav/launch.log 2>&1 &
LP=$!; sleep 50
python3 $R/src/experiments/pilot/run_goals_w1.py $R/config/worlds/W1 "$1" "$2" "$3" 2>&1 | tee -a $B/logs/nav/runner.log
kill $LP; sleep 3; pkill -9 -f "envs/ros"; pkill -9 -f "gz sim"; true
