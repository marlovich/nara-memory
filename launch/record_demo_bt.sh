#!/usr/bin/env bash
# Vídeo no perfil real com a árvore de recuperação: sobe Gazebo + Nav2 (perfil real, mundo W1 do dia 3) e executa as metas C6 do piloto.
# Uso: launch/record_demo.sh [saida.mp4] [ids...]   (padrão: media/demo_real_bt.mp4 com d3_009 d3_028 d3_007)
set +u
source "${VLA_HOME:-$HOME/vla_rag}/env.sh"
_R="$(cd "$(dirname "$0")/.." && pwd)"; [ -f "$_R/install/setup.bash" ] && . "$_R/install/setup.bash"   # pacotes compilados com colcon na raiz do repositório
export VLA_ROBOT=nara DISPLAY=:9
R="$(cd "$(dirname "$0")/.." && pwd)"; B="${NARA_DATA:-$R/data}"; mkdir -p $B/logs/demo
OUT="${1:-$R/media/demo_real_bt.mp4}"; shift || true; IDS="${@:-d3_009:C6 d3_028:C6 d3_033:OR}"
pgrep -f "Xvfb :9" >/dev/null || (Xvfb :9 -screen 0 640x480x24 >/dev/null 2>&1 &)
ros2 launch vla_rag_nav sim.launch.py engine:=ogre profile:=real world:=$R/config/worlds/W1/day3.sdf maps:=$R/config/worlds/W1/maps > $B/logs/demo/launch.log 2>&1 &
LP=$!; sleep 50
python3 $R/src/simulation/tools/record_demo_bt.py $R/config/worlds/W1 $R/results/realprofile/goals_cands.json \
        $R/config/worlds/W1/instructions_day3.jsonl "$OUT" $IDS 2>&1 | tee $B/logs/demo/record.log
kill $LP; sleep 3; pkill -9 -f "envs/ros"; pkill -9 -f "gz sim"; true
