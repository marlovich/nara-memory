#!/usr/bin/env bash
# Instala o ambiente testado (RoboStack, ROS 2 Jazzy) em ~/vla_rag, sem mexer no ROS do sistema.
set -euo pipefail
PKG="$(cd "$(dirname "$0")/.." && pwd)"; B="${VLA_HOME:-$HOME/vla_rag}"; mkdir -p "$B"/{weights,data}; cd "$B"
export MAMBA_ROOT_PREFIX="$B/mamba"
[ -x micromamba ] || { curl -L -o micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64; chmod +x micromamba; }
[ -d "$MAMBA_ROOT_PREFIX/envs/ros" ] || ./micromamba create -y -n ros -c robostack-jazzy -c conda-forge python=3.12 \
  ros-jazzy-ros-base ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-simple-commander ros-jazzy-ros-gz ros-jazzy-rviz2 \
  colcon-common-extensions gz-rendering8-ogre 'libabseil=202605*' pytorch-cpu torchvision opencv scipy matplotlib pandas faiss-cpu \
  trimesh pycollada regex tqdm psutil py-cpuinfo requests polars pillow pytest imageio imageio-ffmpeg ffmpeg
run() { ./micromamba run -n ros "$@"; }
run pip install --no-deps ultralytics==8.4.230 open_clip_torch==4.2.2 ftfy wcwidth timm safetensors git+https://github.com/ultralytics/CLIP.git
run pip install "huggingface_hub<1" "transformers==4.57.6" gguf accelerate
run pip install --no-deps py_trees==2.3.0 && run pip install pydot   # árvore de recuperação (nara_memory.bt_executor)
# mundo da casa (AWS, licenca MIT-0)
if [ ! -d house_models ]; then
  git clone --depth 1 -b ros2 https://github.com/aws-robotics/aws-robomaker-small-house-world house_src
  mkdir -p assets; cp -r house_src/models assets/house_models; cp -r house_src/photos photos; ln -s assets/house_models house_models
  python3 "$PKG/scripts/prepare_models.py" "$B/assets/house_models"
fi
# pesos
cd weights; U=https://github.com/ultralytics/assets/releases/download/v8.3.0
for f in yoloe-11s-seg.pt mobileclip_blt.ts; do [ -f $f ] || curl -L -O $U/$f; done
C=vit_b_32-quickgelu-laion400m_e32-46683a32.pt
[ -f $C ] || curl -L -O https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/$C
if ! ls *.gguf >/dev/null 2>&1; then (cd .. && run pip download --no-deps llm-smollm2==0.1.2 -d weights/whl); python3 - <<'P'
import glob, zipfile, shutil
z = zipfile.ZipFile(glob.glob('whl/*.whl')[0]); n = [x for x in z.namelist() if x.endswith('.gguf') and 'Q4_1' in x][0]
shutil.copyfileobj(z.open(n), open('SmolLM2-135M-Instruct.Q4_1.gguf', 'wb'))
P
fi
cd "$B"; mkdir -p ws/src; [ -e ws/src/vla_rag_nav ] || cp -r "$PKG" ws/src/vla_rag_nav
(cd ws && "$B/micromamba" run -n ros colcon build)
cat > env.sh <<X
export VLA_HOME="$B" MAMBA_ROOT_PREFIX="$B/mamba" VLA_WEIGHTS="$B/weights"
eval "\$("$B/micromamba" shell hook -s bash)"; micromamba activate ros
export GZ_SIM_RESOURCE_PATH="$B/assets/house_models" ROS_DOMAIN_ID=7 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_IP=127.0.0.1
. "$B/ws/install/setup.bash"
X
echo "Pronto. Em cada terminal: source $B/env.sh"
