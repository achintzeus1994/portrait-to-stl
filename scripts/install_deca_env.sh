#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="$root_dir/.mamba/envs/deca"
export MAMBA_ROOT_PREFIX="$root_dir/.mamba"

if ! command -v micromamba >/dev/null 2>&1; then
  echo "micromamba is required. Install it with: brew install micromamba" >&2
  exit 1
fi

if [[ ! -x "$env_dir/bin/python" ]]; then
  micromamba create -y -p "$env_dir" -c conda-forge python=3.10 pip
fi

"$env_dir/bin/pip" install --upgrade \
  torch torchvision \
  numpy==1.23.5 scipy==1.10.1 scikit-image==0.21.0 \
  opencv-python PyYAML yacs==0.1.8 kornia==0.6.12 \
  ninja fvcore face-alignment trimesh pillow matplotlib gdown

"$env_dir/bin/pip" install --no-build-isolation chumpy==0.70

if [[ ! -f "$root_dir/ml_backends/DECA/data/deca_model.tar" ]]; then
  "$env_dir/bin/gdown" "1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje" \
    -O "$root_dir/ml_backends/DECA/data/deca_model.tar"
fi

cat <<MSG

DECA Python environment is installed at:
  $env_dir

Still required:
  ml_backends/DECA/data/generic_model.pkl

That file comes from FLAME after license acceptance:
  https://flame.is.tue.mpg.de/

Start the app with:
  DECA_PYTHON="$env_dir/bin/python" npm run dev
MSG
