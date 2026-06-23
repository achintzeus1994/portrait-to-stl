#!/usr/bin/env bash
set -euo pipefail

target="${1:-all}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
backend_dir="$root_dir/ml_backends"

mkdir -p "$backend_dir"

clone_if_missing() {
  local name="$1"
  local repo="$2"
  local destination="$backend_dir/$name"

  if [[ -d "$destination/.git" ]]; then
    echo "$name already exists at $destination"
    return
  fi

  git clone "$repo" "$destination"
}

case "$target" in
  all)
    clone_if_missing "DECA" "https://github.com/yfeng95/DECA"
    clone_if_missing "ECON" "https://github.com/yuliangxiu/ECON"
    ;;
  face|deca)
    clone_if_missing "DECA" "https://github.com/yfeng95/DECA"
    ;;
  body|econ)
    clone_if_missing "ECON" "https://github.com/yuliangxiu/ECON"
    ;;
  *)
    echo "Usage: scripts/setup_ai_backends.sh [all|face|body]" >&2
    exit 2
    ;;
esac

cat <<'MSG'

Repositories cloned.

Next:
1. Follow each backend's own Python/model setup instructions.
2. Start this app with DECA_PYTHON or ECON_PYTHON pointing at that environment.
3. See docs/AI_RECONSTRUCTION.md for the exact environment variables.
MSG
