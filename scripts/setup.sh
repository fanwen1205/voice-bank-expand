#!/usr/bin/env bash
# Bash on Linux. Use PYTHON or TORCH_INDEX_URL to choose a suitable interpreter / PyTorch channel.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
mode=${1:-dedup}
case "$mode" in dedup|all) ;; *) echo 'usage: bash scripts/setup.sh dedup|all' >&2; exit 2;; esac
command -v ffmpeg >/dev/null || { echo 'Install FFmpeg on PATH first.' >&2; exit 1; }
python=${PYTHON:-python3}
"$python" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10-3.12"'
make_env() {
  local dir=$1 file=$2
  if [[ ! -x "$dir/bin/python" ]]; then
    if command -v uv >/dev/null; then
      uv venv --python "$python" "$dir"
    else
      "$python" -m venv "$dir"
    fi
  fi
  local py="$dir/bin/python"
  local install=("$py" -m pip install)
  if command -v uv >/dev/null; then
    install=(uv pip install --python "$py")
  fi
  if [[ "$file" == requirements/dedup.txt ]]; then
    if command -v uv >/dev/null; then
      "${install[@]}" -r "$file" --torch-backend "${TORCH_BACKEND:-cpu}"
      return
    fi
    "${install[@]}" 'torch==2.6.0' 'torchaudio==2.6.0' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
  fi
  "${install[@]}" -r "$file"
}
make_env .venv-dedup requirements/dedup.txt
if [[ ! -e configs/local.yaml ]]; then cp configs/local.example.yaml configs/local.yaml; fi
if [[ "$mode" == all ]]; then
  for pair in .venv:basic .venv_yamnet:yamnet .venv_asr:asr .venv_speaker:speaker .venv_pyannote:pyannote .venv_ja:japanese-rate .venv_omni:omni .venv_dnsmos_gpu:dnsmos-gpu; do
    make_env "pipeline/${pair%:*}" "pipeline/requirements/${pair#*:}.txt"
  done
fi
echo 'Next: .venv-dedup/bin/python run.py models download'
