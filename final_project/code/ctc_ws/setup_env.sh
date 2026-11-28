#!/usr/bin/env bash
# Clone the official NeMo repo (CTC-WS lives there) at a fixed tag and build a Python 3.11 venv.
# Usage: bash setup_env.sh [WORKDIR]   (default: ./work)   CUDA_INDEX=cu128 by default (T4/Blackwell ok); CUDA_INDEX=cpu-default installs the PyPI build (macOS / CPU only)
set -euo pipefail
WORK="${1:-work}"; NEMO_TAG="${NEMO_TAG:-v3.0.0}"; CUDA_INDEX="${CUDA_INDEX:-cu128}"
mkdir -p "$WORK"; cd "$WORK"
command -v uv >/dev/null || pip install -q uv
[ -d NeMo ] || git clone --depth 1 --branch "$NEMO_TAG" https://github.com/NVIDIA/NeMo.git NeMo
[ -d venv ] || uv venv --python 3.11 venv
PY=$PWD/venv/bin/python
if [ "$CUDA_INDEX" = "cpu-default" ]; then uv pip install --python "$PY" torch torchaudio; else uv pip install --python "$PY" torch torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"; fi
uv pip install --python "$PY" "nemo_toolkit[asr]==${NEMO_TAG#v}" kaldialign scikit-learn librosa
"$PY" -c "import nemo, torch; print('nemo', nemo.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
git -C NeMo rev-parse HEAD > NeMo.commit
echo "OK: NeMo $NEMO_TAG at $(cat NeMo.commit)"
