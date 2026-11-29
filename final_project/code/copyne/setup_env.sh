#!/usr/bin/env bash
# Clone CopyNE at a fixed commit, build a Python 3.10 venv with pinned requirements,
# and optionally fetch the released CopyNE-Conformer checkpoint (avg.model).
# Usage:
#   WORK=/home/tqhung/copyne_work bash setup_env.sh
#   WORK=/home/tqhung/copyne_work DOWNLOAD_CKPT=1 bash setup_env.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
REPO="${REPO:-$WORK/CopyNE}"
VENV="${VENV:-$WORK/venv310}"
CKPT_DIR="${CKPT_DIR:-$WORK/ckpt}"
DOWNLOAD_CKPT="${DOWNLOAD_CKPT:-0}"
COMMIT=e6c0c574421f4b251e7693d9fc3bf4749e29aeeb   # upstream HEAD on 2024-06-03
CKPT_FILE_ID="1lXElJhlHkhMv9c_teUy9w2u-y_pnIF25"
CKPT_SIZE=236477669

mkdir -p "$WORK"
[ -d "$REPO/.git" ] || git clone https://github.com/zsLin177/CopyNE.git "$REPO"
git -C "$REPO" checkout -q "$COMMIT"

command -v uv >/dev/null 2>&1 || pip install -q uv
# Python 3.10 on purpose: the code needs torch 2.0.1 (no wheels for Python >= 3.12) and imports `imp`.
[ -x "$VENV/bin/python" ] || uv venv --python 3.10 "$VENV"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-eval.txt"

"$VENV/bin/python" - <<'PY'
import torch, torchaudio
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

if [ "$DOWNLOAD_CKPT" = "1" ]; then
    mkdir -p "$CKPT_DIR"
    CKPT_PATH="$CKPT_DIR/avg.model"
    URL="https://drive.usercontent.google.com/download?id=${CKPT_FILE_ID}&export=download&confirm=t"
    if [ ! -f "$CKPT_PATH" ] || [ "$(stat -c%s "$CKPT_PATH")" -ne "$CKPT_SIZE" ]; then
        rm -f "$CKPT_PATH"
        curl -fSL -C - "$URL" -o "$CKPT_PATH" || true
    fi
    ACTUAL_SIZE=$([ -f "$CKPT_PATH" ] && stat -c%s "$CKPT_PATH" || echo 0)
    if [ "$ACTUAL_SIZE" -ne "$CKPT_SIZE" ]; then
        echo "Direct curl size mismatch ($ACTUAL_SIZE != $CKPT_SIZE), trying gdown fallback..."
        rm -f "$CKPT_PATH"
        uv pip install --python "$VENV/bin/python" gdown
        "$VENV/bin/gdown" --id "$CKPT_FILE_ID" -O "$CKPT_PATH"
        ACTUAL_SIZE=$(stat -c%s "$CKPT_PATH")
        [ "$ACTUAL_SIZE" -eq "$CKPT_SIZE" ] || { echo "ERROR: checkpoint size $ACTUAL_SIZE != expected $CKPT_SIZE" >&2; exit 1; }
    fi
    echo "CKPT=$CKPT_PATH ($ACTUAL_SIZE bytes)"
fi

echo "REPO=$REPO"
echo "VENV=$VENV"
