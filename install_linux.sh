#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v apt-get >/dev/null 2>&1; then
  echo "錯誤：此腳本僅支援 Debian／Ubuntu（找不到 apt-get）。" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "錯誤：找不到 python3，請先安裝 Python 3.10 或以上。" >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "錯誤：需要 Python 3.10 或以上（目前 $(python3 -V 2>&1)）。" >&2
  exit 1
fi

echo "===== Breeze ASR 25 — Linux 環境安裝 ====="

# 1. 系統依賴
echo "[1/3] 安裝系統依賴..."
sudo apt-get update
sudo apt-get install -y portaudio19-dev libsndfile1 ffmpeg python3-venv python3-pip

# 2. Python 虛擬環境
echo "[2/3] 建立／更新虛擬環境..."
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

# 3. Python 依賴
echo "[3/3] 安裝 Python 套件..."
python -m pip install --upgrade -r requirements-linux.txt

echo ""
echo "驗證套件..."
python -c "import breeze_stt, faster_whisper, sherpa_onnx, sounddevice, soundfile, numpy; print('套件匯入 OK')"

if [ "$(uname -m)" = "aarch64" ]; then
  echo "提示：Jetson／aarch64 需確認 CTranslate2 具備 CUDA 支援，否則會自動退回 CPU（速度很慢）。"
fi

echo ""
echo "===== 安裝完成 ====="
echo "執行: source .venv/bin/activate && breeze-stt mic"
