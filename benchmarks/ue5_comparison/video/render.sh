#!/usr/bin/env bash
# Portable 1920x1080 60fps side-by-side comparison video renderer (ooo-engine vs Unreal Engine 5).
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p out build
if [[ -x ".venv/Scripts/python.exe" ]]; then PY=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then PY="python3"
else PY="python"; fi
FF="$(command -v ffmpeg || true)"
if [[ -z "$FF" ]]; then
  for p in "$HOME"/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin/ffmpeg.exe /opt/homebrew/bin/ffmpeg /usr/local/bin/ffmpeg; do
    [[ -f "$p" ]] && FF="$p" && break
  done
fi
"$PY" render.py --audio-only
"$PY" render.py | "$FF" -y -loglevel warning -nostats -f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 60 -i - \
  -i build/audio.wav -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k out/ooo_vs_ue5_bistro.mp4
rm -rf build
