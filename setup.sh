#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

python scripts/download_models.py

echo ""
echo "Ready. Examples:"
echo "  python main.py your_video.mp4 reference_face.jpg -o output/replaced.mp4 -m balanced"
echo "  python app.py"
