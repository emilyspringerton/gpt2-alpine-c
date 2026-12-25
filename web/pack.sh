#!/usr/bin/env bash
# Assembles the whole chat site in web/dist: page, engine and exported weights.
#   web/pack.sh [checkpoint folder]    then: python3 -m http.server -d web/dist
set -euo pipefail
cd "$(dirname "$0")"
CK="$(realpath "../${1:-checkpoint-emily-chat}")"      # a folder in the repo root
rm -rf dist && mkdir -p dist/fonts
bash build.sh dist/emily.wasm
cp index.html worker.js emily.js notes.js dist/ && cp fonts/* dist/fonts/
python3 ../scripts/export_web.py --checkpoint "$CK" --out dist/model
du -sh dist
