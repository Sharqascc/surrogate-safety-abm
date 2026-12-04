#!/usr/bin/env bash
set -euo pipefail
REPO="https://github.com/Sharqascc/surrogate-safety-abm.git"
DEST="${DEST:-/content/surrogate-safety-abm}"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" fetch --quiet origin
  git -C "$DEST" reset --hard --quiet origin/main
else
  git clone --quiet "$REPO" "$DEST"
fi
python -m pip install --quiet -e "$DEST[dev]"
cd "$DEST"
python -m pytest -q
