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

# repo-local git identity (fresh runtimes have none, blocking commits)
git -C "$DEST" config user.name  "${GIT_USER_NAME:-colab-bot}"  || true
git -C "$DEST" config user.email "${GIT_USER_EMAIL:-colab-bot@users.noreply.github.com}" || true
python -m pip install --quiet -e "$DEST[dev]"
cd "$DEST"
python -m pytest -q
