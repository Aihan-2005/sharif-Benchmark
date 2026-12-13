#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/SIGNET"
COMMIT="80077da4e148980fb2b389a8b4ced86b8669fe75"

if [ -d "$DEST/.git" ]; then
  if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
    echo "ERROR: $DEST has local modifications. Nothing was changed."
    exit 2
  fi
  git -C "$DEST" fetch origin
else
  mkdir -p "$(dirname "$DEST")"
  git clone https://github.com/elsobhano/SIGNET.git "$DEST"
fi
git -C "$DEST" checkout --detach "$COMMIT"
echo "Official SIGNET commit: $(git -C "$DEST" rev-parse HEAD)"
echo "No upstream architecture files were patched."
