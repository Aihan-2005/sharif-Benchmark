#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT="aee7f8b6ea8201b710690adcce6f46260dd11bba"
REPO="https://github.com/eddie-euijun-hwang/SpaMo.git"
PROJECT_DIR="${1:-"$(dirname "$SCRIPT_DIR")/SpaMo-Persian"}"

if [ -e "$PROJECT_DIR" ] && [ ! -d "$PROJECT_DIR/.git" ]; then
  echo "ERROR: $PROJECT_DIR exists but is not a git repository." >&2
  exit 1
fi
if [ ! -d "$PROJECT_DIR/.git" ]; then
  git clone "$REPO" "$PROJECT_DIR"
  git -C "$PROJECT_DIR" checkout --detach "$COMMIT"
else
  CURRENT="$(git -C "$PROJECT_DIR" rev-parse HEAD)"
  if [ "$CURRENT" != "$COMMIT" ]; then
    echo "ERROR: existing repository is at $CURRENT, expected $COMMIT."
    echo "Use a fresh destination or manually inspect your local changes."
    exit 1
  fi
fi

cp -a "$SCRIPT_DIR/overlay/." "$PROJECT_DIR/"
cp "$SCRIPT_DIR/README_FA.md" "$PROJECT_DIR/README_FA.md"
python "$PROJECT_DIR/scripts/apply_persian_patches.py" --root "$PROJECT_DIR"

echo
echo "SpaMo Persian project installed at: $PROJECT_DIR"
echo "Next: cd \"$PROJECT_DIR\" and follow README_FA.md"
