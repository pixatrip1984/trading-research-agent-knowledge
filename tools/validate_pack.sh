#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Repository: $ROOT"
echo

echo "File count:"
find "$ROOT" -path "$ROOT/.git" -prune -o -type f -print | wc -l
echo

echo "Size:"
du -sh "$ROOT" --exclude=.git
echo

echo "Forbidden heavy artifacts:"
matches="$(
  find "$ROOT" -path "$ROOT/.git" -prune -o -type f \( \
    -name '*.pt' -o -name '*.pth' -o -name '*.pkl' -o -name '*.pickle' -o \
    -name '*.npy' -o -name '*.npz' -o -name '*.csv' -o -name '*.parquet' -o \
    -name '*.zip' -o -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o \
    -name '*.pyc' \
  \) -print
)"

if [[ -n "$matches" ]]; then
  echo "$matches"
  exit 1
fi

echo "OK: no forbidden heavy artifacts found."
