#!/usr/bin/env bash
# The training code finds the teacher folders under their code identifiers (README, "Code identifiers"):
# the mn10 teacher reads the other teachers' validation clips, and KAMPA's model/import_teachers.py reads the
# trained teachers from such folders. This script creates one link per teacher, by default next to B_T_1 ... B_T_8.
#   bash scripts/link_code_names.sh             # links in this repository
#   bash scripts/link_code_names.sh <folder>    # links in another folder, e.g. next to a KAMPA checkout
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
dest="${1:-$repo}"
mkdir -p "$dest"
for i in 1 2 3 4 5 6 7 8; do
  link="$dest/Mark4.$i"
  if [ -e "$link" ] && [ ! -L "$link" ]; then
    echo "[STOP] $link exists and is not a link" >&2
    exit 1
  fi
  ln -sfn "$repo/B_T_$i" "$link"
done
echo "[OK] 8 links in $dest"
