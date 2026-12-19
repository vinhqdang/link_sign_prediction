#!/usr/bin/env bash
# Clone SEMBA (claws-lab/semba) at the pinned commit into third_party_ext/semba.
#
#   bash scripts/fetch_ext_semba.sh            # clone into <repo>/third_party_ext/semba
#   SEMBA_DEST=/some/dir bash scripts/fetch_ext_semba.sh
#
# The checkout is gitignored and is not vendored: the repository has no SEMBA source
# (the upstream has no license file). lsp/ext/semba.py imports it from there.
# If scripts/patches/semba.patch exists it is applied to the checkout (idempotent).
set -euo pipefail

REPO_URL="https://github.com/claws-lab/semba.git"
PIN="ae75932dd93e7f7bde3f88b038a2ffc9f874d56a"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${SEMBA_DEST:-$ROOT/third_party_ext/semba}"
PATCH="$ROOT/scripts/patches/semba.patch"

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD)" = "$PIN" ]; then
    echo "SEMBA already at $PIN: $DEST"
else
    rm -rf "$DEST"
    mkdir -p "$(dirname "$DEST")"
    git clone --quiet "$REPO_URL" "$DEST"
    git -C "$DEST" checkout --quiet "$PIN"
    echo "cloned SEMBA at $PIN into $DEST"
fi

if [ -f "$PATCH" ]; then
    if git -C "$DEST" apply --check "$PATCH" 2>/dev/null; then
        git -C "$DEST" apply "$PATCH"
        echo "applied $PATCH"
    elif git -C "$DEST" apply --reverse --check "$PATCH" 2>/dev/null; then
        echo "patch $PATCH already applied"
    else
        echo "patch $PATCH does not apply to $DEST" >&2
        exit 1
    fi
fi
