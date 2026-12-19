#!/usr/bin/env bash
# Clone the authors' code for the external baselines (lsp/ext/) at pinned commits.
#
# Neither repository has a LICENSE file, so the code is never copied into this repository:
# it is cloned into third_party_ext/ (gitignored) and imported from there by lsp/ext/*.py.
# Optional patches in scripts/patches/<name>.patch are applied after checkout (none needed now).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party_ext"
mkdir -p "$DEST"

fetch() {  # fetch <name> <url> <commit>
    local name="$1" url="$2" commit="$3" dir="$DEST/$1"
    if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ]; then
        echo "$name: already at $commit"
    else
        rm -rf "$dir"
        git clone -q "$url" "$dir"
        git -C "$dir" checkout -q "$commit"
        echo "$name: checked out $commit"
    fi
    local patch="$ROOT/scripts/patches/$name.patch"
    if [ -f "$patch" ]; then
        if git -C "$dir" apply --check "$patch" 2>/dev/null; then
            git -C "$dir" apply "$patch"
            echo "$name: applied $(basename "$patch")"
        fi
    fi
}

# IDP-DSN (SIGIR'26): https://github.com/codewhisperer-rs/IDP-DSN, main at b9c004e
fetch idp_dsn https://github.com/codewhisperer-rs/IDP-DSN b9c004efda2295a9c005a2fc733e06b80b75717f
# PolarDSN (CIKM'24): https://github.com/kmj0792/PolarDSN, main at 2507ce8; code in PolarDSN/
fetch polardsn https://github.com/kmj0792/PolarDSN 2507ce892950b292869dbc545b9a5e731a3021a1
