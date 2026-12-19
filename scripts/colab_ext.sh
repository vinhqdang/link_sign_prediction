#!/usr/bin/env bash
# External baselines (lsp/ext: IDP-DSN, PolarDSN) on a fresh Google Colab VM (GPU runtime).
#
# Expected layout, from an uploaded tarball:
#   <repo>/           the repository (lsp/, tests/, scripts/, ...), located from this script
#   <repo>/data/raw/  the load_dataset cache (bitcoin-alpha, bitcoin-otc, wiki-rfa, reddit-body)
#
# Usage: bash scripts/colab_ext.sh [MODELS] [DATASETS] [SEEDS]
#   MODELS    comma-separated: idp_dsn, polardsn           (default: idp_dsn,polardsn)
#   DATASETS  comma-separated: bitcoin-alpha, bitcoin-otc, wiki-rfa, reddit-body
#   SEEDS     space-separated integers                      (default: 0)
# Example: bash scripts/colab_ext.sh idp_dsn bitcoin-alpha 0
#
# Outputs: results/stream_ext/ (results.csv, summary.md, preds/) and /content/ext_out.tgz.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=results/stream_ext
ARCHIVE=/content/ext_out.tgz
MODELS=${1:-idp_dsn,polardsn}
DATASETS=${2:-bitcoin-alpha,bitcoin-otc,wiki-rfa,reddit-body}
SEEDS=${3:-0}

cd "$REPO" || { echo "missing $REPO"; exit 1; }

# 1. authors' code at pinned commits (third_party_ext/ is gitignored)
bash scripts/fetch_ext.sh

# 2. Python packages. Colab ships torch (CUDA), numpy, pandas, scipy, scikit-learn.
need=()
for pair in numpy:numpy pandas:pandas torch:torch scipy:scipy sklearn:scikit-learn numba:numba matplotlib:matplotlib tqdm:tqdm; do
    mod=${pair%%:*}
    pkg=${pair##*:}
    python -c "import $mod" >/dev/null 2>&1 || need+=("$pkg")
done
if [ "${#need[@]}" -gt 0 ]; then
    echo "installing missing packages: ${need[*]}"
    python -m pip install -q "${need[@]}" || { echo "pip install failed"; exit 1; }
fi

if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "no CUDA device: set Runtime > Change runtime type > GPU, then rerun"
    exit 1
fi
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# 3. one run per model, dataset and seed set; results merge into $OUT/results.csv
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do
    case "$m" in
        idp_dsn)  mod=lsp.ext.idp_dsn ;;
        polardsn) mod=lsp.ext.polardsn ;;
        *) echo "unknown model $m (idp_dsn, polardsn)"; exit 1 ;;
    esac
    for ds in ${DATASETS//,/ }; do
        echo "== $m on $ds, seeds: $SEEDS"
        python -u -m "$mod" --dataset "$ds" --seeds $SEEDS --device cuda --out "$OUT" --save-preds
    done
done

tar -czf "$ARCHIVE" -C "$REPO" "$OUT"
echo "archive: $ARCHIVE"
