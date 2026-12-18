#!/usr/bin/env bash
# DyGFormer and TGN link-sign runs on a fresh Google Colab VM (GPU runtime).
#
# Expected layout, from an uploaded tarball:
#   /content/lsp_repo/             the repository (lsp/, tests/, scripts/, ...)
#   /content/lsp_repo/data/raw/    the load_dataset cache: bitcoin-alpha.csv.gz, bitcoin-otc.csv.gz
# With the cache in place nothing is downloaded. Without it, load_dataset fetches from SNAP.
#
# Output: /content/lsp_repo/results/stream_dyg/ and the archive /content/dyg_out.tgz.

REPO=/content/lsp_repo
OUT_REL=results/stream_dyg
ARCHIVE=/content/dyg_out.tgz
SEEDS=(0 1 2 3 4 5 6 7 8 9)
DATASETS=(bitcoin-alpha bitcoin-otc)
MODELS=(DyGFormer TGN)

cd "$REPO" || { echo "missing $REPO"; exit 1; }

# Colab ships torch (CUDA), numpy, pandas, scipy and scikit-learn. Install only what is missing.
# The import name is checked first; the pip name follows after the colon.
need=()
for pair in numpy:numpy pandas:pandas torch:torch scipy:scipy sklearn:scikit-learn gensim:gensim; do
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

for ds in "${DATASETS[@]}"; do
    f="data/raw/${ds}.csv.gz"
    [ -f "$f" ] || echo "warning: $f not found; load_dataset will download the SNAP file"
done

status=0
for model in "${MODELS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        echo "== $ds $model, seeds ${SEEDS[*]}"
        if ! python -m lsp.dyg_sign --dataset "$ds" --model "$model" --seeds "${SEEDS[@]}" \
                --device cuda --save-preds --out "$OUT_REL/"; then
            echo "FAILED: $ds $model"
            status=1
        fi
    done
done

tar -czf "$ARCHIVE" -C "$REPO" "$OUT_REL" && echo "wrote $ARCHIVE"
echo "done with exit status $status"
exit "$status"
