#!/usr/bin/env bash
# SignDyG re-implementation (lsp.signdyg) runs on a fresh Google Colab VM (GPU runtime).
#
# Expected layout, from an uploaded tarball:
#   /content/lsp_repo/             the repository (lsp/, tests/, scripts/, ...)
#   /content/lsp_repo/data/raw/    the load_dataset cache: bitcoin-alpha, bitcoin-otc, wiki-rfa files
# With the cache in place nothing is downloaded. Without it, load_dataset fetches from SNAP.
# The sequence precompute runs on the VM CPU and is cached under data/cache (not archived).
#
# Output: /content/lsp_repo/results/dyg_signdyg/<dataset>/ for each dataset, and the archive
# /content/signdyg_out.tgz.

REPO=/content/lsp_repo
OUT_ROOT=results/dyg_signdyg
ARCHIVE=/content/signdyg_out.tgz
SEEDS=(0 1 2)
DATASETS=(bitcoin-alpha bitcoin-otc wiki-rfa)

cd "$REPO" || { echo "missing $REPO"; exit 1; }

# Colab ships torch (CUDA), numpy, pandas, scipy and scikit-learn. Install only what is missing.
# The import name is checked first; the pip name follows after the colon.
need=()
for pair in numpy:numpy pandas:pandas torch:torch scipy:scipy sklearn:scikit-learn; do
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
for ds in "${DATASETS[@]}"; do
    echo "== $ds SignDyG-reimpl, seeds ${SEEDS[*]}"
    if ! python -m lsp.signdyg --dataset "$ds" --seeds "${SEEDS[@]}" \
            --device cuda --save-preds --out "$OUT_ROOT/$ds/"; then
        echo "run did not complete: $ds"
        status=1
    fi
done

tar -czf "$ARCHIVE" -C "$REPO" "$OUT_ROOT" && echo "wrote $ARCHIVE"
echo "done with exit status $status"
exit "$status"
