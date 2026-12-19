#!/usr/bin/env bash
# SEMBA (orig and clean variants) link-sign runs on a fresh Google Colab VM (GPU runtime).
#
# Expected layout, from an uploaded tarball:
#   /content/lsp_repo/             the repository (lsp/, tests/, scripts/, ...)
#   /content/lsp_repo/data/raw/    optional load_dataset cache; the SNAP files are fetched if absent
# The SEMBA checkout is fetched at the pinned commit by scripts/fetch_ext_semba.sh (needs git and
# GitHub access) unless third_party_ext/semba already exists.
#
# Output: /content/lsp_repo/results/stream_semba/ and the archive /content/semba_out.tgz.
# Override the seeds with SEEDS="0 1 2 ..." before running.

REPO=/content/lsp_repo
OUT_REL=results/stream_semba
ARCHIVE=/content/semba_out.tgz
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"
DATASETS=(bitcoin-alpha bitcoin-otc wiki-rfa reddit-body)
VARIANTS=(orig clean)

cd "$REPO" || { echo "missing $REPO"; exit 1; }

# Colab ships torch (CUDA), numpy, pandas, scipy and scikit-learn. Install only what is missing.
need=()
for pair in numpy:numpy pandas:pandas scipy:scipy sklearn:scikit-learn; do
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

# SEMBA's imports need torch_geometric; torch_scatter and torch_sparse are optional (lsp.ext.semba
# installs pure-torch stand-ins when they are missing, and records the choice in the output).
if ! python -c "import torch_geometric" >/dev/null 2>&1; then
    python -m pip install -q torch_geometric || { echo "pip install torch_geometric failed"; exit 1; }
fi
TV=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CU=$(python -c "import torch; print((torch.version.cuda or 'cpu').replace('.', ''))")
for pkg in torch_scatter torch_sparse; do
    python -c "import $pkg" >/dev/null 2>&1 || \
        python -m pip install -q "$pkg" -f "https://data.pyg.org/whl/torch-${TV}+cu${CU}.html" \
        || echo "warning: $pkg not installed from the PyG wheel index; using the stand-in"
done

if [ ! -f third_party_ext/semba/model_wrapper.py ]; then
    bash scripts/fetch_ext_semba.sh || { echo "fetch of SEMBA failed"; exit 1; }
fi

for ds in "${DATASETS[@]}"; do
    f="data/raw/${ds}.csv.gz"
    [ -f "$f" ] || echo "note: $f not cached; load_dataset will fetch the SNAP file"
done

python -m pytest -q tests/test_ext_semba.py || echo "warning: SEMBA tests failed; continuing"

status=0
for ds in "${DATASETS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
        echo "== $ds SEMBA $variant, seeds ${SEEDS[*]}"
        if ! python -m lsp.ext.semba --dataset "$ds" --variant "$variant" --seeds "${SEEDS[@]}" \
                --device cuda --save-preds --out "$OUT_REL/"; then
            echo "FAILED: $ds $variant"
            status=1
        fi
    done
done

tar -czf "$ARCHIVE" -C "$REPO" "$OUT_REL" && echo "wrote $ARCHIVE"
echo "done with exit status $status"
exit "$status"
