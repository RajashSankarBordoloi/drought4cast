#!/usr/bin/env bash
# scripts/build_architecture_figure.sh
# Build the TikZ/PlotNeuralNet-style DroughtMamba architecture figure (Path B).
#   1. export real map PNG panels + meta.tex   (matplotlib, offline)
#   2. compile the TikZ figure to a tight-cropped PDF  (pdflatex + preview)
#   3. rasterise a PNG preview                  (pdftoppm)
#   4. send the PNG to Telegram                 (unless --no-telegram)
#
# Run from anywhere; it cd's to the repo root. Outputs land in figures/arch/.
set -eo pipefail   # NB: no `-u` — conda's own activate scripts use unbound vars

NO_TG=0
[ "${1:-}" = "--no-telegram" ] && NO_TG=1

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
OUT="figures/arch"
TEX="scripts/architecture_figure.tex"

# 1. panels + meta.tex (needs the conda env for numpy/matplotlib).
#    Disable set -e around conda activation (its scripts can return nonzero).
set +e
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
conda activate mamba 2>/dev/null
set -e
export MKL_THREADING_LAYER=GNU
python scripts/export_arch_panels.py

# 2. compile from INSIDE figures/arch so panels + meta.tex resolve in CWD.
#    Run twice (preview/tightpage settles the bbox on the 2nd pass).
mkdir -p "$OUT"
( cd "$OUT"
  for _ in 1 2; do
    pdflatex -interaction=nonstopmode -halt-on-error \
             -jobname=architecture "$REPO/$TEX" \
             > pdflatex.log 2>&1 || { echo "pdflatex FAILED — tail of log:"; tail -30 pdflatex.log; exit 1; }
  done
)
echo "wrote $OUT/architecture.pdf"

# 3. PNG preview (300 dpi)
pdftoppm -png -r 300 -singlefile "$OUT/architecture.pdf" "$OUT/architecture"
echo "wrote $OUT/architecture.png"

# 4. Telegram
if [ "$NO_TG" -eq 0 ]; then
  bash jobs/tg.sh document "$OUT/architecture.png" || echo "(telegram send skipped/failed)"
fi
