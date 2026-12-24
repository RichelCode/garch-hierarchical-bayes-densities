#!/usr/bin/env bash
# Rebuild every number, table and figure in the paper from data/raw, then the PDF.
#   python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
#   ./run_all.sh            (about 15 minutes on a 4-core laptop)
set -euo pipefail
PY="${PYTHON:-python}"
for s in 01_build_panel 02_descriptives_stationarity 03_garch 04_hierarchical_bayes \
         05_density_evaluation 06_transfer 07_point_and_drift 08_figures 09_tables; do
  printf '\n\033[1m[%s]\033[0m\n' "$s"
  "$PY" "scripts/$s.py"
done
if command -v latexmk >/dev/null; then
  (cd paper && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null && echo "paper/main.pdf built")
fi
