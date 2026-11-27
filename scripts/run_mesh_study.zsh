#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

for n in 24 36 48 64 128 196; do
    "$PYTHON" "$PROJECT_DIR/src/thermal-cavity/run.py" --nx "$n" --ny "$n" --nz "$n"
done