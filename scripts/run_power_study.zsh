#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
STEPS=1000
n=128


for L in 50 100 150 195; do
    # "$PYTHON" "$PROJECT_DIR/main.py" --nx "$n" --nz "$n" --dt 1e-6 --steps $STEPS -L $L
    echo "$L"
done