#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
STEPS=1000
n=128
L=50

for S in 500 750 1000 1250; do
    # "$PYTHON" "$PROJECT_DIR/main.py" --nx "$n" --nz "$n" --dt 1e-6 --steps $STEPS --L $L --S $S
    echo "$S"
done