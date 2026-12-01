#!/bin/zsh

# this script is intended to run the main.py file for a single case with simulation parameters define below

set -e

PROJECT_DIR="${0:A:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
output="runs/test_heat"

STEPS=250    # iteration control
n=100         # mesh count 
L=20         # laser power [W]
S=0        # laser speed [mm/s]


"$PYTHON" "$PROJECT_DIR/test_symmetric.py" --nx "$n" --nz "$n" --dt 1e-5 --steps $STEPS --L $L --S $S --o $output
"$PYTHON" "$PROJECT_DIR/plot.py" --f $output    
