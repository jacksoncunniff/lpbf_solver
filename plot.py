from postprocessing import visualize as vs
from pathlib import Path
import matplotlib.pyplot as plt
import argparse


def getPathToOpen():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f", type=str, default="results/runs/test")
    args = parser.parse_args()

    PROJECT_ROOT = Path(__file__).resolve().parent
    results_dir = PROJECT_ROOT / "results/"
    filepath = results_dir / args.f
    # results_dir.mkdir(parents=True, exist_ok=True)
    
    return str(filepath) + ".h5"


if __name__ == "__main__":
    
    file = getPathToOpen()
    # fig, ax = vs.plot_velocity_streams(file)
    fig, ax = vs.plot_temp_h5(file)
    plt.show()