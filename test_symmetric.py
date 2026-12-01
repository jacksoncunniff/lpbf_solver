# packages
import argparse
import h5py
from pathlib import Path
from typing import Optional

# Local classes
from core import mesh
from core.mesh import Mesh
from core.fields import FlowField, FaceField
from core.settings import SolveSettings, PlotSettings

from solver.energy import TemperatureModule
from solver.simple import SIMPLEcfd
from solver.simple import RunModes

from postprocessing.visualize import *

def setup():
    parser = argparse.ArgumentParser(

    )
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--nz", type=int, default=50)
    parser.add_argument("--dt", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--mode", type=str, default="ADI")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--S", type=int, default=500)
    parser.add_argument("--o", type=str, default="runs/test")

    args = parser.parse_args()
    x = 0.5*1e-3# in [m]
    y = 0.5*1e-3
    z = 0.5*1e-3
    steps = args.steps
    mesh: Mesh = Mesh(x, y, z, args.nx, 1, args.nz, args.dt)
        # material = Material()
    solverSettings = SolveSettings(0.25, 50, relaxation_factor=0.25, laser_power=args.L, laser_speed=0.0, save_path=args.o)


    return solverSettings, mesh, steps, args.mode

def save_fields_to_h5(fields, filename, time=0.0, faces=None):
    
    PROJECT_ROOT = Path(__file__).resolve().parent
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = fields.mesh

    with h5py.File(path, "w") as h5:
        h5.attrs["time_s"] = time

        grid = h5.create_group("mesh")
        for name in ("x", "y", "z"):
            grid.create_dataset(name, data=getattr(mesh, name))

        for name in (
            "Nx", "Ny", "Nz", "Lx", "Ly", "Lz",
            "dx", "dy", "dz", "dt",
        ):
            grid.attrs[name] = getattr(mesh, name)

        for group_name, obj in (("fields", fields), ("faces", faces)):
            if obj is None:
                continue

            group = h5.create_group(group_name)
            for name, value in vars(obj).items():
                if isinstance(value, np.ndarray):
                    group.create_dataset(
                        name, data=value, compression="gzip"
                    )

    return path

def solve_symmetric_heat(solveSettings: SolveSettings, mesh: Mesh, solveSteps = 100):

    # Initialize variables and fields
    Nq = mesh.Nx
    Nz = mesh.Nz
    fields = FlowField(mesh, Nq, Nz)
    faces = FaceField(mesh)

    # Setup solver projects
    energy = TemperatureModule(solveSettings, fields, faces, mesh, mesh.dt)
    simpleSolve =  SIMPLEcfd(solveSettings, fields, faces, mesh, mesh.dt, mode=mode)  

    # Run time variables
    t = 0
    
    # Main CFD execution loop
   
    print("Entering solve loop")
    for _ in range(solveSteps):

        t = _ * mesh.dt
        fields.update_material_properties()

        if _ < (solveSteps/10+1):
            energy.laser_update(current_t = t)        


        fields.update_material_properties()
        fields.calculate_temperature_gradients()

        energy.solve_energy()
        fields.uq_old[:] = fields.uq
        fields.w_old[:] = fields.w


    fields = fields

    return fields



if __name__ == "__main__":

    # Initial settings for single solve
    solverSettings, mesh, steps, mode = setup()

    F = solve_symmetric_heat(solverSettings, mesh, )


    # Save results
    path = save_fields_to_h5(
        depthFields,
        f"{solverSettings.save_path}.h5",
        time=1e-6*50,
        faces=None,
    )


    print(f"Saved to: {path}")


