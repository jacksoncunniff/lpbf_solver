# packages
import argparse
import time
import h5py
from pathlib import Path
from typing import Optional

# Local classes
from src.solver.core import mesh
from src.solver.core.mesh import Mesh
from src.solver.core.fields import FlowField, FaceField
from src.solver.core.settings import SolveSettings, PlotSettings

from src.solver.energy import TemperatureModule
from src.solver.simple import SIMPLEcfd
from src.solver.simple import RunModes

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
    x = 0.9*1e-3# in [m]
    y = 0.5*1e-3
    z = 0.5*1e-3
    steps = args.steps
    mesh: Mesh = Mesh(x, y, z, args.nx, 1, args.nz, args.dt)
    meshYZ: Mesh = Mesh(x, y, z, args.nx, 1, args.nz, args.dt)      ## TODO - implement YZ orientation solve
    # material = Material()
    solverSettings = SolveSettings(0.25, 50, relaxation_factor=0.25, laser_power=args.L, laser_speed=float(args.S/1000), save_path=args.o)
    plotSettings = PlotSettings()

    return solverSettings, plotSettings, mesh, steps, args.mode

def solve_depth(solveSettings: SolveSettings, plotSettings: PlotSettings, mesh: Mesh, steps: int, mode: Optional[RunModes] = None):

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
    steady_state = False
    i = 0
    n = steps
    depthUpdate = i
    depth = 0.0
    # Main CFD execution loop
   
    print("Entering solve loop")
    while not steady_state:
        # print(f"Step: {i+1}\nTime: {t}\n")

        fields.update_material_properties()
        energy.laser_update(current_t = t)        
        fields.update_material_properties()

        fields.calculate_temperature_gradients()

        simpleSolve.run(75)
        energy.solve_energy()
        fields.uq_old[:] = fields.uq
        fields.w_old[:] = fields.w
        depthNew = energy.compute_depth()
        print(f"Depth: {depthNew}")
        t += mesh.dt


        if (depthNew == depth):     # there is probably a better way to write this block
            # if the current depth of melt-pool does not change after x steps
            # return true and exit solver
                
                if ((i - depthUpdate) > 50) and (i>=500):
                    print("\n\n")
                    print(f"==== REACHED DEPTH BREAK CONDITION  @ {i} ====")
                    print("\n\n")
                    steady_state = True
                    
        else:
            # if the current depth is transient or has not had 10 steps
            # of same depth, return false and continue while loop
            depth = depthNew
            depthUpdate = i
        
        i += 1  # counter var
        if i > n: steady_state = True   # hard limit on iterations

    depthLen = depth
    depthTime = t
    fields = fields

    return depthLen, depthTime, fields

def time_mode(solveSettings, plotSettings, mesh, steps, mode: RunModes):
    start = time.perf_counter()
    solve_depth(
        solveSettings= solveSettings,
        plotSettings= plotSettings,
        mesh = mesh,
        steps=steps,
        mode="SPSOLVE"
    )
    end = time.perf_counter()
    print(f"Run: {mode} in {end-start:.4f}")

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

def solve_width(target_time: float, solveSettings: SolveSettings, mesh: Mesh, mode: Optional[RunModes] = None):
    width = 0.0

    # first change for width solve -> mesh will be square, Nz*Nz in size
    Nq = mesh.Nz
    Nz = mesh.Nz
    fields = FlowField(mesh, Nq, Nz)
    faces = FaceField(mesh)

    # Setup solver projects
    energy = TemperatureModule(solveSettings, fields, faces, mesh, mesh.dt)
    
    simpleSolve =  SIMPLEcfd(solveSettings, fields, faces, mesh, mesh.dt, mode=mode)  

    # Run time variables
    tsteps = round(target_time / mesh.dt)
    current = 0
    # Main CFD execution loop
   
    while current < tsteps:
        print(f"Step: {i+1}\nTime: {t}\n")

        fields.update_material_properties()
        energy.laser_update(current_t = t)        
        fields.update_material_properties()

        fields.calculate_temperature_gradients()

        simpleSolve.run(50)
        energy.solve_energy()
        fields.uq_old[:] = fields.uq
        fields.w_old[:] = fields.w
        print(f"Depth: {depthNew}")
        t += mesh.dt
        
        current += 1  # counter var

    depthLen = depth
    depthTime = t
    fields = fields
    width = energy.compute_width()
    return width, fields


if __name__ == "__main__":

    start = time.perf_counter()
    # Initial settings for single solve
    solverSettings, plotSettings, mesh, steps, mode = setup()

    # Depth solve and results
    depthLen, depthTime, depthFields = solve_depth(
        solveSettings= solverSettings,
        plotSettings= plotSettings,
        mesh = mesh,
        steps=steps,
        mode=mode
    )

    # Width solve and results
    # width, widthFields = solve_width(
    #     depthTime, 
    #     solverSettings,
    #     mesh,
    #     mode=mode
    # )

    # Save results
    path = save_fields_to_h5(
        depthFields,
        f"{solverSettings.save_path}.h5",
        time=1e-6*50,
        faces=None,
    )

    end = time.perf_counter()
    print(f"Depth: {depthLen} [m]")
    print(f"Time: {depthTime} [s]")
    print(f"Run time: {start-end:.2f} [s]")
    print(f"Saved to: {path}")


