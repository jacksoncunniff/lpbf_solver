import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags_array

from src.solver.ADI import ADI
from src.solver.core.mesh import Mesh, Plane
from src.solver.core.settings import SolveSettings

from src.solver.core.fields import FlowField, FaceField
from src.solver.physics.heat_source import LaserSource
from src.solver.discretization.energy import EnergyAssembler

class TemperatureModule:


    def __init__(self, 
                 settings: SolveSettings, 
                 fields: FlowField,
                 faces: FaceField,
                 mesh: Mesh,
                 dt: float,
                 plane: Plane = "XZ",
                 ):

        self.dx = mesh.dx
        self.dz = mesh.dz
        self.dy = mesh.dy
        self.Nx = mesh.Nx
        self.Nz = mesh.Nz
        self.N = self.Nx * self.Nz

        self.fields = fields
        self.mesh = mesh
        self.faces = faces
        self.dt = dt
        self.settings = settings
        self.assembler = EnergyAssembler()

        self.laser_speed = settings.laser_speed
        self.laser_power = settings.laser_power

        print(f"Laser Speed = {self.laser_speed}")
        print(f"Laser Power = {self.laser_power}")

    def laser_update(self, current_t):
        
        laser = LaserSource(
                P = self.laser_power,       #[W]
                A = 0.8,                    #[1]
                Cp = self.fields.cp,        #[J/kg-K]
                a = 50*1e-6,                #[m] -> micrometer * 1e-6
                b = 50*1e-6,                #[m] ""
                c = 5*1e-6,               #[m] ""
                rho=self.fields.rho,        #[kg/m3]
                k=self.fields.k,            #[W/m3-K]
                V = self.laser_speed,       #[m/s]
                t_prime = current_t,        #[s]
        )

        dT = laser.temperature_update(
            fields              = self.fields, 
            mesh                = self.mesh, 
            current_time        = current_t, 
            delta_time          = self.mesh.dt)
        self.fields.T[:] += dT

    def solve_energy(self):
        shape = (self.Nz, self.Nx)
        A_T, b_T, aP_T, aP, aE, aW, aN, aS, a0 = self.assembler.assemble_temperature(
            self.mesh,
            self.fields,
            self.faces,
            self.mesh.dt
        )

        self.fields.T[:] = ADI(aP, aE, aW, aN, aS, b_T, field_of_interest=self.fields.T, Nx=shape[1], Nz=shape[0])

    def compute_depth(self):
        T = self.fields.T

        if not np.isfinite(T).all():
            raise FloatingPointError("Cannot compute depth from invalid Te Field")

        molten = T > 1878.0
        rows = np.flatnonzero(np.any(molten, axis=1))

        if rows.size == 0:
            return 0.0

        return float(self.mesh.z[rows[-1]])


    def compute_width(self):        ## TODO - width calculations
        T = self.fields.T

        if not np.isfinite(T).all():
            raise FloatingPointError("Cannot compute width from invalid Te Field")

        molten = T > 1878.0
        cols = np.flatnonzero(np.any(molten, axis=0))

        if cols.size == 0:
            return 0.0

        return float(self.mesh.z[cols[-1]])