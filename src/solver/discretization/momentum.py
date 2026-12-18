import numpy as np
from numpy.ctypeslib import as_array
from scipy.sparse import coo_array

from src.solver.core.boundary_conditions import BoundaryCondition
from src.solver.core.fields import FaceField, FlowField
from src.solver.core.mesh import Mesh
# from core.material import Material
from typing import Literal, Optional
MomentumComponent = Literal["uq", "w"]
BoundarySide = Literal["left", "bottom", "top", "right"]
Corners = Literal["NW", "NE", "SW", "SE"]

class MomentumAssembler:
    """
    Assemble the discretized 2D momentum equations.

    Uses cell-centered velocity fields and face-centered
    mass fluxes on a structured collocated FVM mesh.
    """
    def __init__(self, mesh: Mesh, boundary_conditions: Optional[BoundaryCondition] = None):
        self.mesh = mesh
        # self.material = material
        self.bc = boundary_conditions
        self.N = mesh.Nx * mesh.Nz

    def assemble_u(self, fields: FlowField, faces: FaceField, dt):
        relaxation_factor = 0.5

        # Reset coeff matrix that is being returned
        # Au = np.zeros((self.N, self.N), dtype=np.float64)
        bu = np.zeros((self.mesh.Nz, self.mesh.Nx))

        # Intermediate link coeff matrices that will each be determined individually
        shape = (self.mesh.Nz, self.mesh.Nx)
        aE = np.empty(shape)
        aW = np.empty(shape)
        aS = np.empty(shape)
        aN = np.empty(shape)
        aP = np.empty(shape)
        a0 = np.empty(shape)
        b = np.empty(shape)

        # Flux matrices
        Fe = faces.flux_q[:, 1:]    #flux_q is Nx+1 in columns, since it has fluxes stored a face for cells
        Fw = faces.flux_q[:, :-1]   #take flux face values except for final column (would represent east flux for final cell)
        Fs = faces.flux_w[1:, :]    
        Fn = faces.flux_w[:-1, :]

        # Diffusion matrices
        De = np.zeros(shape)
        Dw = np.zeros(shape)
        Ds = np.zeros(shape)
        Dn = np.zeros(shape)

        #interpolate interior mu face values for diffusion coeff.
        mu_q = 0.5 * (fields.mu[:, :-1] + fields.mu[:, 1:])
        mu_z = 0.5 * (fields.mu[:-1, :] + fields.mu[1:, :])
        mu_q[:] = 4e-3
        mu_z[:] = 4e-3

        De[:, :-1]  = 2 * self.mesh.dz / self.mesh.dx * mu_q
        Dw[:, 1:]   = 2 * self.mesh.dz / self.mesh.dx * mu_q
        Ds[:-1, :]  = self.mesh.dx / self.mesh.dz * mu_z
        Dn[1:, :]   = self.mesh.dx / self.mesh.dz * mu_z        

        # Boundary diffusion
        De[:, -1] = 4 * self.mesh.dz / self.mesh.dx * fields.mu[:, -1]          #De for right
        Dw[:, 0] = 4 * self.mesh.dz / self.mesh.dx * fields.mu[:, 0]            #Dw for left
        Ds[-1, :] = 2 * self.mesh.dx / self.mesh.dz * fields.mu[-1, :]      #Ds for bottom row
        Dn[0, :] = 0

        ## Construct links with upwinding
        aE = De + np.maximum(-Fe, 0)
        aW = Dw + np.maximum(Fw, 0)
        aS = Ds + np.maximum(-Fs, 0)
        aN = Dn + np.maximum(Fn, 0)
        a0 = fields.rho * (self.mesh.dx * self.mesh.dz) / dt

        # source momentum from mushy zone
        V = self.mesh.dx * self.mesh.dz * 1
        source_momentum_sink = np.zeros_like(aP)
        fields.calculate_liquid_frac()
        source_momentum_sink = self._source_momentum(fields.liquid_frac, fields.uq) * V


        # This must happen before zero-out block because central coeff. needs the boundary cell diffusion contribution
        # it is then zero-ed out because there is no neighboring cell on the boundary
        # aP: np.ndarray = aE + aW + aN + aS + (Fe - Fw + Fs - Fn) + a0
        aP: np.ndarray = aE + aW + aN + aS + (Fe - Fw + Fs - Fn) + a0 - source_momentum_sink
        

        ## Zero-out non neighbors   ~  should handle corners automatically too!
        aE[:, -1] = 0.0         # no right cell neighbors on last col
        aW[:, 0] = 0.0          # no left cell neighbors on first col
        aN[0, :] = 0.0          # no top cell neighbors on top row
        aS[-1, :] = 0.0         # no bottom cell neighbors on bottom row

        # RHS
        # transient contribution from a0 * w at time step
        bu += a0 * fields.uq_old - V * fields.dpdx

        #Relaxatoin factors
        bu += ((1.0 - relaxation_factor) / relaxation_factor) * aP * fields.uq
        aP /= relaxation_factor

        # transposed momentum from u velocity
        dwdx_z = 0.5 * (fields.dwdx[:-1, :] + fields.dwdx[1:, :])
        
        tau_cross = mu_z * dwdx_z

        diffusion_stress = np.zeros_like(bu)
        diffusion_stress[:-1, :] += tau_cross * self.mesh.dx  # south
        diffusion_stress[1:, :]  -= tau_cross * self.mesh.dx  # north



        # # source surface tension from marangoni effect
        surface_tension = np.zeros_like(bu)
        surface_tension[0, :] = self._source_surf_tension(fields.dgamma_dT, fields.dTdx, fields.T)

        # bu += diffusion_stress +  surface_tension + source_momentum_sink * fields.uq_old
        bu += diffusion_stress +  surface_tension

        bu_ = bu.copy()
        aP_ = aP.copy()
        aE_ = aE.copy()
        aW_ = aW.copy()
        aS_ = aS.copy()
        aN_ = aN.copy()

        bu = bu.ravel()
        aP = aP.ravel()
        aE = aE.ravel()
        aW = aW.ravel()
        aS = aS.ravel()
        aN = aN.ravel()

        Nx = self.mesh.Nx
        Nz = self.mesh.Nz
        Au = self._build_sparse_matrix(aE, aW, aS, aN, aP, Nx, Nz)
        return Au, bu, aP, aE_, aW_, aS_, aN_, aP_, bu_

    

    def assemble_w(self, fields: FlowField, faces: FaceField, dt):
        """Assembly matrix for link coefficients to solve w-momentum equation

        Args:
            fields (FlowField): Field data from most recent m time step iteration
            faces (FaceField): Flux data from most recent m time step iteration
            dt (_type_): the time increment specified in solve

        Returns:
            Aw, bw, aP: Sparse momentum matrix, RHS vector, diagonals for aP
        """
        # Reset coeff matrix that is being returned
        Aw = np.zeros((self.N, self.N), dtype=np.float64)
        bw = np.zeros((self.mesh.Nz, self.mesh.Nx))

        # Intermediate link coeff matrices that will each be determined individually
        shape = (self.mesh.Nz, self.mesh.Nx)
        aE = np.empty(shape)
        aW = np.empty(shape)
        aS = np.empty(shape)
        aN = np.empty(shape)
        aP = np.empty(shape)
        a0 = np.empty(shape)
        b = np.empty(shape)

        # Flux matrices
        Fe = faces.flux_q[:, 1:]    #flux_q is Nx+1 in columns, since it has fluxes stored a face for cells
        Fw = faces.flux_q[:, :-1]   #take flux face values except for final column (would represent east flux for final cell)
        Fs = faces.flux_w[1:, :]    
        Fn = faces.flux_w[:-1, :]

        # Diffusion matrices
        De = np.zeros(shape)
        Dw = np.zeros(shape)
        Ds = np.zeros(shape)
        Dn = np.zeros(shape)

        #interpolate interior mu face values for diffusion coeff.
        mu_q = 0.5 * (fields.mu[:, :-1] + fields.mu[:, 1:])
        mu_z = 0.5 * (fields.mu[:-1, :] + fields.mu[1:, :])

        mu_q[:] = 4e-3
        mu_z[:] = 4e-3

        De[:, :-1]  = self.mesh.dz / self.mesh.dx * mu_q
        Dw[:, 1:]   = self.mesh.dz / self.mesh.dx * mu_q
        Ds[:-1, :]  = 2 * self.mesh.dx / self.mesh.dz * mu_z
        Dn[1:, :]   = 2 * self.mesh.dx / self.mesh.dz * mu_z        

        # Boundary diffusion
        De[:, -1] = self.mesh.dz / self.mesh.dx * fields.mu[:, -1] * 2          #De for right
        Dw[:, 0] = self.mesh.dz / self.mesh.dx * fields.mu[:, 0] * 2            #Dw for left
        Ds[-1, :] = 2 * self.mesh.dx / self.mesh.dz * fields.mu[-1, :] * 2      #Ds for bottom row
        
        # double check this formulation for the top surface.... TODO
        Dn[0, :] = 2 * self.mesh.dx / self.mesh.dz * fields.mu[0, :] * 2        #Dn for top surface

        ## Construct links with upwinding
        aE = De + np.maximum(-Fe, 0)
        aW = Dw + np.maximum(Fw, 0)
        aS = Ds + np.maximum(-Fs, 0)
        aN = Dn + np.maximum(Fn, 0)
        a0 = fields.rho * (self.mesh.dx * self.mesh.dz) / dt

        # source momentum from mushy zone
        V = self.mesh.dx * self.mesh.dz * 1
        source_momentum_sink = np.zeros_like(bw)
        fields.calculate_liquid_frac()
        source_momentum_sink = self._source_momentum(fields.liquid_frac, fields.w_old) * V


        # This must happen before zero-out block because central coeff. needs the boundary cell diffusion contribution
        # it is then zero-ed out because there is no neighboring cell on the boundary
        relaxation_factor = 0.5
        aP: np.ndarray = aE + aW + aN + aS + (Fe - Fw + Fs - Fn) + a0 - source_momentum_sink
        # aP: np.ndarray = aE + aW + aN + aS + (Fe - Fw + Fs - Fn) + a0
        
        ## Zero-out non neighbors   ~  should handle corners automatically too!
        aE[:, -1] = 0.0         # no right cell neighbors on last col
        aW[:, 0] = 0.0          # no left cell neighbors on first col
        aN[0, :] = 0.0          # no top cell neighbors on top row
        aS[-1, :] = 0.0         # no bottom cell neighbors on bottom row

        # RHS
        
        # transient contribution from a0 * w at time step
        
        bw += a0 * fields.w_old - V * fields.dpdz
        bw += ((1.0 - relaxation_factor) / relaxation_factor) * aP * fields.w
        aP /= relaxation_factor

        # transposed momentum from u velocity
        dudz_x = 0.5 * (fields.dudz[:, :-1] + fields.dudz[:, 1:])
        tau_cross = dudz_x * mu_q
        diffusion_stress = np.zeros_like(bw)
        diffusion_stress[:, 1:] -= tau_cross * self.mesh.dz # west contribuion
        diffusion_stress[:, :-1] += tau_cross * self.mesh.dz # east contribution

        # bw += diffusion_stress + source_momentum_sink * fields.w_old
        bw += diffusion_stress

        bw_ = bw.copy()
        aP_ = aP.copy()
        aE_ = aE.copy()
        aW_ = aW.copy()
        aS_ = aS.copy()
        aN_ = aN.copy()

        # print(f"aS: {aS}")
        bw = bw.ravel()
        aP = aP.ravel()
        aE = aE.ravel()
        aW = aW.ravel()
        aS = aS.ravel()
        aN = aN.ravel()

        Nx = self.mesh.Nx
        Nz = self.mesh.Nz

        Aw = self._build_sparse_matrix(aE, aW, aS, aN, aP, Nx, Nz)
        return Aw, bw, aP, aE_, aW_, aS_, aN_, aP_, bw_

    def _source_momentum(self, e_vector, u_vector):
        # source momentum sink from the mushy zone
        # utilizes full vector operation

        G = 1.6e6 # permeability
        d = 1e-3  # computational constant to avoid div by 0

        # return -G * (1-e_vector)**2 / (e_vector**3 + d) * u_vector
        return -G * (1-e_vector)**2 / (e_vector**3 + d)

    def _source_surf_tension(self, dgamma_dT: np.ndarray, dTdq: np.ndarray, T: np.ndarray):

        T_top = T[0,:]
        liq_mask = T_top > 1928
        dTdq_topRow = dTdq[0, :]

        dgamma_dT = np.zeros_like(dgamma_dT)
        dgamma_dT[:] = 1 * (-0.26 * 1e-3)
        
        s = np.zeros_like(dTdq_topRow)
        s[liq_mask] = dgamma_dT[liq_mask] * dTdq_topRow[liq_mask] * self.mesh.dx    # TODO - make variable cross area for non regular grids

        return s

    def _build_sparse_matrix(self, aE, aW, aS, aN, aP, Nx, Nz):
        N = Nx * Nz
        k = np.arange(N)
        east  = k[k % Nx != Nx - 1]
        west  = k[k % Nx != 0]
        north = k[k >= Nx]
        south = k[k < N - Nx]

        rows = np.concatenate([
            k,
            east,
            west,
            north,
            south
        ])

        cols = np.concatenate([
            k,
            east+1,
            west-1,
            north-Nx,
            south+Nx
        ])

        values = np.concatenate([
            aP.ravel(),
            -aE.ravel()[east],
            -aW.ravel()[west],
            -aN.ravel()[north],
            -aS.ravel()[south]
        ])

        A = coo_array((values, (rows, cols)), shape=(N, N)).tocsr()
        return A
