import numpy as np
import matplotlib.pyplot as plt
import h5py
from core.mesh import Mesh
from core.fields import FlowField
from core.settings import SolveSettings, PlotSettings

# def plot_temperature(fields: FlowField):

#     fig, ax = plt.subplots()
#     ax.pcolormesh(fields.T, cmap='inferno')
#     plt.show()


def plot_temperature(fields: FlowField):
    mesh = fields.mesh

    x_edges = np.arange(mesh.Nx + 1) * mesh.dx * 1e6
    z_edges = np.arange(mesh.Nz + 1) * mesh.dz * 1e6

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    image = ax.pcolormesh(
        x_edges,
        z_edges,
        fields.T,
        shading="flat",
        cmap="inferno",
    )

    ax.set(
        xlabel="x [μm]",
        ylabel="Depth [μm]",
        title="Temperature field",
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()

    fig.colorbar(image, ax=ax, label="Temperature [K]")

    return fig, ax

def plot_velocity(fields: FlowField):
    mesh = fields.mesh

    x_edges = np.arange(mesh.Nx + 1) * mesh.dx * 1e6
    z_edges = np.arange(mesh.Nz + 1) * mesh.dz * 1e6

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    image = ax.pcolormesh(
        x_edges,
        z_edges,
        fields.uq,
        shading="flat",
        cmap="inferno",
    )

    ax.set(
        xlabel="x [μm]",
        ylabel="Depth [μm]",
        title="X-Velocity field",
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()

    fig.colorbar(image, ax=ax, label="Velocity [m/s]")

    return fig, ax


def plot_temp_h5(path: str):
    
    with h5py.File(path, "r") as h5:
        # Attributes: scalar mesh metadata
        Nx = int(h5["mesh"].attrs["Nx"])
        Nz = int(h5["mesh"].attrs["Nz"])
        dx = float(h5["mesh"].attrs["dx"])
        dz = float(h5["mesh"].attrs["dz"])

        # Datasets: coordinate and field arrays
        x = h5["mesh/x"][:]
        z = h5["mesh/z"][:]
        T = h5["fields/T"][:]

        time = h5.attrs["time_s"]
    

    x_edges = np.arange(Nx + 1) * dx * 1e6
    z_edges = np.arange(Nz + 1) * dz * 1e6

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    image = ax.pcolormesh(
        x_edges,
        z_edges,
        T,
        shading="flat",
        cmap="inferno",
    )

    ax.set(
        xlabel="x [μm]",
        ylabel="Depth [μm]",
        title="Temperature field",
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()

    fig.colorbar(image, ax=ax, label="Temperature [K]")

    return fig, ax



def plot_velocity_h5(path: str):
    
    with h5py.File(path, "r") as h5:
        # Attributes: scalar mesh metadata
        Nx = int(h5["mesh"].attrs["Nx"])
        Nz = int(h5["mesh"].attrs["Nz"])
        dx = float(h5["mesh"].attrs["dx"])
        dz = float(h5["mesh"].attrs["dz"])


        # Datasets: coordinate and field arrays
        x = h5["mesh/x"][:]
        z = h5["mesh/z"][:]
        U = h5["fields/uq"][:]
        W = h5["fields/w"][:]

        time = h5.attrs["time_s"]


    velocity = np.sqrt(U**2 + W**2)
    velocity = np.sqrt(W**2)

    x_edges = np.arange(Nx + 1) * dx * 1e6
    z_edges = np.arange(Nz + 1) * dz * 1e6

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    image = ax.pcolormesh(
        x_edges,
        z_edges,
        velocity,
        shading="flat",
        cmap="inferno",
    )

    ax.set(
        xlabel="x [μm]",
        ylabel="Depth [μm]",
        title="Temperature field",
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()

    fig.colorbar(image, ax=ax, label="Temperature [K]")

    return fig, ax


def plot_velocity_streams(path, stride=1):
    with h5py.File(path, "r") as h5:
        # Attributes: scalar mesh metadata
        Nx = int(h5["mesh"].attrs["Nx"])
        Nz = int(h5["mesh"].attrs["Nz"])
        dx = float(h5["mesh"].attrs["dx"])
        dz = float(h5["mesh"].attrs["dz"])
        Lx = float(h5["mesh"].attrs["Lx"])
        Lz = float(h5["mesh"].attrs["Lz"])
        
        # Datasets: coordinate and field arrays
        x = h5["mesh/x"][:]
        z = h5["mesh/z"][:]
        U = h5["fields/uq"][:]
        W = h5["fields/w"][:]

        T = h5["fields/T"][:]

        time = h5.attrs["time_s"]

    # Cell-center coordinates in micrometers
    X, Z = np.meshgrid(x * 1e6, z * 1e6)

    u = np.where(np.abs(U) > 1e-4, U, 0)
    w = np.where((np.abs(W)>1e-4), W, 0)
    speed = np.hypot(u, w)

    selection = (slice(None, None, stride),
                 slice(None, None, stride))

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")

    arrows = ax.quiver(
        X[selection],
        Z[selection],
        u[selection],
        w[selection],
        speed[selection],
        angles="xy",
        scale_units="width",
        scale= 7 * max(float(speed.max()), 1e-12),
        cmap="viridis",
    )

    # lw = 5*speed / speed.max()
    # arrows = ax.streamplot(X, Z, u, w, density=3, color='k', linewidth=1, num_arrows=1, maxlength=1)
    # ax.set_title('Varying Line Width')

    # Temperature isotherms
    contours = ax.contour(
        X, Z, T,
        levels=[1878, 1928],
        colors=["red", "blue"],
        linewidths=1.0
    )

    # Label temperature contours
    ax.clabel(contours, inline=True, fontsize=8, fmt="%.0f K")

    ax.invert_yaxis()
    ax.set_xlabel("X [µm]")
    ax.set_ylabel("Z [µm]")

    ax.set(
        xlabel="x [μm]",
        ylabel="Depth [μm]",
        title="Velocity distribution",
        xlim=(0, Lx * 1e6),
        ylim=(Lz * 1e6, 0),
    )
    ax.set_aspect("equal")
    fig.colorbar(arrows, ax=ax, label="Speed [m/s]")

    return fig, ax