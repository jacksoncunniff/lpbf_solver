# Ti6Al4V data
import numpy as np

def density_ti_solid(T):
    # kg / m3

    return np.where(
        T < 1923,
        4420 - 0.154 * (T - 273),
        3920 - 0.68 * (T - 1923)

    )

def density_ti_powder(T):
    # kg / m3

    return np.where(
        T < 1923,
        (4420 - 0.154 * (T - 273)) * (1 - 0.45),
        3920 - 0.68 * (T - 1923)

    )


# def Cp_ti(T):
#     # J / kg-K

#     return np.where(
#         T < 1923,
#         614.0582 - 0.3248 * T + T**2 * 7.625e-4,
#         831
#     )

def Cp_ti(T):
    """Approximate Cp digitized from the graph [J/(kg·K)]."""
    temperatures = np.array([
         298,  373,  473,  573,  673,  773,
         873,  973, 1073, 1173, 1265, 1373,
        1473, 1573, 1673, 1773, 1873, 1923,
    ], dtype=float)

    cp_values = np.array([
        550, 565, 585, 605, 630, 650,
        675, 695, 715, 735, 640, 660,
        680, 695, 715, 730, 755, 831,
    ], dtype=float)

    return np.interp(T, temperatures, cp_values)


# def K_ti(T):
#     # W/m-K
#     return np.where(
#         T < 1923,
#         1.57 + 0.016 * (T - 273) - (T - 273)**2 * 1e-6,
#         -6.66 + T * 1.83 * 1e-2
#     )

def K_ti_solid(T):
    """Approximate ks digitized from the graph [W/(m·K)]."""
    temperatures = np.array([
         298,  373,  473,  573,  673,  773,
         873,  973, 1073, 1173, 1265, 1373,
        1473, 1573, 1673, 1773, 1873, 1923,
        1973, 2073, 2173,
    ], dtype=float)

    k_values = np.array([
         7.2,  7.7,  9.0, 10.5, 11.6, 12.8,
        14.5, 15.8, 18.0, 20.4, 19.4, 21.2,
        23.0, 23.9, 24.9, 26.0, 27.2, 28.6,
        34.5, 34.7, 34.7,
    ], dtype=float)

    return np.interp(T, temperatures, k_values)

def K_ti_powder(T):
    """Approximate ks digitized from the graph [W/(m·K)]."""

    return K_ti_solid(T) * (1 - 0.45)**4


def mu_ti(T):
    # kg/m-s
    return 4e-3

def absorption_coeff_ti():

    return 0.8


