"""Time integration of an ensemble of dots (with or without nanoparticles).

Local field at dot i:  Om_t_i = Om0 * e_i + (M P)_i      (see coupling.py)
State: array of shape (8, N) (ordering as in hybrid.py).
"""
import numpy as np
from scipy.integrate import solve_ivp
from hybrid import rhs, polarization


def network_rhs(t, Y, Om_vec, M, p, N):
    y = Y.reshape(8, N)
    Om_t = Om_vec + M @ polarization(y)
    return rhs(y, Om_t, p).ravel()


def integrate(y0, Om0, e, M, p, t_end, n_out=400, rtol=1e-7, atol=1e-10):
    """Om0: real pump Rabi frequency; e: enhancement vector; M: coupling matrix.
    Returns times, states (8, N, n_out) and |local field| (N, n_out)."""
    N = M.shape[0]
    Om_vec = Om0 * e
    t_eval = np.linspace(0, t_end, n_out)
    sol = solve_ivp(network_rhs, (0, t_end), y0.ravel(), args=(Om_vec, M, p, N),
                    t_eval=t_eval, method="RK45", rtol=rtol, atol=atol)
    Y = sol.y.reshape(8, N, -1)
    Om_t = Om_vec[:, None] + M @ polarization(Y)
    return sol.t, Y, np.abs(Om_t)
