"""Time integration of an ensemble of hybrids coupled by a geometric matrix L.

Local field at dot i:  Om_t_i = Om_ext + G P_i + c (L P)_i
State: array of shape (8, N) (see hybrid.py for the ordering).
"""
import numpy as np
from scipy.integrate import solve_ivp
from hybrid import rhs, polarization


def network_rhs(t, Y, Om_ext, p, c, L, N):
    y = Y.reshape(8, N)
    P = polarization(y)
    Om_t = Om_ext + p.G * P + c * (L @ P)
    return rhs(y, Om_t, p).ravel()


def integrate(y0, Om_ext, p, c, L, t_end, n_out=400, rtol=1e-7, atol=1e-10):
    N = L.shape[0]
    t_eval = np.linspace(0, t_end, n_out)
    sol = solve_ivp(network_rhs, (0, t_end), y0.ravel(), args=(Om_ext, p, c, L, N),
                    t_eval=t_eval, method="RK45", rtol=rtol, atol=atol)
    Y = sol.y.reshape(8, N, -1)
    P = polarization(Y)                                   # (N, n_out)
    Om_t = Om_ext + p.G * P + c * np.einsum("ij,jt->it", L, P)
    return sol.t, Y, np.abs(Om_t)
