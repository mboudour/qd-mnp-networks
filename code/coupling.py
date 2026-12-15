"""Exact quasi-static coupling of N hybrids (dots + nanoparticles) with the
nanoparticle dipoles eliminated.

All dipoles and fields are projected on the field direction e = x (scalar dipole
model). Dot i sits at r_i, its nanoparticle at m_i = r_i + R x (hybrid axis along e).
With t(r) = (3 cos^2 theta - 1)/|r|^3, beta = gamma a b^2 (nm^3) and
kappa_r = mu^2 / (4 pi eps0 eps_env hbar eps_effS^2) (ps^-1 nm^3):

    K   = (I - beta T_mm)^(-1)
    e   = 1 + beta T_dm K 1                    (external-field enhancement at each dot)
    M   = kappa_r [T_dd + beta T_dm K T_md]    (dot-dot coupling, self-action on the diagonal)

so that the local field is  Om_t = Om0 * e + M P.
For a single hybrid, e = 1 + eta and M = G (hybrid.py). Since Im(beta) > 0, Im(M) is
positive semidefinite: the coupling is passive.
"""
import numpy as np


def _t(disp):
    r = np.linalg.norm(disp, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = (3 * (disp[..., 0] / r) ** 2 - 1) / r ** 3
    val[~np.isfinite(val)] = 0.0
    return val


def _wrap(disp, box):
    """Minimum image for a periodic box given by two column vectors (nm)."""
    if box is None:
        return disp
    s = np.linalg.solve(box, disp.reshape(-1, 2).T).T
    s -= np.round(s)
    return (box @ s.T).T.reshape(disp.shape)


def hybrid_coupling(dots, p, box=None):
    """dots: (N, 2) positions in nm. p: hybrid.Params. box: 2x2 matrix of periodic
    box vectors (columns, nm) or None for open boundaries.
    Returns e (N,), M (N, N) complex in ps^-1, and the smallest distance from a dot
    to a nanoparticle other than its own (nm)."""
    N = dots.shape[0]
    mnps = dots + np.array([p.R, 0.0])
    beta = p.gamma * p.a * p.b ** 2
    kappa_r = p.kappa(1.0)
    T_dd = _t(_wrap(dots[:, None] - dots[None], box))
    np.fill_diagonal(T_dd, 0.0)
    T_mm = _t(_wrap(mnps[:, None] - mnps[None], box))
    np.fill_diagonal(T_mm, 0.0)
    D_dm = _wrap(dots[:, None] - mnps[None], box)
    T_dm = _t(D_dm)                                   # field at dot i from MNP k
    K = np.linalg.inv(np.eye(N) - beta * T_mm)
    e = 1.0 + beta * (T_dm @ (K @ np.ones(N)))
    M = kappa_r * (T_dd + beta * T_dm @ K @ T_dm.T)
    M = 0.5 * (M + M.T)
    dist = np.linalg.norm(D_dm, axis=-1)
    np.fill_diagonal(dist, np.inf)
    return e, M, dist.min()


def bare_coupling(dots, p, box=None):
    """Dots without nanoparticles: e = 1, M = kappa_r T_dd."""
    T_dd = _t(_wrap(dots[:, None] - dots[None], box))
    np.fill_diagonal(T_dd, 0.0)
    return np.ones(dots.shape[0]), p.kappa(1.0) * T_dd + 0j, np.inf


def mode_values(M):
    """For a translation-invariant symmetric M on a lattice, M = M_R + i M_I with
    commuting real symmetric parts; return the complex eigenvalues mu_k on a common
    real orthonormal eigenbasis V (columns)."""
    _, V = np.linalg.eigh(M.real + 0.37 * M.imag)
    mu = np.einsum("ik,ij,jk->k", V, M, V)
    resid = np.linalg.norm(M @ V - V * mu[None, :]) / np.linalg.norm(M)
    return mu, V, resid
