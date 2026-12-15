"""Geometric coupling matrices for hybrids on periodic 2D lattices.

Field polarization e = x-axis (in the lattice plane).
L_ij = (3 cos^2 theta_ij - 1) / (r_ij / d)^3, minimum-image convention on an
n x n torus; d = lattice spacing (also the reference length r0).
"""
import numpy as np


def lattice_points(kind, n):
    """Positions (in units of the spacing d) and the two periodic box vectors."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    if kind == "square":
        a1, a2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    elif kind == "triangular":
        a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    else:
        raise ValueError(kind)
    pos = i[:, None] * a1 + j[:, None] * a2
    return pos, n * a1, n * a2


def coupling_matrix(pos, A1, A2):
    """Dipolar coupling with minimum-image periodic boundaries."""
    d = pos[:, None, :] - pos[None, :, :]
    # minimum image in lattice coordinates
    M = np.column_stack([A1, A2])
    s = np.linalg.solve(M, d.reshape(-1, 2).T).T
    s -= np.round(s)
    d = (M @ s.T).T.reshape(d.shape)
    r = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(r, np.inf)
    cos2 = (d[..., 0] / r) ** 2
    L = (3 * cos2 - 1) / r ** 3
    np.fill_diagonal(L, 0.0)
    return L


def lattice_spectrum(kind, n):
    pos, A1, A2 = lattice_points(kind, n)
    L = coupling_matrix(pos, A1, A2)
    L = 0.5 * (L + L.T)
    ell = np.linalg.eigvalsh(L)
    sigma = L.sum(axis=1)
    return L, ell, sigma
