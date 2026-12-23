"""Step 10. How much dephasing the instabilities tolerate.

8 x 8 square lattice, d = 35 nm. gam12 = gam13 = g and gam23 = max(g, 1/800 ps^-1). For each g the number of
points of the local-field grid that are oscillatory (uniform mode stable) or uniform-unstable
(middle branch, i.e. bistability) is counted, for bare dots and aligned prolate hybrids.

Output (in ../results/): step10_dephasing.csv
Runtime: about 1 minute.
"""
import os
import numpy as np
from hybrid import Params, steady_state, B_matrix
from coupling import hybrid_coupling, bare_coupling, mode_values

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
DOTS, BOX = 35.0 * np.column_stack([ii.ravel(), jj.ravel()]), 280.0 * np.eye(2)
XS = np.logspace(-4, 0.3, 350)


def count(EB, g, R):
    kw = dict(EB=EB, gam12=g, gam13=g, gam23=max(g, 1/800))
    pd = Params(**kw)
    M = (bare_coupling(DOTS, pd, BOX) if R is None else hybrid_coupling(DOTS, Params(R=R, **kw), BOX))[1]
    mu, V, _ = mode_values(M)
    k0 = np.argmax(np.abs(V.sum(axis=0)))
    others = np.unique(np.round(np.delete(mu, k0), 9))
    osc = uni = 0
    for x in XS:
        y, A = steady_state(x, pd)
        B1, B2 = B_matrix(1.0 + 0j, y, x, pd), B_matrix(1j, y, x, pd)
        ev = lambda z: np.linalg.eigvals(A + z.real[:, None, None] * B1 + z.imag[:, None, None] * B2).ravel()
        if ev(mu[k0:k0 + 1]).real.max() > 1e-9:
            uni += 1
            continue
        w = ev(others)
        lead = w[w.real.argmax()]
        osc += int(lead.real > 1e-9 and abs(lead.imag) > 1e-6)
    return osc, uni


with open(os.path.join(OUT, "step10_dephasing.csv"), "w") as fh:
    fh.write("EB,g,lattice,n_oscillatory,n_uniform_unstable\n")
    for EB in (-0.03, 0.0):
        for g in (1/1000, 1/800, 1/600, 1/550, 1/510, 1/500, 1/400, 1/300, 1/200, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2):
            for R in (None, 17.5, 13.0, 12.5):
                o, u = count(EB, g, R)
                fh.write(f"{EB},{g:.6f},{'bare' if R is None else R},{o},{u}\n")
