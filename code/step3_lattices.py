"""Step 3. Periodic square lattice of hybrids with exact quasi-static coupling.

Uniform states: the lattice is translation invariant, so the local field enhancement
e and the uniform-mode eigenvalue mu_0 of the coupling matrix M (coupling.py) are the
same at every site, and a uniform state is a single hybrid with external field Om0*e
and feedback mu_0 (Prop. 1). Stability against every lattice mode k: Lambda(mu_k) < 0
(Prop. 2, with mu_k the complex eigenvalues of M on its real eigenbasis).

Two dot regimes:
  A  E_B = 0, dephasing 1/300 ps^-1          (standard CdSe parameters)
  B  E_B/hbar = -0.03 ps^-1, dephasing 1/1000 ps^-1 (gam23 = 1/800 ps^-1)
Three lattices (square, 16 x 16, spacing d = 35 nm, field along a lattice axis):
  bare dots (no nanoparticles); prolate hybrids (q = 3/2, axis parallel) at R = 17.5 and 13 nm.

Output (in ../results/):
  step3_lattices.pdf
  step3_lattices.csv   pump ranges per stability class
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from hybrid import Params, steady_state, polarization, B_matrix
from coupling import hybrid_coupling, bare_coupling, mode_values

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

N_SIDE, d = 16, 35.0
ii, jj = np.meshgrid(np.arange(N_SIDE), np.arange(N_SIDE), indexing="ij")
DOTS = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
BOX = d * N_SIDE * np.eye(2)
REGIMES = {
    "A": dict(Delta=0.0, EB=0.0, gam12=1/300, gam23=1/300, gam13=1/300),
    "B": dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000),
}
TITLES = {"A": "regime A", "B": "regime B"}
LATTICES = [("bare dots", None), ("hybrids, R = 17.5 nm", 17.5), ("hybrids, R = 13 nm", 13.0)]
x_grid = np.logspace(-5, 0, 700)
CLASS_STYLE = {"stable": dict(color="C0", lw=1.2),
               "uniform-unstable": dict(color="0.6", lw=1, ls="--"),
               "oscillatory pattern": dict(color="red", lw=2.5),
               "static pattern": dict(color="orange", lw=2.5)}


def leading(z, A, B1, B2):
    M = A[None] + z.real[:, None, None] * B1[None] + z.imag[:, None, None] * B2[None]
    ev = np.linalg.eigvals(M)
    k = np.argmax(ev.real, axis=1)
    return ev[np.arange(len(z)), k]


fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.9), sharex=True, sharey=True)
rows = []
BANDS = []
for r_i, (reg, DOT) in enumerate(REGIMES.items()):
    pd = Params(**DOT)
    pre = []
    for x in x_grid:
        y, A = steady_state(x, pd)
        pre.append((polarization(y), A, B_matrix(1.0 + 0j, y, x, pd), B_matrix(1j, y, x, pd)))
    for c_i, (label, R) in enumerate(LATTICES):
        ax = axes[r_i, c_i]
        if R is None:
            e, M, _ = bare_coupling(DOTS, pd, BOX)
        else:
            e, M, _ = hybrid_coupling(DOTS, Params(q=1.5, orientation="par", R=R, **DOT), BOX)
        mu, V, resid = mode_values(M)
        k0 = np.argmax(np.abs(V.sum(axis=0)))           # uniform mode
        mu0, mu_other, e0 = mu[k0], np.delete(mu, k0), e[0]
        Om0 = np.empty_like(x_grid)
        cls = np.empty(x_grid.size, dtype=object)
        for m, (x, (F, A, B1, B2)) in enumerate(zip(x_grid, pre)):
            Om0[m] = abs(x - mu0 * F) / abs(e0)
            if leading(np.array([mu0]), A, B1, B2)[0].real > 1e-9:
                cls[m] = "uniform-unstable"; continue
            ep = leading(mu_other, A, B1, B2)
            ep = ep[np.argmax(ep.real)]
            cls[m] = ("stable" if ep.real <= 1e-9 else
                      "oscillatory pattern" if abs(ep.imag) > 1e-6 else "static pattern")
        for name, st in CLASS_STYLE.items():
            sel = cls == name
            ax.plot(np.where(sel, Om0, np.nan), x_grid, label=name, **st)
            if sel.any():
                rows.append((reg, label, name, int(sel.sum()), Om0[sel].min(), Om0[sel].max()))
        osc = cls == "oscillatory pattern"
        edges = np.flatnonzero(np.diff(np.r_[0, osc.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            BANDS.append((reg, label, Om0[a:b].min(), Om0[a:b].max(), b - a))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-3, 1); ax.set_ylim(1e-5, 1)
        ax.set_title(f"{TITLES[reg]}: {label}")
        if r_i == 1:
            ax.set_xlabel(r"$\Omega_0$ (ps$^{-1}$)")
        if c_i == 0:
            ax.set_ylabel(r"$|\tilde\Omega|$ (ps$^{-1}$)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT, "step3_lattices.pdf"))

with open(os.path.join(OUT, "step3_lattices.csv"), "w") as fh:
    fh.write("regime,lattice,class,n_points,Om0_min,Om0_max\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.6f},{r[5]:.6f}\n")
for r in rows:
    if r[2] != "stable":
        print(f"regime {r[0]}  {r[1]:22s} {r[2]:20s} {r[3]:4d} points  Om0 in [{r[4]:.4f}, {r[5]:.4f}]")
print("Saved:", os.path.abspath(OUT))

with open(os.path.join(OUT, "step3_bands.csv"), "w") as fh:
    fh.write("regime,lattice,Om0_min,Om0_max,n_points\n")
    for b in BANDS:
        fh.write(f"{b[0]},{b[1]},{b[2]:.6f},{b[3]:.6f},{b[4]}\n")
for b in BANDS:
    print(f"band  regime {b[0]}  {b[1]:22s} Om0 in [{b[2]:.4f}, {b[3]:.4f}]  ({b[4]} points)")
