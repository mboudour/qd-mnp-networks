"""Step 6. Nanoparticle shape, orientation and distance: control of the collective
oscillation relative to a lattice of bare dots (exact quasi-static coupling).

Regime B dots, 16 x 16 square lattice (periodic), spacing d = 35 nm.
Configurations: prolate (q = 3/2) axis parallel / perpendicular to the field,
oblate (q = 1/4) axis parallel; R from 12.5 to 17.5 nm (R <= d/2, since a lattice
with R is equivalent to one with d - R).

Along the uniform branch, states whose uniform mode is stable but which are
unstable to a non-uniform mode with complex eigenvalue (collective oscillation) are
collected; the window extent is the length in log10(Om0) they cover. Also reported:
whether the uniform branch is bistable (S-shaped).

Output (in ../results/):
  step6_shape.pdf
  step6_shape.csv
Runtime: about 2 minutes.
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

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000)
CONFIGS = [("prolate, parallel", 1.5, "par", "o"),
           ("prolate, perpendicular", 1.5, "perp", "s"),
           ("oblate, parallel", 0.25, "par", "^")]
R_VALUES = [12.5, 13.0, 14.0, 15.0, 16.0, 17.5]
N_SIDE, d = 16, 35.0
ii, jj = np.meshgrid(np.arange(N_SIDE), np.arange(N_SIDE), indexing="ij")
DOTS = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
BOX = d * N_SIDE * np.eye(2)
x_grid = np.logspace(-5, 0, 700)

pd = Params(**DOT)
PRE = []
for x in x_grid:
    y, A = steady_state(x, pd)
    PRE.append((polarization(y), A, B_matrix(1.0 + 0j, y, x, pd), B_matrix(1j, y, x, pd)))


def leading(z, A, B1, B2):
    M = A[None] + z.real[:, None, None] * B1[None] + z.imag[:, None, None] * B2[None]
    ev = np.linalg.eigvals(M)
    k = np.argmax(ev.real, axis=1)
    return ev[np.arange(len(z)), k]


def analyse(e, M):
    mu, V, _ = mode_values(M)
    k0 = np.argmax(np.abs(V.sum(axis=0)))
    mu0, other = mu[k0], np.delete(mu, k0)
    Om0 = np.empty_like(x_grid)
    osc = np.zeros(x_grid.size, bool)
    for m, (x, (F, A, B1, B2)) in enumerate(zip(x_grid, PRE)):
        Om0[m] = abs(x - mu0 * F) / abs(e[0])
        if leading(np.array([mu0]), A, B1, B2)[0].real > 1e-9:
            continue
        ep = leading(other, A, B1, B2)
        ep = ep[np.argmax(ep.real)]
        osc[m] = ep.real > 1e-9 and abs(ep.imag) > 1e-6
    lg = np.log10(Om0)
    extent = np.abs(np.diff(lg))[osc[1:] & osc[:-1]].sum()
    bistable = bool(np.any(np.diff(Om0) < 0))
    lo, hi = (Om0[osc].min(), Om0[osc].max()) if osc.any() else (np.nan, np.nan)
    return extent, lo, hi, bistable


ext0, lo0, hi0, bi0 = analyse(*bare_coupling(DOTS, pd, BOX)[:2])
print(f"bare dots: oscillation window Om0 in [{lo0:.4f}, {hi0:.4f}], log-extent {ext0:.3f}, bistable: {bi0}")
rows = [("bare dots", np.nan, ext0, 1.0, lo0, hi0, bi0)]
ratios = {}
for label, q, orient, mk in CONFIGS:
    ratios[label] = []
    for R in R_VALUES:
        p = Params(q=q, orientation=orient, R=R, **DOT)
        e, M, _ = hybrid_coupling(DOTS, p, BOX)
        ext, lo, hi, bi = analyse(e, M)
        ratios[label].append(ext / ext0)
        rows.append((label, R, ext, ext / ext0, lo, hi, bi))
        print(f"{label:28s} R={R:5.1f}  window [{lo:.4f}, {hi:.4f}]  {100 * ext / ext0:5.0f}% of bare dots"
              f"  bistable: {bi}")

with open(os.path.join(OUT, "step6_shape.csv"), "w") as fh:
    fh.write("configuration,R_nm,log_extent,ratio_to_bare,Om0_min,Om0_max,bistable\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.4f},{r[4]:.6f},{r[5]:.6f},{r[6]}\n")

fig, ax = plt.subplots(figsize=(3.4, 2.9))
for label, q, orient, mk in CONFIGS:
    ax.plot(R_VALUES, ratios[label], mk + "-", label=label)
ax.axhline(1.0, color="k", ls="--", lw=1, label="bare dots")
ax.set_xlabel("dot-nanoparticle distance $R$ (nm)")
ax.set_ylabel("oscillation window / bare-dot window")
ax.set_ylim(-0.04, 1.42)
ax.legend(ncol=2, loc="upper center", columnspacing=0.8, handletextpad=0.4, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step6_shape.pdf"))
print("Saved:", os.path.abspath(OUT))
