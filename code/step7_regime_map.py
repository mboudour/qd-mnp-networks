"""Step 7. Regime map in the (R, Om0) plane, exact quasi-static coupling.

Regime B dots, prolate nanospheroids (q = 3/2, axis parallel), 8 x 8 square lattice
(periodic), spacing d = 35 nm, R from 12.5 to 17.5 nm (R <= d/2).

At each (R, Om0) all uniform steady states are found on the uniform branch (Prop. 1)
and classified by linear stability (Prop. 2):
  S stable; O uniform mode stable, non-uniform mode unstable with complex eigenvalue;
  P same with real eigenvalue; U uniform mode unstable.
Regime of the point:
  stationary            exactly one stable uniform state
  bistable              two or more stable uniform states
  oscillation           no stable uniform state, at least one O state
  oscillation + stable  a stable uniform state coexists with an O state
  other                 anything else (only P or U states)
The bare-dot lattice is shown as a separate column.

Output (in ../results/):
  step7_regime_map.pdf
  step7_regime_map.csv
Runtime: about 1-2 minutes.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from hybrid import Params, steady_state, polarization, B_matrix
from coupling import hybrid_coupling, bare_coupling, mode_values

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/1000, gam13=1/1000)
n, d = 8, 35.0
R_VALUES = np.linspace(12.5, 17.5, 21)
OM0 = np.logspace(-3, -1, 161)
x_grid = np.logspace(-5, 0.3, 1000)
ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
DOTS = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
BOX = d * n * np.eye(2)

pd = Params(**DOT)
F_all, PRE = [], []
for x in x_grid:
    y, A = steady_state(x, pd)
    F_all.append(polarization(y))
    PRE.append((A, B_matrix(1.0 + 0j, y, x, pd), B_matrix(1j, y, x, pd)))
F_all = np.array(F_all)


def leading(z, A, B1, B2):
    M = A[None] + z.real[:, None, None] * B1[None] + z.imag[:, None, None] * B2[None]
    ev = np.linalg.eigvals(M)
    k = np.argmax(ev.real, axis=1)
    return ev[np.arange(len(z)), k]


def branch(e, M):
    mu, V, _ = mode_values(M)
    k0 = np.argmax(np.abs(V.sum(axis=0)))
    mu0 = mu[k0]
    other = np.delete(mu, k0)
    other = np.unique(np.round(other.real, 9) + 1j * np.round(other.imag, 9))
    Om0 = np.abs(x_grid - mu0 * F_all) / abs(e[0])
    cls = np.empty(x_grid.size, dtype="<U1")
    for m, (A, B1, B2) in enumerate(PRE):
        if leading(np.array([mu0]), A, B1, B2)[0].real > 1e-9:
            cls[m] = "U"; continue
        ep = leading(other, A, B1, B2)
        ep = ep[np.argmax(ep.real)]
        cls[m] = "S" if ep.real <= 1e-9 else ("O" if abs(ep.imag) > 1e-6 else "P")
    return Om0, cls


def regimes(Om0_branch, cls):
    lg = np.log10(Om0_branch)
    out = np.empty(OM0.size, dtype=int)
    for j, w in enumerate(np.log10(OM0)):
        s = lg - w
        idx = np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]
        states = [cls[k] if abs(s[k]) < abs(s[k + 1]) else cls[k + 1] for k in idx]
        nS, nO = states.count("S"), states.count("O")
        out[j] = 3 if (nO and nS) else 2 if nO else 1 if nS >= 2 else 0 if nS == 1 else 4
    return out


NAMES = ["stationary", "bistable", "oscillation", "oscillation + stable", "other"]
COLS = ["#f0f0f0", "#9ecae1", "#d6604d", "#f4a582", "#bdbdbd"]
grid = np.empty((OM0.size, R_VALUES.size), dtype=int)
for i, R in enumerate(R_VALUES):
    e, M, _ = hybrid_coupling(DOTS, Params(q=1.5, orientation="par", R=R, **DOT), BOX)
    grid[:, i] = regimes(*branch(e, M))
bare = regimes(*branch(*bare_coupling(DOTS, pd, BOX)[:2]))

with open(os.path.join(OUT, "step7_regime_map.csv"), "w") as fh:
    fh.write("R_nm,Om0,regime\n")
    for i, R in enumerate(R_VALUES):
        for j, w in enumerate(OM0):
            fh.write(f"{R:.3f},{w:.6g},{NAMES[grid[j, i]]}\n")
    for j, w in enumerate(OM0):
        fh.write(f"bare,{w:.6g},{NAMES[bare[j]]}\n")

edges_Om = np.sqrt(np.append(OM0, OM0[-1] ** 2 / OM0[-2]) * np.append(OM0[0] ** 2 / OM0[1], OM0))
dR = R_VALUES[1] - R_VALUES[0]
cmap, norm = ListedColormap(COLS), BoundaryNorm(np.arange(-0.5, 5.5), 5)
fig, (ax, axb) = plt.subplots(1, 2, figsize=(8, 4.5), sharey=True, gridspec_kw={"width_ratios": [10, 1]})
ax.pcolormesh(np.append(R_VALUES - dR / 2, R_VALUES[-1] + dR / 2), edges_Om, grid,
              cmap=cmap, norm=norm, shading="flat", edgecolors="face", linewidth=0, rasterized=True)
ax.set_yscale("log")
ax.set_xlabel("dot-nanoparticle distance $R$ (nm)")
ax.set_ylabel(r"pump Rabi frequency $\Omega_0$ (ps$^{-1}$)")
ax.set_title(f"prolate nanospheroid, axis parallel; square lattice, $d$ = {d:.0f} nm", fontsize=9)
axb.pcolormesh([0, 1], edges_Om, bare[:, None], cmap=cmap, norm=norm, shading="flat", edgecolors="face", linewidth=0, rasterized=True)
axb.set_xticks([0.5]); axb.set_xticklabels(["bare\ndots"], fontsize=8)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLS], NAMES, loc="lower center", ncol=5, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "step7_regime_map.pdf"))

for code, name in enumerate(NAMES):
    print(f"{name:22s} {100 * (grid == code).mean():5.1f}% of the map;  bare dots: {100 * (bare == code).mean():5.1f}%")
osc = (grid == 2) | (grid == 3)
for i in range(0, R_VALUES.size, 4):
    col = osc[:, i]
    rng = f"[{OM0[col].min():.4f}, {OM0[col].max():.4f}]" if col.any() else "none"
    bis = (grid[:, i] == 1)
    brng = f"[{OM0[bis].min():.4f}, {OM0[bis].max():.4f}]" if bis.any() else "none"
    print(f"R = {R_VALUES[i]:5.2f} nm  oscillation: {rng:18s}  bistable: {brng}")
bo = (bare == 2) | (bare == 3)
print(f"bare dots     oscillation: [{OM0[bo].min():.4f}, {OM0[bo].max():.4f}]")
print("Saved:", os.path.abspath(OUT))
