"""Step 3. Hybrids on periodic square and triangular lattices, two regimes.

Regime A (standard CdSe parameters): E_B = 0, dephasing 1/300 ps^-1,
          prolate spheroid, polar axis parallel, R = 13 nm.
Regime B (small biexciton shift, low dephasing): E_B/hbar = -0.03 ps^-1,
          dephasing 1/1000 ps^-1, prolate spheroid, polar axis perpendicular, R = 18 nm.

Homogeneous steady states = single hybrid with feedback G + c*sigma (Prop. 1).
Stability against every lattice mode: Lambda(G + c*ell_k; x) < 0 (Prop. 2).
Dashed: unstable through the uniform mode (fold of the renormalized hybrid).
Red dots: uniform mode stable but a non-uniform mode unstable (patterned states).

Output (in ../results/):
  step3_lattices.pdf
  step3_lattices.csv   pump ranges with pattern-only instability
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hybrid import Params, steady_state, polarization, B_matrix
from lattice import lattice_spectrum

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

N_SIDE = 32                                    # 32 x 32 = 1024 hybrids
SPACINGS = [35.0, 40.0, 50.0]                  # lattice spacing d (nm)
LATTICES = ["square", "triangular"]
REGIMES = {
    "A": dict(q=1.5, orientation="par", R=13.0, Delta=0.0, EB=0.0,
              gam12=1/300, gam23=1/300, gam13=1/300),
    "B": dict(q=1.5, orientation="perp", R=18.0, Delta=0.0, EB=-0.03,
              gam12=1/1000, gam23=1/1000, gam13=1/1000),
}
TITLES = {"A": r"A: $E_B=0$, $\gamma=1/300$ ps$^{-1}$, $R=13$ nm",
          "B": r"B: $E_B/\hbar=-0.03$ ps$^{-1}$, $\gamma=1/1000$ ps$^{-1}$, $R=18$ nm"}
x_grid = np.logspace(-4, 0, 600)
SPECTRA = {k: lattice_spectrum(k, N_SIDE) for k in LATTICES}


def growth(z_values, A, B1, B2):
    M = (A[None] + z_values.real[:, None, None] * B1[None]
         + z_values.imag[:, None, None] * B2[None])
    return np.linalg.eigvals(M).real.max(axis=1)


fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
rows = []
for r_i, (reg, kw) in enumerate(REGIMES.items()):
    p = Params(**kw)
    pre = []
    for x in x_grid:                            # dot steady state depends only on x
        y, A = steady_state(x, p)
        pre.append((polarization(y), A, B_matrix(1.0 + 0j, y, x, p), B_matrix(1j, y, x, p)))
    Om0_iso = np.array([abs(x - p.G * F) for x, (F, *_ ) in zip(x_grid, pre)]) / abs(1 + p.eta)
    for c_i, kind in enumerate(LATTICES):
        ax = axes[r_i, c_i]
        L, ell, rowsum = SPECTRA[kind]
        sigma = rowsum.mean()
        ell_u = np.unique(np.round(ell, 6))
        ell_other = ell_u[np.abs(ell_u - sigma) > 1e-3]
        ax.plot(Om0_iso, x_grid, color="0.6", lw=1, label="isolated hybrid")
        for d, col in zip(SPACINGS, ["C0", "C1", "C2"]):
            c = p.c(d)
            Geff = p.G + c * sigma
            Om0 = np.empty_like(x_grid); lam_u = np.empty_like(x_grid); lam_p = np.empty_like(x_grid)
            for n, (x, (F, A, B1, B2)) in enumerate(zip(x_grid, pre)):
                Om0[n] = abs(x - Geff * F) / abs(1 + p.eta)
                lam_u[n] = growth(np.array([Geff]), A, B1, B2)[0]
                lam_p[n] = growth(p.G + c * ell_other, A, B1, B2).max()
            stable = (lam_u <= 1e-9) & (lam_p <= 1e-9)
            uniform = lam_u > 1e-9
            pattern = (lam_p > 1e-9) & ~uniform
            ax.plot(np.where(stable, Om0, np.nan), x_grid, "-", color=col, label=f"d = {d:.0f} nm")
            ax.plot(np.where(uniform, Om0, np.nan), x_grid, "--", color=col, lw=1)
            ax.plot(np.where(pattern, Om0, np.nan), x_grid, "o", color="red", ms=3, mec=col, mew=0.8)
            if pattern.any():
                rows.append((reg, kind, d, sigma, ell.min(), ell.max(), int(pattern.sum()),
                             Om0[pattern].min(), Om0[pattern].max()))
            else:
                rows.append((reg, kind, d, sigma, ell.min(), ell.max(), 0, np.nan, np.nan))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{TITLES[reg]}\n{kind} lattice", fontsize=9)
        if r_i == 1:
            ax.set_xlabel(r"$\Omega_0$ (ps$^{-1}$)")
        if c_i == 0:
            ax.set_ylabel(r"$|\tilde\Omega|$ (ps$^{-1}$)")
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.text(0.5, 0.005, "solid: stable;  dashed: unstable (uniform mode);  "
         "red dots: unstable to non-uniform modes only", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(os.path.join(OUT, "step3_lattices.pdf"))

with open(os.path.join(OUT, "step3_lattices.csv"), "w") as fh:
    fh.write("regime,lattice,d_nm,sigma,ell_min,ell_max,n_pattern_points,pattern_Om0_min,pattern_Om0_max\n")
    for r in rows:
        fh.write(",".join(str(v) if isinstance(v, (str, int)) else f"{v:.6g}" for v in r) + "\n")
for r in rows:
    print(f"regime {r[0]}  {r[1]:10s} d={r[2]:4.0f}  pattern points={r[6]:3d}  "
          f"Om0 in [{r[7]:.4f}, {r[8]:.4f}]")
print("Saved:", os.path.abspath(OUT))
