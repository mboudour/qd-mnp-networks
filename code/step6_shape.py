"""Step 6. Plasmonic control of the collective oscillation: nanoparticle shape,
orientation and distance versus a lattice of bare quantum dots.

Regime B dot parameters (E_B/hbar = -0.03 ps^-1, dephasing 1/1000 ps^-1),
8 x 8 square lattice (periodic), spacing d = 35 nm.
Bare-dot lattice: G = 0, eta = 0, c = kappa (dot-dot coupling only).
Hybrids: prolate (q = 3/2) axis parallel / perpendicular, oblate (q = 1/4) parallel,
at dot-nanoparticle distances R = 13, 15, 18, 22 nm.

Part 1 (linear stability, Props. 1-2): along the uniform branch, the pump range in
which the uniform state is stable for the uniform mode but unstable to a non-uniform
mode with complex eigenvalue (collective oscillation). Its extent is measured as the
total length in log10(Om0) covered by such states.

Part 2 (time integration): from the ground state, at fixed pumps, bare dots versus
prolate-parallel hybrids at R = 13 nm (strong self-action) and R = 22 nm (antenna
enhancement of the dot-dot coupling); reports whether the lattice oscillates.

Output (in ../results/):
  step6_shape.pdf
  step6_shape.csv
Runtime: about 1 minute.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hybrid import Params, steady_state, polarization, B_matrix
from lattice import lattice_spectrum
from network import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/1000, gam13=1/1000)
CONFIGS = [("prolate, axis parallel", 1.5, "par", "o"),
           ("prolate, axis perpendicular", 1.5, "perp", "s"),
           ("oblate, axis parallel", 0.25, "par", "^")]
DISTANCES = [13.0, 15.0, 18.0, 22.0]
n, d = 8, 35.0
L, ell, rowsum = lattice_spectrum("square", n)
sigma = rowsum.mean()
ell_u = np.unique(np.round(ell, 6))
ell_other = ell_u[np.abs(ell_u - sigma) > 1e-3]
x_grid = np.logspace(-4, 0, 800)

p_dot = Params(**DOT)
pre = []
for x in x_grid:                                   # dot response, independent of the MNP
    y, A = steady_state(x, p_dot)
    pre.append((polarization(y), A, B_matrix(1.0 + 0j, y, x, p_dot), B_matrix(1j, y, x, p_dot)))


def leading(z_values, A, B1, B2):
    M = A[None] + z_values.real[:, None, None] * B1[None] + z_values.imag[:, None, None] * B2[None]
    ev = np.linalg.eigvals(M)
    k = np.argmax(ev.real, axis=1)
    return ev[np.arange(len(z_values)), k]


def oscillation_window(G, eta, c):
    """Om0 values of uniform states that are unstable only to oscillatory patterns,
    and the log10-length they cover along the branch."""
    Geff = G + c * sigma
    Om0, osc = np.empty_like(x_grid), np.zeros(x_grid.size, bool)
    for m, (x, (F, A, B1, B2)) in enumerate(zip(x_grid, pre)):
        Om0[m] = abs(x - Geff * F) / abs(1 + eta)
        if leading(np.array([Geff]), A, B1, B2)[0].real > 1e-9:
            continue
        ep = leading(G + c * ell_other, A, B1, B2)
        ep = ep[np.argmax(ep.real)]
        osc[m] = ep.real > 1e-9 and abs(ep.imag) > 1e-6
    lg = np.log10(Om0)
    seg = osc[1:] & osc[:-1]
    extent = np.abs(np.diff(lg))[seg].sum()
    lo, hi = (Om0[osc].min(), Om0[osc].max()) if osc.any() else (np.nan, np.nan)
    return extent, lo, hi


# ---------------- Part 1: linear stability
rows = []
ext0, lo0, hi0 = oscillation_window(0j, 0j, p_dot.kappa(d) + 0j)
rows.append(("bare dots", np.nan, 0.0, 0.0, ext0, lo0, hi0))
print(f"bare dots: oscillation window Om0 in [{lo0:.4f}, {hi0:.4f}], log-extent {ext0:.3f}")
results = {}
for label, q, orient, mk in CONFIGS:
    results[label] = []
    for R in DISTANCES:
        p = Params(q=q, orientation=orient, R=R, **DOT)
        ext, lo, hi = oscillation_window(p.G, p.eta, p.c(d))
        results[label].append(ext)
        rows.append((label, R, p.G.real, p.G.imag, ext, lo, hi))
        print(f"{label:28s} R={R:4.0f}  |G|={abs(p.G):.4f}  window [{lo:.4f}, {hi:.4f}]  "
              f"log-extent {ext:.3f}  ({100 * ext / ext0:.0f}% of bare dots)")

with open(os.path.join(OUT, "step6_shape.csv"), "w") as fh:
    fh.write("configuration,R_nm,ReG,ImG,log_extent,Om0_min,Om0_max\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.6f},{r[4]:.6f},{r[5]:.6f},{r[6]:.6f}\n")

# ---------------- Part 2: time integration, bare dots vs strongest hybrid
PUMPS = [0.004, 0.010, 0.020]
p_near = Params(q=1.5, orientation="par", R=13.0, **DOT)
p_far = Params(q=1.5, orientation="par", R=22.0, **DOT)
cases = [("bare dots", 0j, 0j, p_dot.kappa(d) + 0j),
         ("prolate parallel, R = 13 nm", p_near.G, p_near.eta, p_near.c(d)),
         ("prolate parallel, R = 22 nm", p_far.G, p_far.eta, p_far.c(d))]
N = n * n
y_ground = np.zeros((8, N)); y_ground[6] = 1.0
rng = np.random.default_rng(7)
y_ground[:6] += 1e-5 * rng.standard_normal((6, N))
traces = {}
for name, G, eta, c in cases:
    pp = Params(**DOT); pp.G, pp.eta = G, eta
    for Om0 in PUMPS:
        Om_ext = Om0 * (1 + eta)
        _, Y, _ = integrate(y_ground, Om_ext, pp, c, L, t_end=60000.0, n_out=2)
        t, _, Ot = integrate(Y[:, :, -1], Om_ext, pp, c, L, t_end=3000.0, n_out=601)
        A_osc = Ot.std(axis=1).mean() / Ot.mean()
        traces[(name, Om0)] = (t, Ot[0], Ot[n])     # one hybrid in row 1 and row 2
        print(f"time integration  {name:28s} Om0={Om0:.3f}  oscillation amplitude A={A_osc:.4f}")

# ---------------- figure
fig = plt.figure(figsize=(17, 4))
ax0 = fig.add_subplot(1, 4, 1)
for label, q, orient, mk in CONFIGS:
    ax0.plot(DISTANCES, np.array(results[label]) / ext0, mk + "-", label=label)
ax0.axhline(1.0, color="k", ls="--", lw=1, label="bare dots")
ax0.set_xlabel("dot-nanoparticle distance $R$ (nm)")
ax0.set_ylabel("oscillation window / bare-dot window")
ax0.set_title("extent of the collective-oscillation window", fontsize=9)
ax0.legend(fontsize=7)
for k, (name, *_ ) in enumerate(cases):
    ax = fig.add_subplot(1, 4, 2 + k)
    for Om0, col in zip(PUMPS, ["C0", "C1", "C2"]):
        t, r1, r2 = traces[(name, Om0)]
        ax.plot(t, r1 * 1e3, color=col, lw=1, label=rf"$\Omega_0$ = {Om0}")
        ax.plot(t, r2 * 1e3, color=col, lw=1, ls=":")
    ax.set_xlabel("time after 60 ns (ps)")
    ax.set_ylabel(r"$|\tilde\Omega_i|$ ($10^{-3}$ ps$^{-1}$)")
    ax.set_title(f"{name}: rows 1 (solid) and 2 (dotted)", fontsize=9)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step6_shape.pdf"))
print("Saved:", os.path.abspath(OUT))
