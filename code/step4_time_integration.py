"""Step 4. Direct time integration on an 8 x 8 square lattice (regime B, d = 35 nm),
exact quasi-static coupling.

Three lattices at the same pump Om0 = 0.0098 ps^-1: bare dots, prolate hybrids
(axis parallel) at R = 17.5 nm and at R = 13 nm. Each starts at its uniform state on
the upper branch plus a small random perturbation, relaxes for 60 ns, and is then
recorded for 3 ns. Linear stability (Step 3) predicts antiphase stripe oscillations
for the bare dots and R = 17.5 nm, and a stationary state for R = 13 nm.

Output (in ../results/):
  step4_time_integration.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from hybrid import Params, steady_state, polarization, B_matrix
from coupling import hybrid_coupling, bare_coupling, mode_values
from network import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000)
OM0 = 0.0098
n, d = 8, 35.0
ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
DOTS = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)   # ii: along the field
BOX = d * n * np.eye(2)
pd = Params(**DOT)
CASES = [("bare dots", bare_coupling(DOTS, pd, BOX)),
         ("hybrids, R = 17.5 nm", hybrid_coupling(DOTS, Params(q=1.5, orientation="par", R=17.5, **DOT), BOX)),
         ("hybrids, R = 13 nm", hybrid_coupling(DOTS, Params(q=1.5, orientation="par", R=13.0, **DOT), BOX))]
x_grid = np.logspace(-5, 0, 4000)
F_grid = np.array([polarization(steady_state(x, pd)[0]) for x in x_grid])
rng = np.random.default_rng(1)


def leading_mode(x, mu):
    y, A = steady_state(x, pd)
    B1, B2 = B_matrix(1.0 + 0j, y, x, pd), B_matrix(1j, y, x, pd)
    best = None
    for z in mu:
        ev = np.linalg.eigvals(A + z.real * B1 + z.imag * B2)
        e_ = ev[np.argmax(ev.real)]
        if best is None or e_.real > best.real:
            best = e_
    return best


fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
axes = axes.ravel()
for k, (name, (e, M, _)) in enumerate(CASES):
    mu, V, _ = mode_values(M)
    mu0 = mu[np.argmax(np.abs(V.sum(axis=0)))]
    Om0_branch = np.abs(x_grid - mu0 * F_grid) / abs(e[0])
    s = Om0_branch - OM0
    roots = np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]
    x0 = x_grid[roots[-1]]                                   # upper-branch uniform state
    lead = leading_mode(x0, mu)
    y_u, _ = steady_state(x0, pd)
    y0 = np.repeat(y_u[:, None], n * n, axis=1)
    y0[:6] += 1e-4 * rng.standard_normal((6, n * n))
    _, Y, _ = integrate(y0, OM0, e, M, pd, t_end=60000.0, n_out=2)
    t, _, Ot = integrate(Y[:, :, -1], OM0, e, M, pd, t_end=3000.0, n_out=601)
    Ot = Ot.reshape(n, n, -1)
    A_osc = Ot.std(axis=2).mean() / Ot.mean()
    sig = Ot[0, 0] - Ot[0, 0].mean()
    zc = np.where(np.diff(np.sign(sig)) > 0)[0]
    period = np.diff(t[zc]).mean() if (len(zc) > 1 and np.ptp(sig) > 1e-6) else np.nan
    pred = 2 * np.pi / abs(lead.imag) if lead.real > 1e-9 and abs(lead.imag) > 1e-9 else np.nan
    print(f"{name:22s} upper-branch |Om_t| = {x0:.5f}; leading eigenvalue {lead:.5f}; "
          f"amplitude A = {A_osc:.4f}; period predicted {pred:.0f} ps, measured {period:.0f} ps")
    ax = axes[k]
    ax.plot(t, Ot[0, 0] * 1e3, label="row 1")
    ax.plot(t, Ot[1, 0] * 1e3, ":", label="row 2")
    ax.ticklabel_format(axis="y", useOffset=False)
    if np.ptp(Ot[:2, 0]) < 1e-6 * Ot.mean():
        m = Ot.mean() * 1e3
        ax.set_ylim(0.9 * m, 1.1 * m)
    ax.set_xlabel("time after 60 ns (ps)")
    ax.set_ylabel(r"$|\tilde\Omega_i|$ ($10^{-3}$ ps$^{-1}$)")
    ax.set_title(name)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.2 * (hi - lo))
    ax.legend(loc="upper right", ncol=2, frameon=False)
    if k == 0:
        kmax = np.argmax(Ot.std(axis=(0, 1)))
        im = axes[3].imshow(Ot[..., kmax] * 1e3, cmap="viridis", origin="lower")
        axes[3].set_title("bare dots: snapshot of $|\\tilde\\Omega_i|$")
        axes[3].set_xlabel("position across the field")
        axes[3].set_ylabel("position along the field")
        fig.colorbar(im, ax=axes[3], label=r"$10^{-3}$ ps$^{-1}$")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step4_time_integration.pdf"))
print("Saved:", os.path.abspath(OUT))
