"""Step 4. Direct time integration on an 8 x 8 square lattice (regime B, d = 35 nm).

Checks the linear prediction of Step 3: at a pump where the uniform state is
stable for the uniform mode but unstable for the striped mode (ell_min), the
lattice should leave the uniform state. A control pump on the upper branch,
where all modes are stable, should stay uniform.

Output (in ../results/):
  step4_time_integration.pdf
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

p = Params(q=1.5, orientation="perp", R=18.0, Delta=0.0, EB=-0.03,
           gam12=1/1000, gam23=1/1000, gam13=1/1000)
n, d = 8, 35.0
L, ell, rowsum = lattice_spectrum("square", n)
N = n * n
c = p.c(d)
Geff = p.G + c * rowsum.mean()
rng = np.random.default_rng(1)

# linear prediction for the most unstable mode
w, V = np.linalg.eigh(0.5 * (L + L.T))


def most_unstable(x):
    y, A = steady_state(x, p)
    B1, B2 = B_matrix(1.0 + 0j, y, x, p), B_matrix(1j, y, x, p)
    best = (None, -np.inf)
    for k, l in enumerate(w):
        z = p.G + c * l
        ev = np.linalg.eigvals(A + z.real * B1 + z.imag * B2)
        e = ev[np.argmax(ev.real)]
        if e.real > best[1].real if best[0] is not None else True:
            best = (k, e)
    return best


def run(x, t_relax, t_window):
    """Start at the uniform steady state with local field x, plus a small
    random perturbation; relax for t_relax, then record a window t_window."""
    y, _ = steady_state(x, p)
    Om_ext = x - Geff * polarization(y)
    y0 = np.repeat(y[:, None], N, axis=1)
    y0[:6] += 1e-4 * rng.standard_normal((6, N))
    _, Y, _ = integrate(y0, Om_ext, p, c, L, t_end=t_relax, n_out=2)
    t, _, Ot = integrate(Y[:, :, -1], Om_ext, p, c, L, t_end=t_window, n_out=601)
    return Om_ext, t, Ot.reshape(n, n, -1)        # first index: rows along the field


fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for label, x, ax in [("pattern-unstable pump", 0.009, axes[0]), ("control pump", 0.05, axes[2])]:
    k, e = most_unstable(x)
    Om_ext, t, Ot = run(x, t_relax=60000.0, t_window=3000.0)
    Om0 = abs(Om_ext) / abs(1 + p.eta)
    ax.plot(t, Ot[0, 0] * 1e3, label="row 1")
    ax.plot(t, Ot[1, 0] * 1e3, label="row 2")
    ax.set_xlabel("time after 60 ns (ps)")
    ax.set_ylabel(r"$|\tilde\Omega_i|$ ($10^{-3}$ ps$^{-1}$)")
    ax.set_title(rf"{label}, $\Omega_0$ = {Om0:.4f} ps$^{{-1}}$", fontsize=9)
    ax.legend(fontsize=8)
    ax.ticklabel_format(axis='y', useOffset=False)
    if np.ptp(Ot[:2, 0]) < 1e-6 * Ot.mean():
        m = Ot.mean() * 1e3
        ax.set_ylim(0.9 * m, 1.1 * m)
    s = Ot[0, 0] - Ot[0, 0].mean()
    zc = np.where(np.diff(np.sign(s)) > 0)[0]
    period = np.diff(t[zc]).mean() if (len(zc) > 1 and np.ptp(s) > 1e-6) else np.nan
    pred = 2 * np.pi / abs(e.imag) if e.real > 0 and e.imag != 0 else np.nan
    print(f"{label}: Om0={Om0:.5f}  most unstable ell={w[k]:.3f}  eigenvalue={e:.5f}")
    print(f"   predicted period {pred:.1f} ps, measured period {period:.1f} ps, "
          f"spread across hybrids at end {Ot[..., -1].std():.2e}")
    if label.startswith("pattern"):
        kmax = np.argmax(Ot.std(axis=(0, 1)))
        im = axes[1].imshow(Ot[..., kmax] * 1e3, cmap="viridis", origin="lower")
        axes[1].set_title("snapshot of $|\\tilde\\Omega_i|$ (rows along the field)", fontsize=9)
        axes[1].set_xlabel("position across the field"); axes[1].set_ylabel("position along the field")
        fig.colorbar(im, ax=axes[1], label=r"$10^{-3}$ ps$^{-1}$")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step4_time_integration.pdf"))
print("Saved:", os.path.abspath(OUT))
