"""Step 5. Robustness of the network-induced oscillation to positional disorder.

Hybrids sit on an 8 x 8 square lattice (spacing d = 35 nm, periodic box) and
each is displaced by an isotropic Gaussian of standard deviation delta (in units
of d), with a minimum separation of 0.8 d. Regime B, pump Om0 = 0.0094 ps^-1,
where the perfect lattice self-oscillates in antiphase stripes (Step 4).

For every realization we measure, after 60 ns of relaxation, over a 3 ns window:
  A   = mean over hybrids of (temporal std of |Om_t_i|) / (mean |Om_t|)
        (oscillation amplitude; 0 for a stationary state)
  Phi = |mean_i s_i exp(i theta_i)|, s_i = (-1)^(row index along the field),
        theta_i = phase of the dominant oscillation frequency of |Om_t_i|
        (1 = perfect antiphase stripes, ~0 = no stripe order)

Output (in ../results/):
  step5_disorder.csv   one line per realization
  step5_disorder.pdf   A and Phi versus delta
Runtime: roughly 5 minutes.
"""
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hybrid import Params, steady_state, polarization
from lattice import coupling_matrix, lattice_spectrum
from network import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DELTAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
N_REAL = 10
p = Params(q=1.5, orientation="perp", R=18.0, Delta=0.0, EB=-0.03,
           gam12=1/1000, gam23=1/1000, gam13=1/1000)
n, d, DMIN = 8, 35.0, 0.8
N = n * n
c = p.c(d)
_, _, rowsum = lattice_spectrum("square", n)
Geff_lattice = p.G + c * rowsum.mean()
x0 = 0.009                                     # local field of the lattice state
y_lat, _ = steady_state(x0, p)
Om_ext = x0 - Geff_lattice * polarization(y_lat)   # same pump for all realizations
Om0 = abs(Om_ext) / abs(1 + p.eta)
A1, A2 = np.array([n, 0.0]), np.array([0.0, n])
ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
base = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)   # ii: along the field
sign = (-1.0) ** ii.ravel()


def jittered_positions(delta, rng):
    """Displace sites one at a time, redrawing a site until it respects DMIN."""
    pos = base.copy()
    for k in range(N):
        for _ in range(10000):
            trial = base[k] + delta * rng.standard_normal(2)
            dd = pos - trial
            dd -= n * np.round(dd / n)
            r = np.linalg.norm(dd, axis=1)
            r[k] = np.inf
            if r.min() >= DMIN:
                pos[k] = trial
                break
    return pos


def measure(Ot, t):
    mean = Ot.mean()
    A = Ot.std(axis=1).mean() / mean
    s = Ot - Ot.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(s, axis=1)
    kdom = np.argmax(np.abs(spec).sum(axis=0)[1:]) + 1
    theta = np.angle(spec[:, kdom])
    w = np.abs(spec[:, kdom]) > 1e-12
    Phi = np.abs(np.mean(sign[w] * np.exp(1j * theta[w]))) if w.any() else 0.0
    period = (t[-1] - t[0]) / kdom * (len(t) - 1) / len(t) if A > 1e-4 else np.nan
    return A, Phi, period


rows = []
for delta in DELTAS:
    for r in range(N_REAL):
        rng = np.random.default_rng(1000 * r + int(round(100 * delta)))
        pos = jittered_positions(delta, rng)
        L = coupling_matrix(pos, A1, A2)
        L = 0.5 * (L + L.T)
        y0 = np.repeat(y_lat[:, None], N, axis=1)
        y0[:6] += 1e-4 * rng.standard_normal((6, N))
        _, Y, _ = integrate(y0, Om_ext, p, c, L, t_end=60000.0, n_out=2)
        t, _, Ot = integrate(Y[:, :, -1], Om_ext, p, c, L, t_end=3000.0, n_out=601)
        A, Phi, period = measure(Ot, t)
        rows.append((delta, r, A, Phi, period))
        print(f"delta={delta:.2f} realization={r}  A={A:.4f}  Phi={Phi:.3f}  period={period:.0f} ps")

rows = np.array(rows)
with open(os.path.join(OUT, "step5_disorder.csv"), "w") as fh:
    fh.write("delta,realization,A,Phi,period_ps\n")
    for row in rows:
        fh.write(f"{row[0]:.2f},{int(row[1])},{row[2]:.6f},{row[3]:.6f},{row[4]:.2f}\n")

# statistics across disorder strengths
groups_A = [rows[rows[:, 0] == dl, 2] for dl in DELTAS]
groups_P = [rows[rows[:, 0] == dl, 3] for dl in DELTAS]
rho_A, p_A = stats.spearmanr(rows[:, 0], rows[:, 2])
rho_P, p_P = stats.spearmanr(rows[:, 0], rows[:, 3])
kw_A = stats.kruskal(*groups_A)
kw_P = stats.kruskal(*groups_P)
print(f"\nPump Om0 = {Om0:.5f} ps^-1, {N_REAL} realizations per delta")
print(f"A   vs delta: Spearman rho = {rho_A:+.3f} (p = {p_A:.2e}); Kruskal-Wallis H = {kw_A.statistic:.2f} (p = {kw_A.pvalue:.2e})")
print(f"Phi vs delta: Spearman rho = {rho_P:+.3f} (p = {p_P:.2e}); Kruskal-Wallis H = {kw_P.statistic:.2f} (p = {kw_P.pvalue:.2e})")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, groups, lab in [(axes[0], groups_A, "oscillation amplitude $A$"),
                        (axes[1], groups_P, r"stripe order $\Phi$")]:
    ax.boxplot(groups, positions=range(len(DELTAS)), widths=0.5)
    for k, g in enumerate(groups):
        ax.plot(np.full(g.size, k) + 0.08 * rng.standard_normal(g.size), g, ".", color="C0", alpha=0.6)
    ax.set_xticks(range(len(DELTAS)))
    ax.set_xticklabels([f"{dl:.2f}" for dl in DELTAS])
    ax.set_xlabel(r"disorder $\delta$ (units of $d$)")
    ax.set_ylabel(lab)
axes[0].set_title(rf"Spearman $\rho$ = {rho_A:+.2f}, $p$ = {p_A:.1e}", fontsize=9)
axes[1].set_title(rf"Spearman $\rho$ = {rho_P:+.2f}, $p$ = {p_P:.1e}", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step5_disorder.pdf"))
print("Saved:", os.path.abspath(OUT))
