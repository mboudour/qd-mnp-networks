"""Step 5. Positional disorder, exact quasi-static coupling.

8 x 8 square lattice, spacing d = 35 nm, periodic box, regime B, Om0 = 0.0098 ps^-1.
Each hybrid (dot + its nanoparticle, prolate, axis parallel) is displaced as a whole by
an isotropic Gaussian of standard deviation delta (units of d), redrawn until every
dot is at least 0.8 d from other dots and 12.5 nm from other hybrids' nanoparticles.
Two lattices: R = 17.5 nm (oscillating when ordered) and R = 13 nm (suppressed).

Per realization, after 60 ns of relaxation, over a 3 ns window:
  A   = mean over hybrids of (temporal std of |Om_t_i|) / (mean |Om_t|)
  Phi = |mean_i s_i exp(i theta_i)|, s_i = (-1)^(row index along the field),
        theta_i = phase of the dominant frequency of |Om_t_i| (1 = perfect antiphase stripes)
Statistics: Spearman correlation and Kruskal-Wallis test of A and Phi across delta.

Output (in ../results/):
  step5_disorder.csv
  step5_disorder.pdf
Runtime: about 6 minutes.
"""
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from hybrid import Params, steady_state, polarization
from coupling import hybrid_coupling, mode_values
from network import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000)
OM0 = 0.0098
DELTAS = [0.0, 0.1, 0.2, 0.3]
N_REAL = 10
R_VALUES = [17.5, 13.0]
n, d, DMIN_DOT, DMIN_MNP = 8, 35.0, 0.8, 12.5
N = n * n
BOX = d * n * np.eye(2)
ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
BASE = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
SIGN = (-1.0) ** ii.ravel()
pd = Params(**DOT)
x_grid = np.logspace(-5, 0, 4000)
F_grid = np.array([polarization(steady_state(x, pd)[0]) for x in x_grid])


def wrap(v):
    return v - d * n * np.round(v / (d * n))


def jittered(delta, R, rng):
    pos = BASE.copy()
    for k in range(N):
        for _ in range(10000):
            trial = BASE[k] + delta * d * rng.standard_normal(2)
            dd = np.linalg.norm(wrap(pos - trial), axis=1); dd[k] = np.inf
            dm1 = np.linalg.norm(wrap(pos + [R, 0] - trial), axis=1); dm1[k] = np.inf
            dm2 = np.linalg.norm(wrap(pos - (trial + [R, 0])), axis=1); dm2[k] = np.inf
            if dd.min() >= DMIN_DOT * d and dm1.min() >= DMIN_MNP and dm2.min() >= DMIN_MNP:
                pos[k] = trial
                break
    return pos


def measure(Ot, t):
    A = Ot.std(axis=1).mean() / Ot.mean()
    if A < 1e-6:          # stationary state: residual is integration noise
        A = 0.0
    s = Ot - Ot.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(s, axis=1)
    kdom = np.argmax(np.abs(spec).sum(axis=0)[1:]) + 1
    w = np.abs(spec[:, kdom]) > 1e-12
    Phi = np.abs(np.mean(SIGN[w] * np.exp(1j * np.angle(spec[w, kdom])))) if (w.any() and A > 1e-4) else 0.0
    return A, Phi


rows = []
for R in R_VALUES:
    p = Params(q=1.5, orientation="par", R=R, **DOT)
    e, M, _ = hybrid_coupling(BASE, p, BOX)                    # ordered lattice
    mu, V, _ = mode_values(M)
    mu0 = mu[np.argmax(np.abs(V.sum(axis=0)))]
    s = np.abs(x_grid - mu0 * F_grid) / abs(e[0]) - OM0
    x0 = x_grid[np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0][-1]]   # upper branch
    y_u, _ = steady_state(x0, pd)
    for delta in DELTAS:
        for r in range(N_REAL):
            rng = np.random.default_rng(10000 * r + int(round(100 * delta)) + int(10 * R))
            dots = jittered(delta, R, rng)
            e, M, _ = hybrid_coupling(dots, p, BOX)
            y0 = np.repeat(y_u[:, None], N, axis=1)
            y0[:6] += 1e-4 * rng.standard_normal((6, N))
            _, Y, _ = integrate(y0, OM0, e, M, pd, t_end=60000.0, n_out=2)
            t, _, Ot = integrate(Y[:, :, -1], OM0, e, M, pd, t_end=3000.0, n_out=601)
            A, Phi = measure(Ot, t)
            rows.append((R, delta, r, A, Phi))
            print(f"R={R:4.1f}  delta={delta:.2f}  realization={r}  A={A:.4f}  Phi={Phi:.3f}")

rows = np.array(rows)
with open(os.path.join(OUT, "step5_disorder.csv"), "w") as fh:
    fh.write("R_nm,delta,realization,A,Phi\n")
    for row in rows:
        fh.write(f"{row[0]:.1f},{row[1]:.2f},{int(row[2])},{row[3]:.6f},{row[4]:.6f}\n")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
for R, ax_A in zip(R_VALUES, axes[:2]):
    sub = rows[rows[:, 0] == R]
    gA = [sub[sub[:, 1] == dl, 3] for dl in DELTAS]
    rho, pv = stats.spearmanr(sub[:, 1], sub[:, 3])
    kw = stats.kruskal(*gA) if np.ptp(sub[:, 3]) > 0 else None
    print(f"\nR = {R} nm: A vs delta Spearman rho = {rho:+.3f} (p = {pv:.2e})"
          + (f"; Kruskal-Wallis H = {kw.statistic:.2f} (p = {kw.pvalue:.2e})" if kw else ""))
    for dl, g in zip(DELTAS, gA):
        print(f"   delta={dl:.2f}: A mean {g.mean():.4f}, sd {g.std():.4f}, oscillating in {np.sum(g > 1e-3)}/{g.size}")
    ax_A.boxplot(gA, positions=range(len(DELTAS)), widths=0.5, flierprops=dict(markersize=3))
    ax_A.set_xticks(range(len(DELTAS))); ax_A.set_xticklabels([f"{dl:.1f}" for dl in DELTAS])
    ax_A.set_xlabel(r"disorder $\delta$ (units of $d$)"); ax_A.set_ylabel("oscillation amplitude $A$")
    ax_A.set_title(rf"$R$ = {R} nm, Spearman $\rho$ = {rho:+.2f}" if np.isfinite(rho)
                   else rf"$R$ = {R} nm: no oscillation")
sub = rows[rows[:, 0] == R_VALUES[0]]
gP = [sub[sub[:, 1] == dl, 4] for dl in DELTAS]
rhoP, pP = stats.spearmanr(sub[:, 1], sub[:, 4])
print(f"\nR = {R_VALUES[0]} nm: Phi vs delta Spearman rho = {rhoP:+.3f} (p = {pP:.2e})")
axes[2].boxplot(gP, positions=range(len(DELTAS)), widths=0.5, flierprops=dict(markersize=3))
axes[2].set_xticks(range(len(DELTAS))); axes[2].set_xticklabels([f"{dl:.1f}" for dl in DELTAS])
axes[2].set_xlabel(r"disorder $\delta$ (units of $d$)"); axes[2].set_ylabel(r"stripe order $\Phi$")
axes[2].set_title(rf"$R$ = {R_VALUES[0]} nm, Spearman $\rho$ = {rhoP:+.2f}")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step5_disorder.pdf"))
print("Saved:", os.path.abspath(OUT))
