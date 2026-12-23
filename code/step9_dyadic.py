"""Step 9. Full in-plane dyadic coupling versus the scalar (projected) kernel.

The nanoparticle dipoles now have both in-plane components (x along the field, y across it).
The dot transitions stay polarized along x. With the dyadic kernel
    T(r) = [3 r r^T / r^2 - 1] / r^3
and the polarizabilities beta_x, beta_y of the spheroid along x and y,
    M = kappa_r [T_dd^xx + D (B^-1 - T_mm)^-1 D^T],   e = 1 + D (B^-1 - T_mm)^-1 (1, 0)^T,
where D = (T_dm^xx, T_dm^xy) and B = diag(beta_x, beta_y). The out-of-plane component decouples.
For the perpendicular prolate spheroid the polar axis is taken in the plane, along y.

By mirror symmetry y -> -y, the xy lattice sums vanish for every mode with k_y = 0 or pi/d, so the
uniform and the row-alternating modes are unchanged; this is checked numerically.

Part 1: oscillation window of ordered lattices (as step 6), scalar and dyadic.
Part 2: positional disorder (as step 5, same seeds), dyadic kernel, and bare dots for comparison.

Output (in ../results/):
  step9_dyadic_window.csv, step9_dyadic_disorder.csv, step9_dyadic.pdf (not used in the manuscript)
Runtime: about 5 minutes.
"""
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from hybrid import Params, steady_state, polarization, B_matrix, depol_polar, gamma_factor
from coupling import hybrid_coupling, bare_coupling, mode_values
from network import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000)
d = 35.0
pd = Params(**DOT)


def square(n):
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float), d * n


def dyad(disp, L):
    """xx, xy, yy components, minimum image. xy is odd in x and y, so pairs exactly half a box
    apart (two equivalent images of opposite sign) contribute zero."""
    s = disp / L
    s = s - np.round(s)
    x, y = s[..., 0] * L, s[..., 1] * L
    r2 = x * x + y * y
    with np.errstate(divide="ignore", invalid="ignore"):
        xx = (3 * x * x / r2 - 1) / r2 ** 1.5
        yy = (3 * y * y / r2 - 1) / r2 ** 1.5
        xy = 3 * x * y / r2 ** 2.5
    for t in (xx, yy, xy):
        t[r2 < 1e-12] = 0.0
    xy[(np.abs(np.abs(s[..., 0]) - 0.5) < 1e-9) | (np.abs(np.abs(s[..., 1]) - 0.5) < 1e-9)] = 0.0
    return xx, xy, yy


def dyadic_coupling(dots, p, L):
    N = len(dots)
    vol = p.a * p.b ** 2
    xp = depol_polar(p.q)
    xi_y = 0.5 * (1 - xp) if p.orientation == "par" else xp
    bx, by = p.gamma * vol, gamma_factor(xi_y, eps_env=p.eps_env) * vol
    mnp = dots + np.array([p.R, 0.0])
    dd = dyad(dots[:, None] - dots[None], L)[0]
    mx, mxy, my = dyad(mnp[:, None] - mnp[None], L)
    gx, gxy, _ = dyad(dots[:, None] - mnp[None], L)
    A = np.block([[np.eye(N) / bx - mx, -mxy], [-mxy, np.eye(N) / by - my]])
    Dm = np.hstack([gx, gxy])
    K = np.linalg.inv(A)
    e = 1.0 + Dm @ (K @ np.r_[np.ones(N), np.zeros(N)])
    M = p.kappa(1.0) * (dd + Dm @ K @ Dm.T)
    return e, 0.5 * (M + M.T)


# ------------------------------------------------------------ part 1: ordered lattices
CONFIGS = [("prolate parallel", 1.5, "par", "C0", "o"), ("prolate perpendicular", 1.5, "perp", "C1", "s"),
           ("oblate parallel", 0.25, "par", "C2", "^")]
R_VALUES = [12.5, 13.0, 14.0, 15.0, 16.0, 17.5]
DOTS, L = square(16)
V_PI = np.where((np.round(DOTS[:, 0] / d).astype(int)) % 2, -1.0, 1.0) / 16
x_grid = np.logspace(-5, 0, 700)
F, A_, B1, B2 = [], [], [], []
for x in x_grid:
    y, a = steady_state(x, pd)
    F.append(polarization(y)); A_.append(a)
    B1.append(B_matrix(1.0 + 0j, y, x, pd)); B2.append(B_matrix(1j, y, x, pd))
F, A_, B1, B2 = map(np.array, (F, A_, B1, B2))


def leading(z):
    ev = np.linalg.eigvals(A_ + z.real * B1 + z.imag * B2)
    return ev[np.arange(len(ev)), ev.real.argmax(axis=1)]


def window(e, M):
    mu, V, resid = mode_values(M)
    k0 = np.argmax(np.abs(V.sum(axis=0)))
    o = np.delete(mu, k0)
    o = np.unique(np.round(o.real, 9) + 1j * np.round(o.imag, 9))
    ok = leading(complex(mu[k0])).real <= 1e-9
    ev = np.array([leading(complex(z)) for z in o])
    ep = ev[ev.real.argmax(axis=0), np.arange(x_grid.size)]
    osc = ok & (ep.real > 1e-9) & (np.abs(ep.imag) > 1e-6)
    lg = np.log10(np.abs(x_grid - mu[k0] * F) / abs(e[0]))
    return np.abs(np.diff(lg))[osc[1:] & osc[:-1]].sum(), mu[k0], resid


w0 = window(*bare_coupling(DOTS, pd, L * np.eye(2))[:2])[0]
rows = []
for label, q, o, _, _ in CONFIGS:
    for R in R_VALUES:
        p = Params(q=q, orientation=o, R=R, **DOT)
        es, Ms, _ = hybrid_coupling(DOTS, p, L * np.eye(2))
        ed, Md = dyadic_coupling(DOTS, p, L)
        (ws, m0s, _), (wd, m0d, rs) = window(es, Ms), window(ed, Md)
        dpi = abs(V_PI @ Md @ V_PI - V_PI @ Ms @ V_PI)
        rows.append((label, R, ws / w0, wd / w0, abs(m0d - m0s), dpi, np.linalg.norm(Md - Ms) / np.linalg.norm(Ms)))
        print(f"{label:22s} R={R:5.1f}  window scalar {ws/w0:.4f} dyadic {wd/w0:.4f}  |d mu0| {abs(m0d-m0s):.1e}"
              f"  |d mu_pi| {dpi:.1e}  |dM|/|M| {rows[-1][-1]:.3f}  min eig Im M {np.linalg.eigvalsh(Md.imag).min():.1e} resid {rs:.1e}", flush=True)
with open(os.path.join(OUT, "step9_dyadic_window.csv"), "w") as fh:
    fh.write("configuration,R_nm,window_scalar,window_dyadic,abs_dmu0,abs_dmu_pi,rel_change_M\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.2e},{r[5]:.2e},{r[6]:.4f}\n")
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for label, q, o, c, mk in CONFIGS:
    s = [r for r in rows if r[0] == label]
    ax.plot(R_VALUES, [r[2] for r in s], "-", color=c, label=label)
    ax.plot(R_VALUES, [r[3] for r in s], mk, color=c, mfc="none")
ax.set_xlabel("dot-nanoparticle distance $R$ (nm)"); ax.set_ylabel("window / bare-dot window")
ax.set_title("lines: scalar kernel; open symbols: dyadic")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "step9_dyadic.pdf"))

# ------------------------------------------------------------ part 2: disorder, as in step 5
OM0, DELTAS, N_REAL = 0.0098, [0.0, 0.1, 0.2, 0.3], 10
BASE, L8 = square(8)
N = 64
SIGN = np.where((np.round(BASE[:, 0] / d).astype(int)) % 2, -1.0, 1.0)
xf = np.logspace(-5, 0, 4000)
Ff = np.array([polarization(steady_state(x, pd)[0]) for x in xf])


def jittered(delta, R, rng):                        # identical to step 5
    wrap = lambda v: v - L8 * np.round(v / L8)
    pos = BASE.copy()
    for k in range(N):
        for _ in range(10000):
            trial = BASE[k] + delta * d * rng.standard_normal(2)
            dd = np.linalg.norm(wrap(pos - trial), axis=1); dd[k] = np.inf
            d1 = np.linalg.norm(wrap(pos + [R, 0] - trial), axis=1); d1[k] = np.inf
            d2 = np.linalg.norm(wrap(pos - (trial + [R, 0])), axis=1); d2[k] = np.inf
            if dd.min() >= 0.8 * d and d1.min() >= 12.5 and d2.min() >= 12.5:
                pos[k] = trial
                break
    return pos


def measure(Ot):
    A = Ot.std(axis=1).mean() / Ot.mean()
    spec = np.fft.rfft(Ot - Ot.mean(axis=1, keepdims=True), axis=1)
    k = np.argmax(np.abs(spec).sum(axis=0)[1:]) + 1
    w = np.abs(spec[:, k]) > 1e-12
    return A, np.abs(np.mean(SIGN[w] * np.exp(1j * np.angle(spec[w, k])))) if (w.any() and A > 1e-4) else 0.0


out = []                                           # R = 0 denotes bare dots (same displacements as R = 17.5)
for R in (17.5, 13.0, 0.0):
    Rj = R if R else 17.5
    p = Params(q=1.5, orientation="par", R=Rj, **DOT)
    couple = (lambda x: dyadic_coupling(x, p, L8)) if R else (lambda x: bare_coupling(x, pd, L8 * np.eye(2))[:2])
    e, M = couple(BASE)
    mu, V, _ = mode_values(M)
    mu0 = mu[np.argmax(np.abs(V.sum(axis=0)))]
    s = np.abs(xf - mu0 * Ff) / abs(e[0]) - OM0
    y_u, _ = steady_state(xf[np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0][-1]], pd)
    for delta in DELTAS:
        for r in range(N_REAL):
            rng = np.random.default_rng(10000 * r + int(round(100 * delta)) + int(10 * Rj))
            e, M = couple(jittered(delta, Rj, rng))
            y0 = np.repeat(y_u[:, None], N, axis=1)
            y0[:6] += 1e-4 * rng.standard_normal((6, N))
            _, Y, _ = integrate(y0, OM0, e, M, pd, t_end=60000.0, n_out=2)
            _, _, Ot = integrate(Y[:, :, -1], OM0, e, M, pd, t_end=3000.0, n_out=601)
            out.append((R, delta, r) + measure(Ot))
out = np.array(out)
np.savetxt(os.path.join(OUT, "step9_dyadic_disorder.csv"), out, delimiter=",", comments="",
           fmt=["%.1f", "%.2f", "%d", "%.6f", "%.6f"], header="R_nm,delta,realization,A,Phi")
for R in (17.5, 13.0, 0.0):
    s = out[out[:, 0] == R]
    print(f"{'bare dots' if R == 0 else R}: A vs delta Spearman {stats.spearmanr(s[:, 1], s[:, 3])}")
    for dl in DELTAS:
        g = s[s[:, 1] == dl]
        print(f"   delta={dl}: A mean {g[:, 3].mean():.4f} max {g[:, 3].max():.4f}  Phi mean {g[:, 4].mean():.3f}"
              f"  oscillating {np.sum(g[:, 3] > 1e-3)}/10")
