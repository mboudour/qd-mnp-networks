"""Step 8. Mechanism of the recovery of the oscillation window with distance.

Regime B dots, 16 x 16 square lattice (periodic), spacing d = 35 nm.
The row-alternating mode v_i = (-1)^(row index along the field) is an eigenvector of the
coupling matrix M; its eigenvalue mu_pi(R) moves in the complex plane as R varies.
Panel (a): mu_pi(R) for three spheroid configurations and the region where some uniform
state in the low-pump range is unstable to an oscillation of a mode with that eigenvalue
(this region depends on the dot parameters only).
Panel (b): oscillation window relative to bare dots, split at local field X_SPLIT into the
low-pump (row-alternating) band and the high-pump band.
Printed: critical distances R_c, thresholds with only Im mu_pi or only Re mu_pi varying,
and the exponent of the band width just above R_c.

Output (in ../results/):
  step8_mechanism.pdf
  step8_mechanism.csv
Runtime: about 2 minutes.
"""
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from matplotlib.lines import Line2D
from hybrid import Params, steady_state, polarization, B_matrix
from coupling import hybrid_coupling, bare_coupling, mode_values

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

DOT = dict(Delta=0.0, EB=-0.03, gam12=1/1000, gam23=1/800, gam13=1/1000)
CONFIGS = [("prolate, parallel", 1.5, "par", "#0072B2", "o"),
           ("prolate, perpendicular", 1.5, "perp", "#C55A00", "s"),
           ("oblate", 0.25, "par", "#00785A", "^")]
N_SIDE, d = 16, 35.0
X_SPLIT = 0.0165                                  # local field separating the two bands
ii, jj = np.meshgrid(np.arange(N_SIDE), np.arange(N_SIDE), indexing="ij")
DOTS = d * np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
BOX = d * N_SIDE * np.eye(2)
V_PI = (-1.0) ** ii.ravel() / N_SIDE
pd = Params(**DOT)


def precompute(xs):
    F, A, B1, B2 = [], [], [], []
    for x in xs:
        y, a = steady_state(x, pd)
        F.append(polarization(y)); A.append(a)
        B1.append(B_matrix(1.0 + 0j, y, x, pd)); B2.append(B_matrix(1j, y, x, pd))
    return np.array(F), np.array(A), np.array(B1), np.array(B2)


def leading(z, pre):
    """Leading eigenvalue at every local field of the grid, for one coupling value z."""
    _, A, B1, B2 = pre
    ev = np.linalg.eigvals(A + z.real * B1 + z.imag * B2)
    return ev[np.arange(len(ev)), ev.real.argmax(axis=1)]


def coupling(q, orient, R):
    return hybrid_coupling(DOTS, Params(q=q, orientation=orient, R=R, **DOT), BOX)[:2]


def mu_pi(q, orient, R):
    return V_PI @ coupling(q, orient, R)[1] @ V_PI


# ---------------------------------------------------------------- thresholds
low = precompute(np.linspace(0.005, 0.0145, 300))


def growth(z):
    ev = leading(complex(z), low)
    return np.where(np.abs(ev.imag) > 1e-3, ev.real, -1.0).max()


mu_bare = (V_PI @ bare_coupling(DOTS, pd, BOX)[1] @ V_PI).real
print(f"bare dots: mu_pi = {mu_bare:.5f} ps^-1")
for label, q, o, _, _ in CONFIGS:
    if growth(mu_pi(q, o, 12.5)) > 0:
        print(f"{label:24s} oscillatory down to R = 12.5 nm"); continue
    Rc = brentq(lambda R: growth(mu_pi(q, o, R)), 12.5, 17.4, xtol=1e-4)
    Ri = brentq(lambda R: growth(mu_bare + 1j * mu_pi(q, o, R).imag), 12.5, 17.4, xtol=1e-4)
    Rr = brentq(lambda R: growth(mu_pi(q, o, R).real), 12.5, 17.4, xtol=1e-4)
    xf = np.linspace(0.006, 0.0125, 2000); fine = precompute(xf)
    dR, w = np.array([.01, .02, .04, .08, .16]), []
    for h in dR:
        k = leading(complex(mu_pi(q, o, Rc + h)), fine).real > 0
        w.append(np.log(xf[k].max() / xf[k].min()))
    ex = np.polyfit(np.log(dR), np.log(w), 1)[0]
    print(f"{label:24s} R_c = {Rc:.3f} nm; only Im varies {Ri:.3f}; only Re varies {Rr:.3f}; exponent {ex:.3f}")

# ---------------------------------------------------------------- window, split by band
x_grid = np.logspace(-3.3, -1.0, 900)
pre = precompute(x_grid)


def window(e, M):
    mu, V, _ = mode_values(M)
    k0 = np.argmax(np.abs(V.sum(axis=0)))
    other = np.delete(mu, k0)
    other = np.unique(np.round(other.real, 9) + 1j * np.round(other.imag, 9))
    ok = leading(complex(mu[k0]), pre).real <= 1e-9
    evs = np.array([leading(complex(z), pre) for z in other])
    ep = evs[evs.real.argmax(axis=0), np.arange(x_grid.size)]
    osc = ok & (ep.real > 1e-9) & (np.abs(ep.imag) > 1e-6)
    lg = np.log10(np.abs(x_grid - mu[k0] * pre[0]) / abs(e[0]))
    step = np.abs(np.diff(lg)) * (osc[1:] & osc[:-1])
    lo = x_grid[1:] < X_SPLIT
    return step[lo].sum(), step[~lo].sum()


w0 = sum(window(*bare_coupling(DOTS, pd, BOX)[:2]))
R_VALUES = np.round(np.arange(12.5, 17.51, 0.1), 2)
res = {c[0]: np.array([window(*coupling(c[1], c[2], R)) for R in R_VALUES]) / w0 for c in CONFIGS}
with open(os.path.join(OUT, "step8_mechanism.csv"), "w") as fh:
    fh.write("configuration,R_nm,Re_mu_pi,Im_mu_pi,low_band,high_band\n")
    for label, q, o, _, _ in CONFIGS:
        for R, (a, b) in zip(R_VALUES, res[label]):
            z = mu_pi(q, o, R)
            fh.write(f'"{label}",{R},{z.real:.6f},{z.imag:.6f},{a:.4f},{b:.4f}\n')
        print(label, "at 12.5, 13, 14, 15, 16, 17.5 nm (low, high):",
              [tuple(np.round(res[label][int(round((R - 12.5) * 10))], 3).tolist()) for R in (12.5, 13, 14, 15, 16, 17.5)])

# ---------------------------------------------------------------- figure
gx, gy = np.linspace(-20, 2, 67), np.linspace(-0.6, 16, 67)
plane = precompute(np.linspace(0.005, 0.0145, 110))
low = plane
Z = np.array([[growth((a + 1j * b) * 1e-3) for a in gx] for b in gy])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2))
a.contourf(gx, gy, Z, levels=[0, 1], colors=["#e3e3e3"])
a.contour(gx, gy, Z, levels=[0], colors="0.35", linewidths=1)
for label, q, o, col, mk in CONFIGS:
    z = np.array([mu_pi(q, o, R) for R in np.linspace(12.5, 17.5, 101)]) * 1e3
    k = (z.real < 1) & (z.imag < 15)
    a.plot(z.real[k], z.imag[k], color=col, lw=1.5)
    marks = {"par": [(15, .7, -.2, "left"), (15.5, .6, .3, "left"), (16, -.6, .6, "right")],
             "perp": [(14, -.3, .9, "right"), (15, .6, -.2, "left"), (15.5, .6, -.2, "left"), (16, 0, 0, None)]}
    for R, dx, dy, ha in (marks[o] if q == 1.5 else [(13, 0, 0, None)]):
        z = mu_pi(q, o, R) * 1e3
        a.plot(z.real, z.imag, mk, color=col, ms=4.5)
        if ha:
            a.text(z.real + dx, z.imag + dy, f"{R:g} nm", color=col, fontsize=7.5, ha=ha, va="center")
    b.plot(R_VALUES, res[label][:, 0], color=col, lw=1.6, marker=mk, markevery=5, ms=4, label=label)
    b.plot(R_VALUES, res[label][:, 1], color=col, lw=1, ls="--")
a.plot(mu_bare * 1e3, 0, "kD", ms=5, zorder=5)
a.annotate("bare dots, $R=d/2$", (mu_bare * 1e3 + .3, -.02), (-13.4, .02), fontsize=7.5, va="center",
           arrowprops=dict(arrowstyle="-", lw=.6))
a.text(-19.6, 6.8, "oscillates", fontsize=8); a.text(-15.5, 13, "stationary", fontsize=8)
a.set(xticks=[-20, -15, -10, -5, 0], xlim=(-20, 2), ylim=(-.6, 15.5), xlabel=r"Re $\mu_\pi$ ($10^{-3}$ ps$^{-1}$)",
      ylabel=r"Im $\mu_\pi$ ($10^{-3}$ ps$^{-1}$)")
a.set_title("(a) coupling of the row-alternating mode", loc="left")
b.set(xlim=(12.3, 17.7), ylim=(-.04, 1.04), xlabel="dot-nanoparticle distance $R$ (nm)",
      ylabel="window / bare-dot window")
b.set_title("(b) oscillation window, split by band", loc="left")
h, l = b.get_legend_handles_labels()
h += [Line2D([], [], color="0.35", lw=1.6), Line2D([], [], color="0.35", lw=1, ls="--")]
fig.legend(h, l + ["row-alternating band", "high-pump band"], loc="lower center", ncol=5, fontsize=7.5,
           frameon=False, columnspacing=1.2, handlelength=1.8)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(os.path.join(OUT, "step8_mechanism.pdf"))
print("Saved:", os.path.abspath(OUT))
