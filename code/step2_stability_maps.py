"""Step 2. Stability maps over the complex feedback parameter z.

For a dot driven by a fixed local field x, the steady state does not depend on
the feedback constant. The steady state with feedback z is linearly stable iff
Lambda(z; x) = max Re spec[A(x) + B(z; x)] < 0.
The single-hybrid feedback constants G of the three configurations are marked
on each map.

Output (in ../results/):
  step2_stability_maps.pdf
  step2_G_values.csv
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hybrid import Params, steady_state, B_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

X_VALUES = [0.0005, 0.002, 0.005, 0.02]           # local field |Om_t| (ps^-1)
CONFIGS = [("prolate par", 1.5, "par", "o"),
           ("prolate perp", 1.5, "perp", "s"),
           ("oblate par", 0.25, "par", "^")]
DISTANCES = [12.5, 13.0, 15.0]
re = np.linspace(-0.05, 0.20, 251)
im = np.linspace(-0.05, 0.20, 251)

p0 = Params()                                      # dot parameters (Delta = E_B = 0)
fig, axes = plt.subplots(1, len(X_VALUES), figsize=(4 * len(X_VALUES), 4), sharey=True)
for ax, x in zip(axes, X_VALUES):
    y, A = steady_state(x, p0)
    B1 = B_matrix(1.0 + 0j, y, x, p0)             # B is real-linear in z
    B2 = B_matrix(1j, y, x, p0)
    Lam = np.empty((im.size, re.size))
    for i, b in enumerate(im):
        for j, a in enumerate(re):
            Lam[i, j] = np.max(np.linalg.eigvals(A + a * B1 + b * B2).real)
    # shade the unstable region (Lambda > 0); boundary Lambda = 0 in black
    ax.contourf(re, im, Lam, levels=[0.0, np.inf], colors=["#f4b6b6"])
    ax.contour(re, im, Lam, levels=[0.0], colors="k", linewidths=1.2)
    for (label, q, o, m) in CONFIGS:
        Gs = [Params(q=q, orientation=o, R=R).G for R in DISTANCES]
        ax.plot([g.real for g in Gs], [g.imag for g in Gs], m + "-", color="k",
                mfc="w", ms=6, lw=0.8, label=label)
    ax.set_title(rf"$|\tilde\Omega| = {x}$ ps$^{{-1}}$", fontsize=10)
    ax.set_xlabel(r"Re $z$ (ps$^{-1}$)")
axes[0].set_ylabel(r"Im $z$ (ps$^{-1}$)")
axes[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step2_stability_maps.pdf"))

with open(os.path.join(OUT, "step2_G_values.csv"), "w") as fh:
    fh.write("configuration,R_nm,ReG,ImG,Re_eta,Im_eta\n")
    for (label, q, o, m) in CONFIGS:
        for R in DISTANCES:
            p = Params(q=q, orientation=o, R=R)
            fh.write(f"{label},{R},{p.G.real:.6f},{p.G.imag:.6f},{p.eta.real:.6f},{p.eta.imag:.6f}\n")
print("Saved:", os.path.abspath(OUT))
