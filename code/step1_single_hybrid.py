"""Step 1. Single hybrid: parametric steady-state curves, stability, folds.

Output (in ../results/):
  step1_scurves.pdf   |local field| versus pump Rabi frequency, three configurations
  step1_folds.csv     fold (bistability) points for each configuration, distance, detuning
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style  # noqa: F401
from hybrid import Params, s_curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

CONFIGS = [("prolate, polar axis parallel", 1.5, "par"),
           ("prolate, polar axis perpendicular", 1.5, "perp"),
           ("oblate, polar axis parallel", 0.25, "par")]
DISTANCES = [12.5, 13.0, 15.0]                        # nm
DETUNINGS = [(0.0, 0.0), (0.0, -0.03), (0.02, -0.04)]  # (Delta, E_B/hbar) in ps^-1
x = np.logspace(-4, 0.5, 3000)                         # |local field| grid, ps^-1

rows = []
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
for ax, (label, q, orient) in zip(axes, CONFIGS):
    for R, col in zip(DISTANCES, ["C0", "C1", "C2"]):
        for (D, EB) in DETUNINGS:
            p = Params(q=q, orientation=orient, R=R, Delta=D, EB=EB)
            Om0, lam = s_curve(p, x)
            d = np.diff(Om0)
            folds = np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0] + 1
            for k in folds:
                rows.append((label, R, D, EB, Om0[k], x[k]))
            if (D, EB) == (0.0, 0.0):
                stable = lam <= 1e-9
                ax.plot(np.where(stable, Om0, np.nan), x, "-", color=col, label=f"R = {R} nm")
                ax.plot(np.where(~stable, Om0, np.nan), x, "--", color=col, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\Omega_0$ (ps$^{-1}$)")
    ax.set_title(label)
axes[0].set_ylabel(r"$|\tilde\Omega|$ (ps$^{-1}$)")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "step1_scurves.pdf"))

with open(os.path.join(OUT, "step1_folds.csv"), "w") as fh:
    fh.write("configuration,R_nm,Delta,EB,Om0_fold,local_field_fold\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.6f},{r[5]:.6f}\n")

print("Fold points (Delta = E_B = 0):")
for r in rows:
    if r[2] == 0.0 and r[3] == 0.0:
        print(f"  {r[0]:35s} R={r[1]:5.1f}  Om0={r[4]:.5f}  |Om_t|={r[5]:.5f}")
print("Saved:", os.path.abspath(OUT))
