"""Common figure style: figures are drawn at their printed size (3.4 in column, 7.0 in page)."""
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.2,
                     "lines.markersize": 4, "pdf.fonttype": 42, "legend.handlelength": 1.8})
