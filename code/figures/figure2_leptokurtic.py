"""Figure 2: Laplace vs Gaussian density, unit variance, linear and log scale."""
import argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as stats

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="leptokurticTwoPanel.png"); a = ap.parse_args()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
x = np.linspace(-6, 6, 2000)
y_lepto = stats.laplace(loc=0, scale=1 / np.sqrt(2)).pdf(x)   # variance = 1
y_normal = stats.norm(loc=0, scale=1).pdf(x)                 # variance = 1
fig, axes = plt.subplots(1, 2, figsize=(4.55, 2.45), layout="constrained")
for ax, log in zip(axes, (False, True)):
    ax.plot(x, y_lepto, color="blue", lw=1.6, label="Leptokurtic (Laplace)")
    ax.plot(x, y_normal, color="gray", ls="--", lw=1.3, label="Gaussian")
    ax.set_xlabel("Standard deviations from mean"); ax.grid(alpha=0.3, lw=0.4)
    if log:
        ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_ylabel("Probability density (log scale)"); ax.set_title("Logarithmic scale", loc="left")
    else:
        ax.set_ylim(0, 0.78); ax.set_ylabel("Probability density"); ax.set_title("Linear scale", loc="left")
    ax.set_xlim(-6.4, 6.4); ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncols=2, frameon=False)
fig.savefig(a.out); print("wrote", a.out)
