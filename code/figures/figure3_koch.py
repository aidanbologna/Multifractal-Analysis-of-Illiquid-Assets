"""Figure 3: Koch snowflake with 1x, 3x, 9x and 27x zooms on the top vertex."""
import argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="kochfractal.png"); a = ap.parse_args()


def koch_iterate(pts):
    out = []; ang = -np.pi / 3
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        d = (p1 - p0) / 3.0; a_, b_ = p0 + d, p0 + 2 * d
        out.extend([p0, a_, a_ + rot @ d, b_])
    out.append(pts[-1]); return np.array(out)


def koch_snowflake(n):
    ang = np.array([90, 210, 330, 90]) * np.pi / 180
    pts = np.column_stack([np.cos(ang), np.sin(ang)])
    for _ in range(n): pts = koch_iterate(pts)
    return pts


def glow(ax, pts, color, lw):
    for w, al in [(lw * 6, 0.05), (lw * 3.5, 0.09), (lw * 2, 0.18), (lw, 1.0)]:
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=w, alpha=al, solid_capstyle="round", solid_joinstyle="round")


pts = koch_snowflake(7)
BG = "#070b14"
fig = plt.figure(figsize=(4.68, 2.9), facecolor=BG)
ax0 = fig.add_axes([0.02, 0.03, 0.56, 0.84]); ax0.set_facecolor(BG)
glow(ax0, pts, "#36d6ff", 0.45)
ax0.set_aspect("equal"); ax0.axis("off"); ax0.set_xlim(-1.25, 1.25); ax0.set_ylim(-1.0, 1.35)
cx, cy = 0.0, 1.0
hws = [0.55, 0.55 / 3, 0.55 / 9, 0.55 / 27]
cols = ["#36d6ff", "#7af7c8", "#b48cff", "#ff6b9d"]
ax0.add_patch(Rectangle((cx - hws[1], cy - hws[1]), 2 * hws[1], 2 * hws[1], fill=False, ec=cols[1], lw=0.9, alpha=0.9))
positions = [[0.62, 0.56, 0.17, 0.30], [0.81, 0.56, 0.17, 0.30], [0.62, 0.10, 0.17, 0.30], [0.81, 0.10, 0.17, 0.30]]
for i, pos in enumerate(positions):
    ax = fig.add_axes(pos); ax.set_facecolor(BG); hw = hws[i]
    glow(ax, pts, cols[i], 0.55 + 0.15 * i)
    ax.set_aspect("equal"); ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy - hw * 0.78, cy + hw * 0.78)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(cols[i]); sp.set_linewidth(0.9)
    ax.set_title((f"{hws[0] / hw:.0f}\u00d7") if i else "1\u00d7", color=cols[i], fontsize=8, pad=3, fontweight="bold")
    if i < 3:
        nhw = hws[i + 1]
        ax.add_patch(Rectangle((cx - nhw, cy - nhw * 0.78), 2 * nhw, 2 * nhw * 0.78, fill=False, ec=cols[i + 1], lw=0.8))
fig.savefig(a.out, dpi=400, facecolor=BG, bbox_inches="tight"); print("wrote", a.out)
