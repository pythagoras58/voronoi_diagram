"""Figure: Delaunay triangulation of the four-site QVorSMC example with circumcircles.

Ghost-triangle Bowyer-Watson with order (s1, s2, s3, s4) tests only the circle of
Delta(s1, s2, s3) by LR-QIC; Delta(s2, s4, s3) is created by the last insertion.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = {1: (1, 3), 2: (5, 2), 3: (3, 6), 4: (6, 5)}
TRIS = [((1, 2, 3), "tab:blue", r"$\Delta(s_1,s_2,s_3)$: tested by LR-QIC ($s_4$ outside)"),
        ((2, 4, 3), "tab:orange", r"$\Delta(s_2,s_4,s_3)$: created by the last insertion")]


def circumcircle(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    return (ux, uy), np.hypot(ax - ux, ay - uy)


fig, ax = plt.subplots(figsize=(5.2, 5.0))
for (i, j, k), col, lab in TRIS:
    pts = [P[i], P[j], P[k], P[i]]
    ax.plot(*zip(*pts), color="black", lw=1.4)
    (cx, cy), r = circumcircle(P[i], P[j], P[k])
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, ls="--", lw=1.3, color=col, label=lab))
    ax.plot(cx, cy, "x", color=col, ms=6)
for k, (x, y) in P.items():
    owner = "Alice" if k <= 2 else "Bob"
    ax.plot(x, y, "o", color="tab:red" if k <= 2 else "tab:green", ms=8, zorder=5)
    ax.annotate(rf"$s_{k}$ ({owner})", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.set_xlim(-1.5, 8); ax.set_ylim(-1, 8.5); ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_title("Delaunay triangulation of the example and its circumcircles", fontsize=10)
ax.legend(loc="lower left", fontsize=7.5)
fig.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "delaunay_circumcircles_rev.png")
fig.savefig(out, dpi=200)
print("wrote", out)
