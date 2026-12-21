"""Classical witness for the QVorSMC worked example (revised protocol).

Runs the ghost-triangle Bowyer--Watson algorithm with exact integer predicates
(InCircle, degree 4; orientation, degree 2), counts predicate evaluations,
checks the sign condition p > 24 C^4, and draws Figure 4: the Delaunay
triangulation held by the TTP and each party's private output, i.e. the
Voronoi cells of its own sites clipped to Omega = [0, C]^2.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = -1  # ghost vertex
HERE = os.path.dirname(os.path.abspath(__file__))


def orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def incircle(a, b, c, p):
    r = [(q[0] - p[0], q[1] - p[1]) for q in (a, b, c)]
    (a1, b1), (a2, b2), (a3, b3) = r
    c1, c2, c3 = [x * x + y * y for x, y in r]
    return a1 * (b2 * c3 - b3 * c2) - b1 * (a2 * c3 - a3 * c2) + c1 * (a2 * b3 - a3 * b2)


def bowyer_watson_ghost(pts, order):
    log = {"incircle": [], "orient": []}
    i0, i1, i2 = order[:3]
    o = orient(pts[i0], pts[i1], pts[i2]); log["orient"].append(((i0, i1, i2), o))
    if o < 0:
        i1, i2 = i2, i1
    tris = [(i0, i1, i2), (i1, i0, G), (i2, i1, G), (i0, i2, G)]
    for i in order[3:]:
        p, bad = pts[i], []
        for t in tris:
            if G in t:
                k = t.index(G); a, b = t[(k + 1) % 3], t[(k + 2) % 3]
                v = orient(pts[a], pts[b], p); log["orient"].append(((a, b, i), v))
            else:
                v = incircle(*[pts[x] for x in t], p); log["incircle"].append((t + (i,), v))
            if v > 0:
                bad.append(t)
        cnt, dirs = {}, {}
        for t in bad:
            for k in range(3):
                e = (t[k], t[(k + 1) % 3]); key = frozenset(e)
                cnt[key] = cnt.get(key, 0) + 1; dirs[key] = e
        tris = [t for t in tris if t not in bad] + [(dirs[k][0], dirs[k][1], i) for k, c in cnt.items() if c == 1]
        tris = [t if G not in t else tuple(t[(t.index(G) + 1 + j) % 3] for j in range(3)) for t in tris]
    return [t for t in tris if G not in t], log


def clip(poly, a, b, c):
    """Keep the part of polygon `poly` with a*x + b*y <= c (Sutherland-Hodgman)."""
    out = []
    for k in range(len(poly)):
        P, Q = poly[k], poly[(k + 1) % len(poly)]
        fp, fq = a * P[0] + b * P[1] - c, a * Q[0] + b * Q[1] - c
        if fp <= 0:
            out.append(P)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
    return out


def cell(pts, i, neighbours, C):
    poly = [(0, 0), (C, 0), (C, C), (0, C)]
    s = pts[i]
    for j in neighbours:
        t = pts[j]  # half-plane closer to s than to t
        a, b = t[0] - s[0], t[1] - s[1]
        c = (t[0] ** 2 + t[1] ** 2 - s[0] ** 2 - s[1] ** 2) / 2
        poly = clip(poly, a, b, c)
    return poly


if __name__ == "__main__":
    sites = [(1, 3), (5, 2), (3, 6), (6, 5)]
    owner = ["Alice", "Alice", "Bob", "Bob"]
    C, p = 6, 31121
    assert p > 24 * C ** 4
    tris, log = bowyer_watson_ghost(sites, [0, 1, 2, 3])
    print("Delaunay triangles:", tris)
    print("InCircle evaluations:", log["incircle"])
    print("Orientation evaluations:", log["orient"])
    nb = {i: set() for i in range(len(sites))}
    for t in tris:
        for a in t:
            nb[a] |= set(t) - {a}
    cells = {i: cell(sites, i, nb[i], C) for i in range(len(sites))}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    cols = {"Alice": "#d62728", "Bob": "#1f77b4"}
    ax = axes[0]
    for t in tris:
        xs = [sites[v][0] for v in t] + [sites[t[0]][0]]
        ys = [sites[v][1] for v in t] + [sites[t[0]][1]]
        ax.plot(xs, ys, "k-", lw=1.4)
    for i, s in enumerate(sites):
        ax.plot(*s, "o", color=cols[owner[i]], ms=8)
        ax.annotate(f"$s_{i+1}$=({s[0]},{s[1]})", s, textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_title("Delaunay triangulation (inside the TTP)", fontsize=10)
    for k, who in enumerate(("Alice", "Bob")):
        ax = axes[k + 1]
        for i in range(len(sites)):
            if owner[i] != who:
                continue
            poly = cells[i]
            ax.fill([q[0] for q in poly], [q[1] for q in poly], color=cols[who], alpha=0.18)
            ax.plot([q[0] for q in poly] + [poly[0][0]], [q[1] for q in poly] + [poly[0][1]], color=cols[who], lw=1.5)
            ax.plot(*sites[i], "o", color=cols[who], ms=7)
            ax.annotate(f"$s_{i+1}$", sites[i], textcoords="offset points", xytext=(6, 6), fontsize=10)
        own = ", ".join(f"$s_{i+1}$" for i in range(len(sites)) if owner[i] == who)
        ax.set_title(f"{who}'s output: cells of {own}", fontsize=10)
    for ax in axes:
        ax.set_xlim(-0.5, C + 0.5); ax.set_ylim(-0.5, C + 0.5); ax.set_aspect("equal")
        ax.plot([0, C, C, 0, 0], [0, 0, C, C, 0], color="gray", lw=0.8, ls=":")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    out = os.path.join(HERE, "output", "voronoi_private_output.png")
    fig.savefig(out, dpi=200)
    print("Figure written to", out)
