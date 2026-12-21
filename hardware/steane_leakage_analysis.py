"""Analysis of the Steane leakage experiment (steane_leakage_hw.py).

For every subset A of the 7 physical qubits, computes the total variation distance (TVD)
between the outcome distributions on A for |0_L> and |1_L>, in the Z and X bases.
A shot-noise floor is estimated by splitting each logical state's shots into two random
halves and computing the same TVD between the halves (identical underlying state).

Usage:
  python steane_leakage_analysis.py LOGFILE [--fig OUT.pdf]
  python steane_leakage_analysis.py --simulate [--shots 4000] [--fig OUT.pdf]
      (ideal Aer run of the same circuits, writes logs/steane_leakage_aer_ideal.json)
"""
import argparse
import itertools
import json
import os

import numpy as np

from steane_leakage_hw import LOG_DIR, LOGICAL_Z_SUPPORT, build_circuits, check_encoding, codeword_sets

# supports of the 7 weight-3 logical-Z operators: their Z-parity reveals the logical bit
LOGICAL_TRIPLES = {tuple(i for i, b in enumerate(w) if b) for w in codeword_sets()[1] if sum(w) == 3}

RNG = np.random.default_rng(2026)


def shots_array(counts):
    """counts {'b6...b0': n} -> (shots, 7) array with column i = qubit i."""
    rows = []
    for key, n in counts.items():
        bits = [int(key[-1 - i]) for i in range(7)]
        rows.extend([bits] * n)
    return np.array(rows, dtype=np.int8)


def marginal(arr, subset):
    idx = arr[:, list(subset)] @ (1 << np.arange(len(subset)))
    p = np.bincount(idx, minlength=2 ** len(subset)).astype(float)
    return p / p.sum()


def tvd(p, q):
    return 0.5 * np.abs(p - q).sum()


def subset_tvds(a0, a1, size):
    return {s: tvd(marginal(a0, s), marginal(a1, s)) for s in itertools.combinations(range(7), size)}


def noise_floor(a0, a1, size, reps=20):
    vals = []
    for arr in (a0, a1):
        for _ in range(reps):
            perm = RNG.permutation(len(arr))
            h1, h2 = arr[perm[: len(arr) // 2]], arr[perm[len(arr) // 2:]]
            vals.extend(tvd(marginal(h1, s), marginal(h2, s)) for s in itertools.combinations(range(7), size))
    # halves have half the shots; scale by 1/sqrt(2) to match full-sample comparisons
    return float(np.mean(vals) / np.sqrt(2))


def analyse(log):
    c = log["counts"]
    out = {"backend": log.get("backend"), "shots": log.get("shots"), "job_id": log.get("job_id")}
    for basis in ("Z", "X"):
        a0 = shots_array(c[f"steane_L0_{basis}"])
        a1 = shots_array(c[f"steane_L1_{basis}"])
        res = {}
        for size in (1, 2, 3):
            t = subset_tvds(a0, a1, size)
            res[f"size{size}"] = {"max_tvd": max(t.values()), "mean_tvd": float(np.mean(list(t.values()))),
                                  "noise_floor": noise_floor(a0, a1, size)}
            if size == 3:
                res["size3"]["tvd_logicalZ_support_056"] = t[LOGICAL_Z_SUPPORT]
                res["size3"]["mean_tvd_logical_triples"] = float(np.mean([t[s] for s in LOGICAL_TRIPLES]))
                res["size3"]["max_tvd_nonlogical_triples"] = max(v for s, v in t.items() if s not in LOGICAL_TRIPLES)
        par0 = (a0.sum(axis=1) % 2).mean()
        par1 = (a1.sum(axis=1) % 2).mean()
        res["P_odd_parity_all7"] = {"L0": float(par0), "L1": float(par1)}
        res["P_single_qubit_one"] = {"L0": a0.mean(axis=0).round(4).tolist(), "L1": a1.mean(axis=0).round(4).tolist()}
        if basis == "Z":
            res["logical_readout_success"] = float(0.5 * ((1 - par0) + par1))
        out[basis] = res
    return out


def plot(log, fig_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = log["counts"]
    a0, a1 = shots_array(c["steane_L0_Z"]), shots_array(c["steane_L1_Z"])
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    pos = 0
    ticks, labels = [], []
    for size in (1, 2, 3):
        t = subset_tvds(a0, a1, size)
        xs = np.full(len(t), pos) + RNG.uniform(-0.18, 0.18, len(t))
        colors = ["#c2185b" if s in LOGICAL_TRIPLES else "#1f77b4" for s in t]
        ax.scatter(xs, list(t.values()), s=14, c=colors, alpha=0.8)
        ticks.append(pos); labels.append(f"|A| = {size}\n({len(t)} subsets)")
        pos += 1
    full = tvd(np.bincount(a0.sum(axis=1) % 2, minlength=2) / len(a0),
               np.bincount(a1.sum(axis=1) % 2, minlength=2) / len(a1))
    ax.scatter([pos], [full], s=30, c="#c2185b", marker="D")
    ticks.append(pos); labels.append("7-qubit\nparity")
    for k, size in enumerate((1, 2, 3)):
        ax.hlines(noise_floor(a0, a1, size), k - 0.3, k + 0.3, color="gray", lw=1, ls="--",
                  label="shot-noise level" if k == 0 else None)
    ax.scatter([], [], c="#c2185b", s=14, label="logical-operator support")
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_ylabel(r"TVD between $|0_L\rangle$ and $|1_L\rangle$", fontsize=8)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Steane code on {log.get('backend')}, Z basis, {log.get('shots')} shots", fontsize=8)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    print(f"Figure written to {fig_path}")


def simulate(shots):
    from qiskit_aer import AerSimulator
    check_encoding()
    circs = build_circuits()
    sim = AerSimulator()
    res = sim.run(circs, shots=shots, seed_simulator=11).result()
    log = {"experiment": "ideal Aer reference", "backend": "aer_simulator (ideal)", "shots": shots,
           "counts": {c.name: res.get_counts(c) for c in circs}}
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, "steane_leakage_aer_ideal.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return log, path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logfile", nargs="?")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    if a.simulate:
        log, path = simulate(a.shots)
    else:
        with open(a.logfile, encoding="utf-8") as f:
            log = json.load(f)
        path = a.logfile
    summary = analyse(log)
    print(json.dumps(summary, indent=2))
    with open(os.path.splitext(path)[0] + "_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if a.fig:
        plot(log, a.fig)
