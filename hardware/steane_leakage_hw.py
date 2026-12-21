"""Hardware test of qubit-local leakage resilience of the [[7,1,3]] Steane code
(Proposition 1 / Remark 1 of the QVorSMC manuscript).

Four circuits are run: logical |0_L> and |1_L>, each measured on all 7 physical qubits
in the Z basis and in the X basis. From the 7-bit counts the analysis script
(steane_leakage_analysis.py) compares the two logical states on every subset A of
physical qubits:

  * |A| <= 2  (< d_c = 3): Proposition 1 predicts identical distributions;
  * A = {0,5,6} (a logical-Z support, |A| = d_c) and all 7 qubits: Z-basis parity
    reveals the logical bit, which shows the bound lambda < d_c is tight (Remark 1).

Usage (credentials come from the account saved with QiskitRuntimeService.save_account):
  python steane_leakage_hw.py --check                 # verify circuits, no IBM access
  python steane_leakage_hw.py --submit [--backend NAME] [--shots 4000]
  python steane_leakage_hw.py --retrieve LOGFILE      # fetch results for a submitted job
Each submission writes logs/steane_leakage_<UTC timestamp>.json immediately
(with the job id) and fills in the counts once the job finishes.
"""
import argparse
import datetime as dt
import json
import os
import platform
import sys

import numpy as np
import qiskit
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")

# Parity-check matrix of the [7,4,3] Hamming code C1 = generator of C1^perp = [7,3,4]
H_HAMMING = np.array([[0, 1, 1, 1, 1, 0, 0],
                      [1, 0, 1, 1, 0, 1, 0],
                      [1, 1, 0, 1, 0, 0, 1]])
X_BAR = (1, 0, 0, 0, 0, 1, 1)          # logical-X representative in C1 \ C1^perp (weight 3)
LOGICAL_Z_SUPPORT = (0, 5, 6)          # support of X_BAR; Z on these qubits is a logical Z


def codeword_sets():
    c0 = sorted({tuple(np.array([(i >> j) & 1 for j in range(3)]) @ H_HAMMING % 2) for i in range(8)})
    c1 = sorted({tuple((np.array(c) + np.array(X_BAR)) % 2) for c in c0})
    return c0, c1


def encode(qc, q, logical):
    """Prepare |logical_L>. Rows of H_HAMMING have pivots on qubits 4, 5, 6."""
    for pivot in (4, 5, 6):
        qc.h(q[pivot])
    for row, pivot in zip(H_HAMMING, (4, 5, 6)):
        for t in range(7):
            if row[t] and t != pivot:
                qc.cx(q[pivot], q[t])
    if logical == 1:
        for t, b in enumerate(X_BAR):
            if b:
                qc.x(q[t])


def build_circuits():
    circs = []
    for basis in ("Z", "X"):
        for logical in (0, 1):
            q = QuantumRegister(7, "q")
            c = ClassicalRegister(7, "c")
            qc = QuantumCircuit(q, c, name=f"steane_L{logical}_{basis}")
            encode(qc, q, logical)
            qc.barrier()
            if basis == "X":
                qc.h(q)
            qc.measure(q, c)
            circs.append(qc)
    return circs


def check_encoding():
    """Assert the prepared states equal the ideal Steane codewords."""
    c0, c1 = codeword_sets()
    for logical, cws in ((0, c0), (1, c1)):
        qc = QuantumCircuit(7)
        encode(qc, qc.qubits, logical)
        sv = Statevector(qc).data
        ideal = np.zeros(128, dtype=complex)
        for cw in cws:
            ideal[sum(b << i for i, b in enumerate(cw))] = 1
        ideal /= np.linalg.norm(ideal)
        fid = abs(np.vdot(ideal, sv)) ** 2
        assert fid > 1 - 1e-9, f"encoding of |{logical}_L> has fidelity {fid}"
    print("Encoding check passed: prepared states equal |0_L>, |1_L> (fidelity 1).")


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "qiskit": qiskit.__version__}
    try:
        import qiskit_ibm_runtime
        info["qiskit_ibm_runtime"] = qiskit_ibm_runtime.__version__
    except ImportError:
        pass
    return info


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def save(log, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


def counts_from_result(result, circs):
    out = {}
    for circ, pub in zip(circs, result):
        out[circ.name] = pub.data.c.get_counts()
    return out


def submit(backend_name, shots, layout=None):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    check_encoding()
    service = QiskitRuntimeService()
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=7)
    print(f"Backend: {backend.name}")

    circs = build_circuits()
    # A fixed initial_layout puts |0_L> and |1_L> on the same physical qubits, so that
    # per-qubit readout and gate errors cannot by themselves distinguish the two states.
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7,
                                      initial_layout=layout)
    isa = pm.run(circs)

    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(LOG_DIR, f"steane_leakage_{stamp}.json")
    log = {
        "experiment": "Steane [[7,1,3]] qubit-local leakage test (QVorSMC Prop. 1 / Remark 1)",
        "backend": backend.name,
        "shots": shots,
        "initial_layout": layout,
        "circuits": [c.name for c in circs],
        "transpiled": [{"name": c.name, "depth": t.depth(), "ops": dict(t.count_ops()),
                        "layout": (t.layout.final_index_layout() if t.layout else None)}
                       for c, t in zip(circs, isa)],
        "environment": env_info(),
        "submitted_utc": now(),
    }
    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa, shots=shots)
    log["job_id"] = job.job_id()
    log["status"] = "submitted"
    save(log, path)
    print(f"Submitted job {job.job_id()}; log written to {path}")
    return finish(path, job, circs)


def finish(path, job, circs):
    with open(path, encoding="utf-8") as f:
        log = json.load(f)
    print("Waiting for results (this can take a while in the queue)...")
    result = job.result()
    log["counts"] = counts_from_result(result, circs)
    log["status"] = str(job.status())
    log["completed_utc"] = now()
    try:
        metrics = job.metrics()
        log["job_metrics"] = {k: metrics.get(k) for k in ("timestamps", "usage", "qiskit_version")}
    except Exception as exc:  # metrics are informative only
        log["job_metrics_error"] = repr(exc)
    save(log, path)
    print(f"Results saved to {path}")
    return path


def retrieve(path):
    from qiskit_ibm_runtime import QiskitRuntimeService
    with open(path, encoding="utf-8") as f:
        log = json.load(f)
    job = QiskitRuntimeService().job(log["job_id"])
    return finish(path, job, build_circuits())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--retrieve", metavar="LOGFILE")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--layout", default=None,
                    help="comma-separated physical qubits for logical qubits 0..6, same for all circuits")
    a = ap.parse_args()
    if a.check:
        check_encoding()
        for c in build_circuits():
            print(c.name, dict(c.count_ops()), "depth", c.depth())
    elif a.submit:
        submit(a.backend, a.shots, [int(x) for x in a.layout.split(",")] if a.layout else None)
    else:
        retrieve(a.retrieve)
