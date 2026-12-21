"""Figure 2 circuit of the QVorSMC manuscript (notebook qvorsmcverification.ipynb, cell 32),
rebuilt on 10 qubits. The gate list is copied verbatim from that cell; the original used a
156-qubit register but only touches q0..q9 and measures q9 into classical bit 3."""
from numpy import pi
from qiskit import QuantumCircuit


def build_fig2_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(10, 1, name="fig2_qvorsmc")
    q = qc.qubits
    qc.rx(-pi / 2, q[0]); qc.rz(-pi / 2, q[0])
    qc.rx(-pi / 2, q[1]); qc.rz(-pi / 2, q[1])
    qc.cz(q[0], q[1]); qc.sx(q[0]); qc.sx(q[1])
    qc.cz(q[0], q[1]); qc.sx(q[0]); qc.sx(q[1])
    qc.cz(q[0], q[1])
    qc.rx(-pi / 2, q[2]); qc.rz(-pi / 2, q[2])
    qc.rx(-pi / 2, q[3]); qc.rz(-pi / 2, q[3])
    qc.cz(q[2], q[3]); qc.sx(q[2]); qc.sx(q[3])
    qc.cz(q[2], q[3]); qc.sx(q[2]); qc.sx(q[3])
    qc.cz(q[2], q[3])
    qc.rx(pi / 2, q[4]); qc.rz(-pi / 2, q[4])
    qc.sx(q[5])
    qc.cz(q[4], q[5]); qc.sx(q[4]); qc.sx(q[5])
    qc.cz(q[4], q[5]); qc.sx(q[4]); qc.sx(q[5])
    qc.cz(q[4], q[5])
    for a, b in [(5, 6), (6, 7), (7, 8), (8, 9)]:
        qc.rz(pi / 2, q[b]); qc.sx(q[b]); qc.rz(pi / 2, q[b])
        qc.cz(q[a], q[b])
        qc.rz(pi / 2, q[b]); qc.sx(q[b]); qc.rz(pi / 2, q[b])
    qc.measure(q[9], 0)
    return qc
