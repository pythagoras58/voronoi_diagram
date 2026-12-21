"""Reversible arithmetic for the LR-QIC and orientation circuits of QVorSMC.

Logical-level circuits (one qubit per logical bit) built only from X, CNOT and
Toffoli gates, as in the paper: Cuccaro ripple-carry adders and shift-and-add
multipliers.  Arithmetic is two's complement modulo 2^W; the sign of the result
is exact whenever |value| < 2^(W-1), the power-of-two analogue of the paper's
condition |det(M)| < p/2.

Because every gate is a permutation of computational basis states and the
inputs are basis states, the circuits are simulated exactly by tracking one
bit string (`run_basis`).  `to_qiskit` builds the same circuit as a Qiskit
QuantumCircuit so that small instances can be cross-checked with Aer.
"""
from dataclasses import dataclass, field


@dataclass
class Builder:
    n: int = 0
    ops: list = field(default_factory=list)
    regs: dict = field(default_factory=dict)

    def reg(self, name, width):
        r = list(range(self.n, self.n + width))
        self.n += width
        self.regs[name] = r
        return r

    # --- elementary gates (all self-inverse) ---
    def x(self, t): self.ops.append(("x", t))
    def cx(self, c, t): self.ops.append(("cx", c, t))
    def ccx(self, c1, c2, t): self.ops.append(("ccx", c1, c2, t))

    # --- Cuccaro adder: b += a (mod 2^len(b)), carry ancilla c in |0> ---
    def _maj(self, x, y, z): self.cx(z, y); self.cx(z, x); self.ccx(x, y, z)
    def _uma(self, x, y, z): self.ccx(x, y, z); self.cx(z, x); self.cx(x, y)

    def add(self, a, b, c):
        m = len(b)
        a = a[:m]
        if m == 0:
            return
        self._maj(c, b[0], a[0])
        for i in range(1, m):
            self._maj(a[i - 1], b[i], a[i])
        for i in range(m - 1, 0, -1):
            self._uma(a[i - 1], b[i], a[i])
        self._uma(c, b[0], a[0])

    def sub(self, a, b, c):
        """b -= a: the adder run backwards (every gate is self-inverse)."""
        s = len(self.ops)
        self.add(a, b, c)
        seg = self.ops[s:]
        del self.ops[s:]
        self.ops.extend(reversed(seg))

    # --- acc += sign * x * y (mod 2^W) by shift-and-add; z, c are |0> ancillas ---
    def mac(self, x, y, acc, z, c, sign=+1):
        W = len(acc)
        start = len(self.ops)
        for i in range(W):
            m = W - i
            for j in range(m):
                if x is y and i == j:
                    self.cx(x[i], z[j])
                else:
                    self.ccx(x[i], y[j], z[j])
            self.add(z[:m], acc[i:], c)
            for j in reversed(range(m)):
                if x is y and i == j:
                    self.cx(x[i], z[j])
                else:
                    self.ccx(x[i], y[j], z[j])
        if sign < 0:
            seg = self.ops[start:]
            del self.ops[start:]
            self.ops.extend(reversed(seg))

    def copy(self, src, dst):
        for s, d in zip(src, dst):
            self.cx(s, d)

    def load(self, reg, value):
        W = len(reg)
        v = value % (1 << W)
        for i in range(W):
            if (v >> i) & 1:
                self.x(reg[i])


def run_basis(n, ops, state=0):
    """Exact simulation of an X/CX/CCX circuit on the basis state `state` (int bitmask)."""
    for op in ops:
        g = op[0]
        if g == "x":
            state ^= 1 << op[1]
        elif g == "cx":
            if (state >> op[1]) & 1:
                state ^= 1 << op[2]
        else:
            if (state >> op[1]) & 1 and (state >> op[2]) & 1:
                state ^= 1 << op[3]
    return state


def read(state, reg, signed=True):
    v = sum(((state >> q) & 1) << i for i, q in enumerate(reg))
    if signed and v >= 1 << (len(reg) - 1):
        v -= 1 << len(reg)
    return v


def gate_counts(ops):
    out = {"x": 0, "cx": 0, "ccx": 0}
    for op in ops:
        out[op[0]] += 1
    return out


def to_qiskit(n, ops, measure=None):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n, len(measure) if measure else 0)
    for op in ops:
        getattr(qc, op[0])(*op[1:])
    if measure:
        qc.measure(measure, list(range(len(measure))))
    return qc


# ---------------------------------------------------------------- predicates
def build_incircle(pts, W=16):
    """LR-QIC on sites pts = [s1, s2, s3, s4] (logical level).

    Returns (builder, compute_ops_count, info).  Ops = load inputs, compute,
    copy sign bit to `out`, uncompute.  out = 1 encodes IC = -1 (det < 0).
    """
    B = Builder()
    A = [B.reg(f"a{i}", W) for i in range(4)]
    Bb = [B.reg(f"b{i}", W) for i in range(4)]
    da = [B.reg(f"da{i}", W) for i in range(3)]
    db = [B.reg(f"db{i}", W) for i in range(3)]
    D = [B.reg(f"D{i}", W) for i in range(3)]
    T = [B.reg(f"t{k}", W) for k in range(6)]
    acc = B.reg("acc", W)
    z = B.reg("z", W)
    c = B.reg("carry", 1)[0]
    out = B.reg("out", 1)[0]
    for i, (a, b) in enumerate(pts):
        B.load(A[i], a); B.load(Bb[i], b)
    n_load = len(B.ops)
    # differences (U_sub)
    for i in range(3):
        B.copy(A[i], da[i]); B.sub(A[3], da[i], c)
        B.copy(Bb[i], db[i]); B.sub(Bb[3], db[i], c)
    # norms (U_sq, U_add)
    for i in range(3):
        B.mac(da[i], da[i], D[i], z, c)
        B.mac(db[i], db[i], D[i], z, c)
    # determinant expansion (U_mul, U_add): six signed triple products
    terms = [(+1, da[0], db[1], D[2]), (-1, da[0], D[1], db[2]),
             (-1, db[0], da[1], D[2]), (+1, db[0], D[1], da[2]),
             (+1, D[0], da[1], db[2]), (-1, D[0], db[1], da[2])]
    for k, (s, x, y, w) in enumerate(terms):
        B.mac(x, y, T[k], z, c)
        B.mac(T[k], w, acc, z, c, sign=s)
    compute = B.ops[n_load:]
    # U_sgn: copy sign bit, then uncompute every ancilla
    B.cx(acc[W - 1], out)
    B.ops.extend(reversed(compute))
    return B, {"inputs": A + Bb, "out": out, "acc": acc, "compute_ops": compute,
               "n_load": n_load}


def build_orient(pts, W=16):
    """Orientation predicate Or(a, b, c) = (b-a) x (c-a); out = 1 encodes Or < 0."""
    B = Builder()
    P = [(B.reg(f"x{i}", W), B.reg(f"y{i}", W)) for i in range(3)]
    ux, uy, vx, vy = (B.reg(n_, W) for n_ in ("ux", "uy", "vx", "vy"))
    acc = B.reg("acc", W); z = B.reg("z", W)
    c = B.reg("carry", 1)[0]; out = B.reg("out", 1)[0]
    for (rx, ry), (a, b) in zip(P, pts):
        B.load(rx, a); B.load(ry, b)
    n_load = len(B.ops)
    B.copy(P[1][0], ux); B.sub(P[0][0], ux, c)
    B.copy(P[1][1], uy); B.sub(P[0][1], uy, c)
    B.copy(P[2][0], vx); B.sub(P[0][0], vx, c)
    B.copy(P[2][1], vy); B.sub(P[0][1], vy, c)
    B.mac(ux, vy, acc, z, c, +1)
    B.mac(uy, vx, acc, z, c, -1)
    compute = B.ops[n_load:]
    B.cx(acc[W - 1], out)
    B.ops.extend(reversed(compute))
    return B, {"out": out, "acc": acc, "compute_ops": compute, "n_load": n_load}


def eval_predicate(builder, info):
    """Run the circuit; return (sign bit, ancillas clean?, value before uncompute)."""
    B = builder
    st_load = run_basis(B.n, B.ops[:info["n_load"]])
    st_mid = run_basis(B.n, info["compute_ops"], st_load)
    value = read(st_mid, info["acc"])
    st_end = run_basis(B.n, B.ops[info["n_load"]:], st_load)
    out = (st_end >> info["out"]) & 1
    clean = (st_end & ~(1 << info["out"])) == st_load
    return out, clean, value
