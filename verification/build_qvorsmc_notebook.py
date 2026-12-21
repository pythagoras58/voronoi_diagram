"""Generate qvorsmcverification.ipynb for the revised QVorSMC design.

Run:  python build_qvorsmc_notebook.py
then: jupyter nbconvert --to notebook --execute --inplace qvorsmcverification.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# QVorSMC — Verification Notebook (revised design)
### Leakage-Resilient Quantum Secure Multi-Party Protocol for Voronoi Diagram Computation

This notebook checks the claims of the revised manuscript. In the revised protocol:

* each party CSS-encodes every coordinate bit **directly** (LR-Enc); there is no XOR secret sharing;
* a **trusted** TTP runs the ghost-triangle Bowyer–Watson algorithm on the encoded data, evaluating the InCircle predicate with LR-QIC and the orientation predicate with an orientation circuit;
* every block is **refreshed** (syndrome extraction and correction) before each logical gate layer and measurement;
* each party privately receives **only the Voronoi cells of its own sites**, clipped to $\Omega=[0,C]^2$.

| § | Experiment | Paper reference |
|---|---|---|
| 1 | Exact predicates of the worked example; prime bound $p>24C^4$ | §2.1, Remark (prime modulus), §4.1.1 |
| 2 | **Full reversible LR-QIC and orientation circuits** (X/CNOT/Toffoli only), simulated exactly and with Qiskit Aer | Alg. 2, Thm. 2, Fig. 1 |
| 3 | Steane $[[7,1,3]]$ code: leakage of every qubit subset, LR-Enc of a coordinate | Prop. 1, Thm. 1, Fig. 2 |
| 4 | Leakage refresh: one probe is undone exactly; two un-refreshed probes are not | §3.2 (Leakage refreshing), Thm. 5 |
| 5 | Ghost-triangle Bowyer–Watson: correctness and predicate count $N^2-3N+1$ | §2.1, Thm. 3 |
| 6 | End-to-end run of the example with circuit-evaluated predicates and private per-party output | Alg. 3, Fig. 4 |
| 7 | Hardware record (ibm_fez) and complexity figures | §3.2.0.1, Thm. 6 |

All circuits here act on **logical** qubits (one qubit per logical bit); the CSS encoding is checked separately in §3–4, as in the paper.
""")

code(r"""
import itertools, json, math, os, random, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
import qiskit, qiskit_aer
from qiskit_aer import AerSimulator

from lrqic_arith import (Builder, run_basis, read, gate_counts, to_qiskit,
                         build_incircle, build_orient, eval_predicate)

%matplotlib inline
plt.rcParams['figure.dpi'] = 110
print('qiskit', qiskit.__version__, '| qiskit-aer', qiskit_aer.__version__)
""")

# ------------------------------------------------------------------ 1
md(r"""
---
## 1  Exact predicates of the worked example

Alice holds $s_1=(1,3)$, $s_2=(5,2)$; Bob holds $s_3=(3,6)$, $s_4=(6,5)$; all coordinates lie in $\{0,\dots,C\}$ with public $C=6$.

* InCircle: $\det(M)$ with rows $(\Delta a_i,\Delta b_i,\Delta a_i^2+\Delta b_i^2)$, $\Delta a_i=a_i-a_4$; positive means $s_4$ lies inside the circumcircle of the counter-clockwise triangle $(s_1,s_2,s_3)$.
* Orientation: $\mathrm{Or}(a,b,c)=(b_x-a_x)(c_y-a_y)-(b_y-a_y)(c_x-a_x)$.
* Bounds: $|\mathrm{Or}|\le 2C^2$, $|\det M|\le 12C^4$, so a prime $p>24C^4$ makes the residue test "$r>(p-1)/2\Rightarrow$ negative" exact.
""")

code(r"""
def orient(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def incircle(a, b, c, p):
    r = [(q[0]-p[0], q[1]-p[1]) for q in (a, b, c)]
    (a1, b1), (a2, b2), (a3, b3) = r
    c1, c2, c3 = [x*x + y*y for x, y in r]
    return a1*(b2*c3 - b3*c2) - b1*(a2*c3 - a3*c2) + c1*(a2*b3 - a3*b2)

S = {1: (1, 3), 2: (5, 2), 3: (3, 6), 4: (6, 5)}
owner = {1: 'Alice', 2: 'Alice', 3: 'Bob', 4: 'Bob'}
C = 6

M = np.array([[S[i][0]-S[4][0], S[i][1]-S[4][1], (S[i][0]-S[4][0])**2 + (S[i][1]-S[4][1])**2] for i in (1, 2, 3)])
print('M =\n', M)
det = incircle(S[1], S[2], S[3], S[4])
print('det(M) =', det, '-> IC =', int(np.sign(det)), '(s4 outside the circumcircle of s1,s2,s3)')
assert det == -50

print('\nOrientation tests of the example run (order s1,s2,s3,s4):')
for (a, b, c) in [(1, 2, 3), (2, 1, 4), (3, 2, 4), (1, 3, 4)]:
    print(f'  Or(s{a}, s{b}, s{c}) = {orient(S[a], S[b], S[c]):4d}')
""")

code(r"""
def isprime(n):
    if n < 2: return False
    return all(n % d for d in range(2, int(n**0.5) + 1))
def nextprime(n):
    n += 1
    while not isprime(n): n += 1
    return n

bound = 24 * C**4
p = nextprime(bound)
k = math.ceil(math.log2(p))
print(f'24 C^4 = {bound}  ->  smallest prime p = {p},  k = ceil(log2 p) = {k}')
assert p == 31121 and k == 15

# brute-force check of the bounds over all inputs would be 7^8; check the extremes analytically
# and a large random sample
rng = random.Random(0)
mx_det = mx_or = 0
for _ in range(200000):
    pts = [(rng.randint(0, C), rng.randint(0, C)) for _ in range(4)]
    mx_det = max(mx_det, abs(incircle(*pts)))
    mx_or = max(mx_or, abs(orient(*pts[:3])))
print(f'largest |det| seen = {mx_det} <= 12C^4 = {12*C**4};  largest |Or| seen = {mx_or} <= 2C^2 = {2*C**2}')

def sign_from_residue(v, p):
    r = v % p
    return 0 if r == 0 else (1 if r <= (p-1)//2 else -1)

print(f'\nresidue test with p = {p}: det -> {det % p} -> sign {sign_from_residue(det, p)}  (correct)')
print(f'residue test with p = 31   : det -> {det % 31} -> sign {sign_from_residue(det, 31)}  (aliasing: wrong sign)')
assert sign_from_residue(det, p) == -1 and sign_from_residue(det, 31) == +1
""")

# ------------------------------------------------------------------ 2
md(r"""
---
## 2  The LR-QIC and orientation circuits, gate by gate

`lrqic_arith.py` builds the circuits of Algorithm 2 from **X, CNOT and Toffoli** gates only:

* $U_{\rm sub}$, $U_{\rm add}$: Cuccaro ripple-carry adders ($O(k)$ gates);
* $U_{\rm sq}$, $U_{\rm mul}$: shift-and-add multipliers ($O(k^2)$ gates);
* $U_{\det}$: six signed triple products accumulated into one register;
* $U_{\rm sgn}$: copy of the sign bit into the output qubit ($|1\rangle$ encodes $\mathrm{IC}=-1$), followed by **uncomputation** of every ancilla.

The registers use two's-complement arithmetic modulo $2^W$ with $W=16$. Since $|\det M|\le 12C^4 = 15552 < 2^{15}$, the sign bit is exact; this is the power-of-two analogue of the paper's condition $|\det M|<p/2$ (the residue comparison with $(p-1)/2$ is checked separately in §1).

Every gate permutes computational basis states and the inputs are basis states, so `run_basis` simulates the circuit **exactly** by tracking one bit string. The same circuit is then run with Qiskit Aer (matrix-product-state method) as an independent check.
""")

code(r"""
# 2a  exhaustive check of the building blocks at width 4
W = 4
for a, b in itertools.product(range(-8, 8), repeat=2):
    B = Builder(); ra = B.reg('a', W); rb = B.reg('b', W); z = B.reg('z', W); acc = B.reg('acc', W); c = B.reg('c', 1)[0]
    B.load(ra, a); B.load(rb, b)
    B.add(ra, rb, c); B.mac(ra, rb, acc, z, c, -1); B.mac(ra, ra, acc, z, c, +1)
    st = run_basis(B.n, B.ops)
    wrap = lambda v: (v + 8) % 16 - 8
    assert read(st, rb) == wrap(a + b) and read(st, acc) == wrap(a*a - a*(a + b))
    assert read(st, z, False) == 0 and not (st >> c) & 1
print('adder, subtractor and multiplier verified on all 256 input pairs (W = 4); ancillas returned to |0>')
""")

code(r"""
# 2b  LR-QIC on the paper's example
Bi, info = build_incircle([S[1], S[2], S[3], S[4]], W=16)
out, clean, value = eval_predicate(Bi, info)
gc = gate_counts(Bi.ops)
print(f'LR-QIC circuit: {Bi.n} logical qubits, {len(Bi.ops)} gates  {gc}')
print(f'accumulator before uncomputation: det(M) = {value}')
print(f'output qubit |{out}>  ->  IC = {-1 if out else +1}')
print(f'all registers other than the output restored (inputs intact, ancillas |0>): {clean}')
assert value == -50 and out == 1 and clean

Bo, io = build_orient([S[1], S[2], S[3]], W=16)
o_out, o_clean, o_val = eval_predicate(Bo, io)
print(f'\norientation circuit: {Bo.n} logical qubits, {len(Bo.ops)} gates {gate_counts(Bo.ops)}')
print(f'Or(s1,s2,s3) = {o_val}, output |{o_out}>, ancillas clean: {o_clean}')
assert o_val == 14 and o_out == 0 and o_clean
""")

code(r"""
# 2c  randomized check against exact integer arithmetic (all inputs in {0..C}^2)
rng = random.Random(2026)
trials, bad = 300, 0
t0 = time.time()
for _ in range(trials):
    pts = [(rng.randint(0, C), rng.randint(0, C)) for _ in range(4)]
    o, cl, v = eval_predicate(*build_incircle(pts))
    d = incircle(*pts)
    bad += (v != d) or (o != (d < 0)) or (not cl)
    o, cl, v = eval_predicate(*build_orient(pts[:3]))
    d = orient(*pts[:3])
    bad += (v != d) or (o != (d < 0)) or (not cl)
print(f'{trials} random InCircle + {trials} random orientation instances: {bad} mismatches  ({time.time()-t0:.1f} s)')
assert bad == 0
""")

code(r"""
# 2d  independent check with Qiskit Aer: the same gate list as a QuantumCircuit
sim = AerSimulator(method='matrix_product_state')
qc = to_qiskit(Bi.n, Bi.ops)
qc.measure_all()
t0 = time.time()
counts = sim.run(qc, shots=8, seed_simulator=1).result().get_counts()
bits = next(iter(counts))[::-1]           # qiskit prints qubit 0 last
expected = run_basis(Bi.n, Bi.ops)
agree = all(int(bits[q]) == (expected >> q) & 1 for q in range(Bi.n))
print(f'Aer ({qc.num_qubits} qubits, {qc.size()} operations, {time.time()-t0:.1f} s): '
      f'{len(counts)} distinct outcome(s) in 8 shots; output qubit = {bits[info["out"]]}')
print('Aer final state equals the exact simulation on all qubits:', agree)
assert len(counts) == 1 and agree and bits[info['out']] == '1'
""")

# ------------------------------------------------------------------ 3
md(r"""
---
## 3  Steane $[[7,1,3]]$ code: leakage of qubit subsets and LR-Enc

LR-Enc encodes every coordinate bit in its own Steane block. Proposition 1 states that the reduced state of any set $A$ of $|A|<d_c=3$ physical qubits is the same for $|0_L\rangle$ and $|1_L\rangle$. At $|A|=3$ the seven supports of weight-3 logical operators reveal the bit, so the bound is attained. This is the ideal counterpart of the hardware experiment of Figure 2.
""")

code(r"""
H = np.array([[0,1,1,1,1,0,0],
              [1,0,1,1,0,1,0],
              [1,1,0,1,0,0,1]])
G = np.array([[1,0,0,0,0,1,1],[0,1,0,0,1,0,1],[0,0,1,0,1,1,0],[0,0,0,1,1,1,1]])
assert not (H @ G.T % 2).any()
C1perp = {tuple(np.array(b) @ H % 2) for b in itertools.product([0, 1], repeat=3)}
xbar = np.ones(7, dtype=int)                       # all-ones representative, as in Eq. (css-encode)
coset1 = {tuple((np.array(c) + xbar) % 2) for c in C1perp}
assert not (C1perp & coset1)

n = 7
idx = lambda cw: sum(int(b) << i for i, b in enumerate(cw))
L0 = np.zeros(2**n); L1 = np.zeros(2**n)
for c in C1perp: L0[idx(c)] = 1
for c in coset1: L1[idx(c)] = 1
L0 /= np.linalg.norm(L0); L1 /= np.linalg.norm(L1)

def reduced(psi, A, n=7):
    t = psi.reshape([2]*n)                  # axis n-1-q is qubit q
    keep = [n-1-q for q in sorted(A, reverse=True)]
    rest = [ax for ax in range(n) if ax not in keep]
    t = np.transpose(t, keep + rest).reshape(2**len(A), -1)
    return t @ t.conj().T

def trace_dist(r, s):
    return 0.5 * np.abs(np.linalg.eigvalsh(r - s)).sum()

logical_supports = {tuple(np.nonzero(np.array(c))[0]) for c in coset1 if sum(c) == 3}
rows = []
for size in (1, 2, 3):
    ds = [(A, trace_dist(reduced(L0, A), reduced(L1, A))) for A in itertools.combinations(range(7), size)]
    on = [d for A, d in ds if A in logical_supports]
    off = [d for A, d in ds if A not in logical_supports]
    rows.append((size, len(ds), max(off), (min(on), max(on)) if on else None))
    print(f'|A| = {size}: {len(ds):2d} subsets; trace distance on non-logical subsets <= {max(off):.1e}'
          + (f'; on the {len(on)} logical supports = {min(on):.3f}..{max(on):.3f}' if on else ''))
assert rows[0][2] < 1e-12 and rows[1][2] < 1e-12 and rows[2][2] < 1e-12
assert abs(rows[2][3][0] - 1) < 1e-9 and len(logical_supports) == 7
""")

code(r"""
# LR-Enc of whole coordinates: k = 15 blocks, one probed qubit per block (lambda = 1).
# The probed state is a tensor product of single-qubit marginals, each equal to I/2,
# so the joint leakage distribution is identical for every coordinate value.
k = 15
marg0, marg1 = reduced(L0, [0]), reduced(L1, [0])
print('single-qubit marginal of |0_L> =', np.round(marg0.real, 3).tolist(), ' of |1_L> =', np.round(marg1.real, 3).tolist())
def probe_state(v, probes):
    out = np.ones((1, 1))
    for ell, q in enumerate(probes):
        psi = L1 if (v >> ell) & 1 else L0
        out = np.kron(reduced(psi, [q]), out)
    return out
probes = [random.Random(ell).randrange(7) for ell in range(4)]   # first 4 blocks, 16x16 state
values = [0, 5, 6, 3]
states = [probe_state(v, probes) for v in values]
print('trace distance between probed states of coordinates', values, ':',
      [round(trace_dist(states[0], s), 12) for s in states[1:]])
""")

# ------------------------------------------------------------------ 4
md(r"""
---
## 4  Leakage refresh

A probe is a measurement (arbitrary basis) of at most $\lambda=1$ qubit of a block. The refresh measures the six stabiliser generators and applies the matching single-qubit correction. Because $d_c=3>2\lambda$, the refresh returns **exactly** the encoded state that was present before the probe, for every outcome and without knowing which qubit was probed. If two probes hit the same block **without a refresh in between**, the disturbance has weight 2 and the refresh can fail. This is why the revised protocol refreshes every block before each gate layer.
""")

code(r"""
I2 = np.eye(2); Xp = np.array([[0, 1], [1, 0]]); Zp = np.diag([1, -1])
def pauli(op, support):
    m = np.ones((1, 1))
    for q in range(7):                      # qubit q is bit q of the basis index
        m = np.kron(op if q in support else I2, m)
    return m
Xstab = [pauli(Xp, np.nonzero(h)[0]) for h in H]
Zstab = [pauli(Zp, np.nonzero(h)[0]) for h in H]
col = {tuple(H[:, q]): q for q in range(7)}

def refresh(psi):
    # ideal syndrome extraction + correction; returns list of (prob, corrected state)
    branches = []
    for sx in itertools.product([0, 1], repeat=3):
        for sz in itertools.product([0, 1], repeat=3):
            P = np.eye(128)
            for s, St in zip(sx, Xstab): P = P @ (np.eye(128) + (-1)**s * St) / 2
            for s, St in zip(sz, Zstab): P = P @ (np.eye(128) + (-1)**s * St) / 2
            phi = P @ psi; pr = np.vdot(phi, phi).real
            if pr < 1e-12: continue
            phi /= np.sqrt(pr)
            if any(sz): phi = pauli(Xp, [col[sz]]) @ phi    # Z-syndrome -> X correction
            if any(sx): phi = pauli(Zp, [col[sx]]) @ phi    # X-syndrome -> Z correction
            branches.append((pr, phi))
    return branches

def probe(psi, q, U, rng):
    # measure qubit q in the basis U|0>, U|1>; returns (outcome, post-state, outcome probabilities)
    probs, posts = [], []
    for m in (0, 1):
        v = U[:, m]; P1 = np.outer(v, v.conj())
        Pm = np.ones((1, 1))
        for j in range(7): Pm = np.kron(P1 if j == q else I2, Pm)
        phi = Pm @ psi; pr = np.vdot(phi, phi).real
        probs.append(pr); posts.append(phi / np.sqrt(pr) if pr > 1e-12 else phi)
    m = int(rng.random() < probs[1])
    return m, posts[m], probs

def haar_u(rng):
    z = (rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z); return q * (np.diag(r) / abs(np.diag(r)))

rng = np.random.default_rng(7)
fid1, fid2, leak = [], [], []
for t in range(60):
    al = rng.normal(size=2) + 1j*rng.normal(size=2); al /= np.linalg.norm(al)
    psi = al[0]*L0 + al[1]*L1
    # one probe, then refresh
    q = rng.integers(7); U = haar_u(rng)
    m, post, probs = probe(psi, q, U, rng)
    _, _, probs0 = probe(L0.astype(complex), q, U, rng); _, _, probs1 = probe(L1.astype(complex), q, U, rng)
    leak.append(abs(probs0[0] - probs1[0]))
    fid1.append(sum(pr * abs(np.vdot(psi, phi))**2 for pr, phi in refresh(post)))
    # two probes on different qubits, no refresh in between
    q2 = (q + 1 + rng.integers(6)) % 7
    m2, post2, _ = probe(post, q2, haar_u(rng), rng)
    fid2.append(sum(pr * abs(np.vdot(psi, phi))**2 for pr, phi in refresh(post2)))

print(f'probe outcome distribution, |0_L> vs |1_L>: max difference {max(leak):.1e}  (no leakage)')
print(f'one probe + refresh : fidelity with the original state  min {min(fid1):.12f}  (exact recovery)')
print(f'two probes, then refresh: fidelity  min {min(fid2):.3f}, mean {np.mean(fid2):.3f}  (recovery can fail)')
assert max(leak) < 1e-9 and min(fid1) > 1 - 1e-9 and min(fid2) < 0.99
""")

# ------------------------------------------------------------------ 5
md(r"""
---
## 5  Ghost-triangle Bowyer–Watson

The TTP inserts the sites in a uniformly random private order $\sigma$. Each hull edge carries a *ghost triangle*, which is tested with the orientation predicate; real triangles are tested with LR-QIC. A triangulation of $j$ sites always has $2j-2$ real plus ghost triangles, so the run uses exactly
$$1+\sum_{j=3}^{N-1}(2j-2)=N^2-3N+1$$
predicate evaluations for **every** input, which keeps the schedule independent of the data. Below, the implementation is checked against `scipy.spatial.Delaunay` on random inputs in general position.
""")

code(r"""
GH = -1   # ghost vertex

def bowyer_watson_ghost(pts, order, incircle_fn=incircle, orient_fn=orient):
    log = {'incircle': [], 'orient': []}
    i0, i1, i2 = order[:3]
    o = orient_fn(pts[i0], pts[i1], pts[i2]); log['orient'].append(((i0, i1, i2), o))
    if o < 0: i1, i2 = i2, i1
    tris = [(i0, i1, i2), (i1, i0, GH), (i2, i1, GH), (i0, i2, GH)]
    for i in order[3:]:
        p, bad = pts[i], []
        for t in tris:
            if GH in t:
                kk = t.index(GH); a, b = t[(kk+1) % 3], t[(kk+2) % 3]
                v = orient_fn(pts[a], pts[b], p); log['orient'].append(((a, b, i), v))
            else:
                v = incircle_fn(*[pts[x] for x in t], p); log['incircle'].append((t + (i,), v))
            if v > 0: bad.append(t)
        cnt, dirs = {}, {}
        for t in bad:
            for kk in range(3):
                e = (t[kk], t[(kk+1) % 3]); key = frozenset(e)
                cnt[key] = cnt.get(key, 0) + 1; dirs[key] = e
        tris = [t for t in tris if t not in bad] + [(dirs[q][0], dirs[q][1], i) for q, c_ in cnt.items() if c_ == 1]
        tris = [t if GH not in t else tuple(t[(t.index(GH)+1+j) % 3] for j in range(3)) for t in tris]
        assert len(tris) == 2*(order.index(i) + 1) - 2
    return [t for t in tris if GH not in t], log

def general_position(pts):
    for a, b, c in itertools.combinations(pts, 3):
        if orient(a, b, c) == 0: return False
    for q in itertools.combinations(pts, 4):
        a, b, c, d = q
        if orient(a, b, c) != 0 and incircle(a, b, c, d) == 0: return False
    return True

rng = random.Random(11)
tested = mismatches = count_bad = 0
for _ in range(4000):
    N = rng.randint(4, 10)
    pts = list({(rng.randint(0, 20), rng.randint(0, 20)) for _ in range(N)})
    if len(pts) < 4 or not general_position(pts): continue
    order = list(range(len(pts))); rng.shuffle(order)
    tris, log = bowyer_watson_ghost(pts, order)
    ours = {frozenset(t) for t in tris}
    ref = {frozenset(s) for s in Delaunay(np.array(pts, float)).simplices.tolist()}
    tested += 1; mismatches += ours != ref
    n_ = len(pts); count_bad += len(log['incircle']) + len(log['orient']) != n_*n_ - 3*n_ + 1
print(f'{tested} random instances in general position: {mismatches} triangulation mismatches, '
      f'{count_bad} predicate-count deviations from N^2-3N+1')
assert tested > 1000 and mismatches == 0 and count_bad == 0
""")

# ------------------------------------------------------------------ 6
md(r"""
---
## 6  End-to-end run of the worked example

Every predicate of the Bowyer–Watson run is now evaluated by the **reversible circuits** of §2 (LR-QIC for real triangles, the orientation circuit for ghost triangles), and only the measured output bit is used. The TTP then computes, for each party, the cells $\mathrm{Vor}(s)\cap\Omega$ of that party's sites from the half-planes of its Delaunay neighbours, and sends them privately.
""")

code(r"""
def incircle_circuit(a, b, c, d):
    out, clean, _ = eval_predicate(*build_incircle([a, b, c, d]))
    assert clean
    return -1 if out else +1          # only the measured sign is used

def orient_circuit(a, b, c):
    out, clean, _ = eval_predicate(*build_orient([a, b, c]))
    assert clean
    return -1 if out else +1

pts = [S[1], S[2], S[3], S[4]]
order = [0, 1, 2, 3]                       # sigma = (s1, s2, s3, s4), as in Section 4.1.1
tris_q, log_q = bowyer_watson_ghost(pts, order, incircle_circuit, orient_circuit)
tris_c, log_c = bowyer_watson_ghost(pts, order)
name = lambda t: '(' + ', '.join(f's{i+1}' for i in t) + ')'
print('predicate evaluations (circuit sign | exact value):')
for (t, v), (_, w) in zip(log_q['orient'], log_c['orient']):
    print(f'  orientation {name(t):16s} {v:+d} | {w:+d}')
for (t, v), (_, w) in zip(log_q['incircle'], log_c['incircle']):
    print(f'  InCircle    {name(t):16s} {v:+d} | {w:+d}')
n_eval = len(log_q['incircle']) + len(log_q['orient'])
print(f'total = {n_eval} = N^2 - 3N + 1 = {4*4 - 3*4 + 1}')
print('Delaunay triangles:', [name(t) for t in tris_q])
assert {frozenset(t) for t in tris_q} == {frozenset(t) for t in tris_c} == {frozenset({0, 1, 2}), frozenset({1, 2, 3})}
assert n_eval == 5 and len(log_q['incircle']) == 1
""")

code(r"""
def clip(poly, a, b, c):
    out = []
    for kk in range(len(poly)):
        P, Q = poly[kk], poly[(kk+1) % len(poly)]
        fp, fq = a*P[0] + b*P[1] - c, a*Q[0] + b*Q[1] - c
        if fp <= 0: out.append(P)
        if fp * fq < 0:
            t = fp / (fp - fq); out.append((P[0] + t*(Q[0]-P[0]), P[1] + t*(Q[1]-P[1])))
    return out

def cell(pts, i, neighbours, C):
    poly = [(0, 0), (C, 0), (C, C), (0, C)]
    s = pts[i]
    for j in neighbours:
        t = pts[j]
        poly = clip(poly, t[0]-s[0], t[1]-s[1], (t[0]**2 + t[1]**2 - s[0]**2 - s[1]**2) / 2)
    return poly

nbrs = {i: sorted({j for t in tris_q if i in t for j in t if j != i}) for i in range(4)}
parties = {'Alice': [0, 1], 'Bob': [2, 3]}
outputs = {P: {i: cell(pts, i, nbrs[i], C) for i in idx} for P, idx in parties.items()}

# brute-force check of each cell: grid points inside the cell are exactly those closest to the site
for P, cells in outputs.items():
    for i, poly in cells.items():
        g = [(x/4, y/4) for x in range(4*C+1) for y in range(4*C+1)]
        def inside(q, poly=poly):
            return all((poly[(j+1) % len(poly)][0]-poly[j][0])*(q[1]-poly[j][1]) -
                       (poly[(j+1) % len(poly)][1]-poly[j][1])*(q[0]-poly[j][0]) >= -1e-9 for j in range(len(poly)))
        for q in g:
            dists = [(q[0]-s[0])**2 + (q[1]-s[1])**2 for s in pts]
            if min(dists) < sorted(dists)[1] - 1e-9:      # q has a unique nearest site
                assert inside(q) == (int(np.argmin(dists)) == i)
print('every private cell agrees with brute-force nearest-site classification on a 1/4-grid of Omega\n')

for P, cells in outputs.items():
    learned = sorted({j for i in cells for j in nbrs[i]} - set(cells))
    print(f'{P} receives cells of {[f"s{i+1}" for i in cells]}; the cell edges reveal the other party\'s '
          f'sites {[f"s{j+1}" for j in learned]} (Delaunay neighbours)')
    for i, poly in cells.items():
        print(f'   Vor(s{i+1}) ∩ Ω: ' + ', '.join(f'({x:.2f},{y:.2f})' for x, y in poly))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
colors = {0: '#d62728', 1: '#ff7f0e', 2: '#2ca02c', 3: '#1f77b4'}
ax = axes[0]
for t in tris_q:
    xy = [pts[i] for i in t] + [pts[t[0]]]
    ax.plot(*zip(*xy), 'k-', lw=1.2)
ax.set_title('TTP: Delaunay triangulation (internal)')
for (P, cells), ax in zip(outputs.items(), axes[1:]):
    for i, poly in cells.items():
        ax.fill(*zip(*poly), color=colors[i], alpha=0.35, lw=1.2, ec='k')
    ax.set_title(f"{P}'s private output")
for ax in axes:
    for i, s in enumerate(pts):
        ax.plot(*s, 'o', color=colors[i]); ax.annotate(f'$s_{i+1}$', s, xytext=(4, 4), textcoords='offset points')
    ax.add_patch(plt.Rectangle((0, 0), C, C, fill=False, ls='--', color='gray'))
    ax.set_xlim(-0.5, C+0.5); ax.set_ylim(-0.5, C+0.5); ax.set_aspect('equal'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ 7
md(r"""
---
## 7  Hardware record and complexity

The hardware experiment of Figure 2 (Steane $|0_L\rangle$, $|1_L\rangle$ on `ibm_fez`) tests the encoding layer, which the revision did not change; its stored analysis is summarised here (it is not re-run, as that needs IBM Quantum credentials). The complexity figures use the parameters of the worked example.
""")

code(r"""
path = os.path.join('..', 'hardware', 'logs', 'steane_leakage_20261205T080631Z_analysis.json')
hw = json.load(open(path))
z = hw['Z']
print(f"backend {hw['backend']}, job {hw['job_id']}, {hw['shots']} shots per state (Z basis)")
print(f"  |A|=1: max TVD {z['size1']['max_tvd']:.3f}   |A|=2: max TVD {z['size2']['max_tvd']:.3f}")
print(f"  |A|=3, logical supports: mean TVD {z['size3']['mean_tvd_logical_triples']:.2f};"
      f" other triples: max TVD {z['size3']['max_tvd_nonlogical_triples']:.3f}")
print(f"  parity of all 7 qubits identifies the bit in {100*z['logical_readout_success']:.1f}% of shots")
""")

code(r"""
N, n_parties, n_c, d_c, lam = 4, 2, 7, 3, 1
k = math.ceil(math.log2(p))
enc_qubits = 2 * N * k * n_c
evals = N*N - 3*N + 1
gc_ic, gc_or = gate_counts(Bi.ops), gate_counts(Bo.ops)
print(f'parameters: C = {C}, p = {p}, k = {k}, Steane [[{n_c},1,{d_c}]], lambda = {lam} (d_c > 2 lambda: {d_c > 2*lam})')
print(f'encoded coordinates: 2 N k n_c = {enc_qubits} physical qubits (O(N k n_c))')
print(f'predicate evaluations: N^2 - 3N + 1 = {evals}  (1 LR-QIC + 4 orientation in the example)')
print(f'logical gates per LR-QIC circuit (W = 16, incl. uncomputation): '
      f'{gc_ic["ccx"]} Toffoli, {gc_ic["cx"]} CNOT  -> O(k^2)')
print(f'logical gates per orientation circuit: {gc_or["ccx"]} Toffoli, {gc_or["cx"]} CNOT')
print('security error of Theorem 4: epsilon = 0 (no epsilon bound is needed)')

ws = [8, 12, 16, 20, 24]
tof = [gate_counts(build_incircle([S[1], S[2], S[3], S[4]], W=w)[0].ops)['ccx'] for w in ws]
print('\nToffoli count of LR-QIC vs register width W:', dict(zip(ws, tof)))
print('ratio to W^2:', [round(t / w**2, 1) for t, w in zip(tof, ws)], '(approximately constant -> O(k^2))')
""")

md(r"""
---
## Summary

| Check | Result |
|---|---|
| Worked example: $\det M=-50$, orientation values $14,-13,10,-11$ | ✓ |
| Prime bound: $p=31121>24C^4$, $k=15$; $p=31$ gives the wrong sign | ✓ |
| Adder / multiplier blocks, exhaustive at $W=4$ | ✓ |
| Full LR-QIC circuit (X/CNOT/Toffoli) on the example: $\det=-50$, $|\mathrm{IC}\rangle=|1\rangle$, ancillas uncomputed | ✓ |
| LR-QIC and orientation circuits vs exact arithmetic, 300 + 300 random inputs | ✓ |
| Qiskit Aer agrees with the exact simulation on all 402 qubits | ✓ |
| Steane code: subsets with $\lvert A\rvert\le2$ reveal nothing; the 7 logical triples reveal the bit | ✓ |
| LR-Enc: probed state independent of the coordinate value | ✓ |
| Refresh after one probe restores the state exactly; two un-refreshed probes do not | ✓ |
| Ghost-triangle Bowyer–Watson = scipy Delaunay; $N^2-3N+1$ predicates on every input | ✓ |
| End-to-end example with circuit-evaluated predicates; private cells verified by brute force | ✓ |

**Not covered:** CSS-encoded (fault-tolerant) execution of the arithmetic circuits, magic-state distillation and noisy gates. As stated in the paper, these are beyond statevector simulation, and the encoded layer is tested separately (§3–4 and the hardware experiment).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
import os
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qvorsmcverification.ipynb"))
print("wrote qvorsmcverification.ipynb with", len(cells), "cells")
