# QVorSMC — code for the manuscript

Code, data and figures for the manuscript

> **Leakage-Resilient Quantum Secure Multi-Party Protocol for Voronoi Diagram Computation**
> Solomon Danquah Danso, Wenjie Liu, Xinting Su, Le Liu
> Submitted to *Advanced Quantum Technologies* (Wiley).

QVorSMC lets several parties compute Voronoi cells of their private sites. Each party encodes every coordinate bit in a CSS quantum error-correcting code; a trusted coordinator (TTP) evaluates the Delaunay predicates on the encoded data with the Leakage-Resilient Quantum InCircle Test (LR-QIC) inside a ghost-triangle Bowyer–Watson algorithm, and each party privately receives only the cells of its own sites. An adversary who probes fewer than d_c physical qubits of a code block learns nothing about the encoded data.

This folder contains everything used to produce the simulations, the hardware experiment and the figures of the paper.

## Folder layout

```
voronoi_diagram/
├── README.md
├── requirements.txt
├── verification/                     simulations and checks of the paper's claims
│   ├── qvorsmcverification.ipynb     main verification notebook (runs in about 35 s)
│   ├── lrqic_arith.py                reversible LR-QIC and orientation circuits
│   └── build_qvorsmc_notebook.py     regenerates the notebook from source
├── hardware/                         IBM Quantum experiment (Figure 2)
│   ├── steane_leakage_hw.py          prepares Steane [[7,1,3]] states, runs them on hardware
│   ├── steane_leakage_analysis.py    TVD analysis and plot of Figure 2
│   └── logs/                         raw counts, analyses and plots of the runs
├── figures/                          scripts for the paper's figures
│   ├── voronoi_private_output.py     Figure 4
│   ├── delaunay_circumcircles_rev.py Figure 5
│   ├── make_toc_figure.py            Table-of-Contents graphic (TikZ)
│   └── output/                       generated images and fig_toc.tex
└── archive/                          earlier material, not used in the final paper
```

## What reproduces what

| Paper | File | What it does |
|---|---|---|
| §3.2 (LR-QIC circuit test), §3.2 leakage refreshing, §4.1.1 worked example | `verification/qvorsmcverification.ipynb` | Main verification notebook (see below). |
| Algorithm 2, Theorem 2, Figure 1 | `verification/lrqic_arith.py` | Builds the LR-QIC and orientation circuits from X, CNOT and Toffoli gates (Cuccaro adders, shift-and-add multipliers, sign extraction, uncomputation) and simulates them exactly. Used by the notebook. |
| Figure 2, Proposition 1, §3.2.0.1 | `hardware/steane_leakage_hw.py` | Prepares Steane `[[7,1,3]]` logical states and runs them on IBM Quantum hardware. |
| Figure 2 | `hardware/steane_leakage_analysis.py` | Computes total variation distances for every qubit subset from a hardware log and draws Figure 2; also gives an ideal Aer reference. |
| Figure 2 data | `hardware/logs/` | Raw counts and analyses of the two `ibm_fez` runs (jobs `dc9s9k4aia7s73eqes30`, `dc9sc2a47qes73bk5uj0`), the ideal Aer reference, and the plots. Figure 2 of the paper is `steane_leakage_ibm_fez.pdf`. |
| Figure 4, §4.1.1 | `figures/voronoi_private_output.py` | Ghost-triangle Bowyer–Watson with exact integer predicates on the worked example; draws each party's private cells. |
| Figure 5 | `figures/delaunay_circumcircles_rev.py` | Delaunay triangulation of the worked example with its circumcircles. |
| Table-of-Contents graphic | `figures/make_toc_figure.py` | Writes the TikZ source `fig_toc.tex` with exactly computed cells and triangles. |

### The verification notebook

`verification/qvorsmcverification.ipynb` checks, with an assertion for every claim:

1. the worked example (det M = −50, orientation values 14, −13, 10, −11) and the prime bound p = 31121 > 24C⁴;
2. the full reversible LR-QIC circuit (402 logical qubits, 19 776 Toffoli and 20 737 CNOT gates): it returns det M = −50 and |IC⟩ = |1⟩, restores every ancilla, agrees with exact arithmetic on 300 + 300 random inputs, and Qiskit Aer reproduces its final state;
3. the Steane code: no information in any 1 or 2 qubits, full information in the 7 logical three-qubit supports;
4. leakage refreshing: one probe is undone exactly; two probes without a refresh are not;
5. ghost-triangle Bowyer–Watson against SciPy's Delaunay triangulation on 2606 random inputs, always with N² − 3N + 1 predicate evaluations;
6. the end-to-end example with circuit-evaluated predicates and each party's private cells;
7. a summary of the stored hardware results (read from `hardware/logs/`) and the complexity figures.

The circuits act on logical qubits (one qubit per logical bit). A CSS-encoded, fault-tolerant execution of the arithmetic is beyond statevector simulation; the encoded layer is tested separately (sections 3–4 of the notebook and the hardware experiment).

## Setup

Tested with Python 3.13.5 on Windows 11. From this folder, in PowerShell:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

`make_toc_figure.py` writes a LaTeX file; compiling it to PDF needs a LaTeX distribution with TikZ (for example MiKTeX or TeX Live).

## Running

All commands are run from this folder. Every script finds its own files, so it can also be started from elsewhere.

Verification notebook (or open it in Jupyter or PyCharm):

```powershell
jupyter nbconvert --to notebook --execute --inplace verification/qvorsmcverification.ipynb
```

Figures (written to `figures/output/`):

```powershell
python figures/voronoi_private_output.py
```

```powershell
python figures/delaunay_circumcircles_rev.py
```

```powershell
python figures/make_toc_figure.py
```

Hardware experiment, without IBM access:

```powershell
python hardware/steane_leakage_hw.py --check
```

```powershell
python hardware/steane_leakage_analysis.py hardware/logs/steane_leakage_20261205T080631Z.json --fig hardware/logs/steane_leakage_ibm_fez.pdf
```

```powershell
python hardware/steane_leakage_analysis.py --simulate --fig hardware/logs/steane_leakage_aer_ideal.pdf
```

The analysis script writes `<log name>_analysis.json` next to the log it reads, and `--simulate` overwrites `hardware/logs/steane_leakage_aer_ideal.json` (with a fixed seed, so the result is the same).

### Running on IBM Quantum hardware

`steane_leakage_hw.py --submit` needs an IBM Quantum account. Save your own credentials once with `QiskitRuntimeService.save_account(...)` as described in the Qiskit documentation; the script reads the saved account and never stores a token. Do not put tokens in this folder or commit them to version control.

```powershell
python hardware/steane_leakage_hw.py --submit --backend ibm_fez --shots 4000
```

Each submission writes `hardware/logs/steane_leakage_<UTC time>.json` with the job id at once and adds the counts when the job finishes. If the wait is interrupted, fetch the results later with `--retrieve <log file>`. The second run in the paper fixed the layout so both logical states use the same physical qubits (`--layout`, seven comma-separated physical qubits).

## Archive

`archive/` holds files from an earlier version of the protocol (XOR secret sharing, a supertriangle Bowyer–Watson algorithm and a published diagram) and exploratory notes. They are kept for the record and are not needed to reproduce the paper:

- `qvorsmcverification_before_review2.ipynb` — the earlier verification notebook;
- `voronoi_output.png`, `delaunay_circumcircles.png`, `lrqic_circuit.png` — figures of the earlier version;
- `fig2_circuit.py` — a circuit from the earlier notebook;
- `sidechannel.ipynb`, `sniffed_data.json` — exploratory side-channel notes with placeholder data.

## Contact

Corresponding author: Wenjie Liu, School of Computer Science, School of Software, Nanjing University of Information Science and Technology (wenjiel@163.com).
