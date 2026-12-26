# PC-1234: Ab-Initio Electromagnetic Multiple-Scattering Theory for Strongly Heterogeneous Fractal Disordered Media

This repository contains the complete proofs, deterministic verification suite, certified heavy-computation archive, adversarial tamper suite, research log, and redacted trajectory for Physics Commons problem **PC-1234** (`PC-001234`, *partial result*).

## Key Results

1. **Theorem 1 (Maxwell–Lippmann–Schwinger & DDA Instability):** Exact Möbius bijection between the essential spectrum $\mathcal{C}_d = [-1/d,\, 1-1/d]$ and $\varepsilon_p/\varepsilon_q \in [-\infty, 0]$; independent 55-dps Ewald audit of Costabel, Dauge, and Nedaiasl (`arXiv:2302.13159v3`) mapping cubic-grid DDA instability directly onto positive lossless dielectrics $\varepsilon_p/\varepsilon_q \in (11.788555, \infty) \cup (0, 0.094396)$ ($n > 3.433447$, containing Si and Ge in air).
2. **Theorem 2 (KKR / T-Matrix Trace-Class Equilibration):** Exact double-geometric $\ell^1$ bound $\sum_{n,m}|\widehat{(\mathfrak{S}_p\mathbf{T}_{pq})}_{nm}| \le 4 C_{pq} R_{pq}/g_{pq}$ for all strictly non-overlapping clusters ($g_{pq} > 0$). Certified 55-dps Arb audit of Ternovski and Tribelsky (`arXiv:2607.06517v1`) reduces $\kappa$ from $2\times 10^{40}$ to `9.71` ($g=5\text{ nm}$) and from $4\times 10^{44}$ to `33.63` ($g=0.1\text{ nm}$), achieving optical-theorem balance $4.35\times 10^{-56}$ and identifying the printed Table 3/4 typo $Q_{\mathrm{ext}} = 2.767$ (exact `2.769572...`).
3. **Theorem 3 (Bethe–Salpeter, Ward–Takahashi & Vynck Audit):** Exact $\mathbb{Q}(i)$ operator proofs of Dyson, corrected Eq. (25), Ward–Takahashi energy conservation, CPA optical theorem, and generalized renewal-walk diffusion $D = \frac{v}{2d}(E[s^2]/E[s] + \frac{2g}{1-g}E[s])$, documenting five verbatim errata in Vynck *et al.* (`arXiv:2106.13892v2`).
4. **Theorem 4 (Transverse vs. Trace Nonlocal Strong-Contrast Projection):** Exact closed-form ratios $R_{3\mathrm{D}}(\beta) = \frac{3(\beta^2-6\beta+16)}{2(\beta-4)(\beta-6)} \to 3/2$ ($\beta \to 2^-$) and $R_{2\mathrm{D,TE}}(\beta) = \frac{2(\beta^2-2\beta+4)}{(\beta-2)(\beta-4)} \to 2$ ($\beta \to 1^-$), unconditional Herglotz passivity ($\operatorname{Im}\varepsilon_e \ge 0 \iff \operatorname{Im}F \le 0$), and verbatim audit of Kim and Torquato (`arXiv:2608.01016`).
5. **Theorem 5 (Homogenization Bounds & Fractal IR Divergence):** Exact Wiener / Hashin–Shtrikman / Bergman–Milton Stieltjes representations, 37-digit Debye Kramers–Kronig check ($1.22\times 10^{-37}$), and bounded-fractal 3D IR scaling showing $\ell_s^{-1} \propto \xi^{d_f-2} \to \infty$ while $\ell_t^{-1}$ stays finite for $2 < d_f < 3$.
6. **Theorem 6 (Quenched vs. Annealed Intensity Correlations):** Exact Jensen non-exponential bound and 200-realization passive 2D Foldy–Lax ensembles (OT error $\le 3.79\times 10^{-16}$) demonstrating coherent fraction $0.9086 \to 0.7493$, incoherent intensity $2.45\times$, and scintillation index $2.05\times$ under hierarchical fractal clustering.

## Reproducing All Checks

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B tamper_test.py
```

`verify.sh` completes in ~1.4 s CPU (~3 s wall) with zero network access, writing deterministic `summary.json` and `check_output.txt`. `tamper_test.py` executes 16 single-field adversarial mutations (including `manifest.json` SHA-256 verification) and asserts `TAMPER_TESTS_REJECTED=16/16`.

## File Inventory

- `proof.md` — Complete mathematical proofs, verbatim paper-audit tables, open problems, and verified references.
- `verify.sh`, `verify.py` — Deterministic verifier (exact $\mathbb{Q}(i)$, `fractions.Fraction`, `flint.arb`, `mpmath`, `numpy`/`scipy`).
- `tamper_test.py` — 16/16 adversarial tamper test suite.
- `data/certificates.json` — Certified theorem values and published-table audit anchors.
- `data/heavy_audit.json` — Certified heavy-computation archive (55-dps Ewald & Arb ball T-matrix solves, 9-cylinder fractal cluster, 40-dps Debye Kramers–Kronig and fractal IR scaling, 200-realization Foldy–Lax ensembles).
- `summary.json`, `check_output.txt` — Deterministic verification outputs.
- `log.md` — Chronological research and error-catching log.
- `trace/events.jsonl` — Redacted timestamped `pc-trace/1` research trajectory.
- `manifest.json` — `pc-manifest/1` SHA-256 integrity manifest.
