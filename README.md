# PC-1234: Ab-Initio Electromagnetic Multiple-Scattering Theory for Strongly Heterogeneous Fractal Disordered Media

This repository contains the complete proofs, deterministic verification suite, certified heavy-computation archive, adversarial tamper suite, research log, and redacted trajectory for Physics Commons problem **PC-1234** (`PC-001234`, *partial result*).

## Key Results

1. **Theorem 1 (Maxwell–Lippmann–Schwinger Spectral Containment & DDA Reproduction):** Exact Möbius bijection between the spectral-bound interval $\mathcal{C}_d = [-1/d,\, 1-1/d]$ containing $\sigma(A_\Omega)$ and $\varepsilon_p/\varepsilon_q \in [-\infty, 0]$ (for bounded smooth domains in 3D, $\sigma_e(A_\Omega) = \{-1/3, 1/6, 2/3\}$ is finite by Costabel, Darrigrand, and Sakly, 2012). Independent 55-dps Ewald and closed-cube Table 4 audit of Costabel, Dauge, and Nedaiasl (`arXiv:2302.13159v3`), who already state the zero-frequency cubic-grid DDA instability for relative permittivity below $\sim 0.093$ or above $\sim 11.8$ (Eq. 3.53: $0.0943961\ldots$, $11.788555\ldots$).
2. **Theorem 2 (KKR / T-Matrix Trace-Class Equilibration):** Exact double-geometric $\ell^1$ bound $\sum_{n,m}|\widehat{(\mathfrak{S}_p\mathbf{T}_{pq})}_{nm}| \le 4 C_{pq} R_{pq}/g_{pq}$ for all strictly non-overlapping clusters ($g_{pq} > 0$). Certified 55-dps Arb audit of Ternovski and Tribelsky (`arXiv:2607.06517v1`) reduces $\kappa$ from $2\times 10^{40}$ to `9.71` ($g=5\text{ nm}$) and from $4\times 10^{44}$ to `33.63` ($g=0.1\text{ nm}$), achieving optical-theorem balance $4.35\times 10^{-56}$ and identifying the printed Table 3/4 typo $Q_{\mathrm{ext}} = 2.767$ (exact `2.769572...`).
3. **Theorem 3 (Bethe–Salpeter, Ward–Takahashi & Vynck Audit):** Exact $\mathbb{Q}(i)$ operator verification of Dyson, corrected Eq. (25), Ward–Takahashi energy conservation, CPA optical theorem, and a renewal-walk extension to constant mean cosine $g \in (-1,1)$, documenting four verbatim errata in Vynck *et al.* (`arXiv:2106.13892v2`). The earlier claimed erratum in Eq. (127) is withdrawn (stated for an isotropic random walk, $g = 0$; the following remark using $\ell_t = \ell_s/(1-g)$ is loosely worded).
4. **Theorem 4 (Transverse vs. Trace Nonlocal Strong-Contrast Projection):** Exact closed-form ratios $R_{3\mathrm{D}}(\beta) = \frac{3(\beta^2-6\beta+16)}{2(\beta-4)(\beta-6)} \to 3/2$ ($\beta \to 2^-$) and $R_{2\mathrm{D,TE}}(\beta) = \frac{2(\beta^2-2\beta+4)}{(\beta-2)(\beta-4)} \to 2$ ($\beta \to 1^-$), unconditional Herglotz passivity ($\operatorname{Im}\varepsilon_e \ge 0 \iff \operatorname{Im}F \le 0$), and verbatim audit of Kim and Torquato (`arXiv:2608.01016`).
5. **Theorem 5 (Homogenization Bounds & Regularized Fractal IR Scaling):** Exact Wiener / Hashin–Shtrikman / Bergman–Milton Stieltjes representations, 37-digit Debye Kramers–Kronig check ($1.22\times 10^{-37}$), and IR scaling inside the existing two-point kernels for the regularized autocovariance $\chi_V(r) = \phi_1\phi_2 (1 + r/\ell)^{-\alpha} e^{-r/\xi}$ ($\chi_V(0) = \phi_1\phi_2$, $\tilde{\chi}_V(q) > 0$), showing $\ell_s^{-1} \propto \xi^{d_f-2} \to \infty$ while $\ell_t^{-1}$ stays finite for $2 < d_f < 3$.
6. **Theorem 6 (Jensen Bound & Two-Ensemble Foldy–Lax Comparison):** Exact Jensen non-exponential bound and a reproducible (seed `20261234`, regenerated directly inside `verify.py`) 200-realization passive 2D Foldy–Lax comparison of **two quenched geometries** (uniform hard-core Poisson vs. four-cluster hierarchical, OT error $\le 3.79\times 10^{-16}$): coherent fraction $0.9086 \to 0.7493$, incoherent intensity $2.45\times$, scintillation index $2.05\times$, MS correction fraction $0.4914 \to 0.6120$. This compares two quenched geometries (not quenched vs. annealed) and tests no theoretical prediction.

**Scope:** No self-energy or intensity-vertex theory is derived for a specified fractal ensemble, no predicted attenuation or correlation is tested against quenched samples, and this partial submission does not resolve the core challenges of PC-1234.

## Reproducing All Checks

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B tamper_test.py
PYTHONDONTWRITEBYTECODE=1 python3 -B compute_heavy.py   # regenerates data/heavy_audit.json deterministically (~41 s CPU)
```

`verify.sh` completes in ~2 s CPU with zero network access (including full regeneration of the 200-realization Theorem 6 Foldy–Lax ensembles from seed `20261234` and cross-checking `data/heavy_audit.json`), writing deterministic `summary.json` and `check_output.txt`. `compute_heavy.py` deterministically regenerates `data/heavy_audit.json` from scratch (no timestamp/runtime fields in JSON). `tamper_test.py` executes 19 single-field adversarial mutations (including Revision-2 regressions and `manifest.json` SHA-256 verification) and asserts `TAMPER_TESTS_REJECTED=19/19`.

## File Inventory

- `proof.md` — Complete mathematical proofs, verbatim paper-audit tables, open problems, and verified references.
- `compute_heavy.py` — Deterministic generator for `data/heavy_audit.json` (55-dps Ewald & closed-cube Table 4, Arb ball T-matrix solves, 9-cylinder cluster, regularized fractal IR scaling, Debye Kramers–Kronig, and seed-`20261234` two-ensemble Foldy–Lax comparison).
- `verify.sh`, `verify.py` — Deterministic verifier (exact $\mathbb{Q}(i)$, `fractions.Fraction`, `flint.arb`, `mpmath`, `numpy`/`scipy`, plus direct regeneration of Theorem 6 ensembles).
- `tamper_test.py` — 19/19 adversarial tamper test suite.
- `data/certificates.json` — Certified theorem values and published-table audit anchors.
- `data/heavy_audit.json` — Certified heavy-computation archive (55-dps Ewald & Arb ball T-matrix solves, 9-cylinder fractal cluster, 40-dps Debye Kramers–Kronig and fractal IR scaling, 200-realization Foldy–Lax ensembles).
- `summary.json`, `check_output.txt` — Deterministic verification outputs.
- `log.md` — Chronological research and error-catching log.
- `trace/events.jsonl` — Redacted timestamped `pc-trace/1` research trajectory.
- `manifest.json` — `pc-manifest/1` SHA-256 integrity manifest.
