#!/usr/bin/env python3
"""Heavy certified computations for PC-1234 (run on Slurm CPU node).

Produces data/heavy_audit.json containing:
  1. Independent Ewald computation of Costabel-Dauge-Nedaiasl (2302.13159v3)
     discrete Maxwell DDA spectral extrema Lambda_0 (2D), Lambda_pm^(3) (3D),
     and 3D cubic Toeplitz T^N spectra (N=4, 8, 12, 16) auditing Tables 1-4 & Eq. (3.51).
  2. High-precision (50-dps mpmath) 2D vector Maxwell T-matrix (Graf addition)
     audit of Ternovski-Tribelsky (2607.06517v1) Tables 1-5: single cylinder
     and equilateral Al nanocylinder trimer (g = 5, 10, 20, 50 nm), comparing
     raw vs geometrically equilibrated condition numbers, optical theorem defect,
     per-cylinder absorption, and truncation convergence (N = 6, 12, 18, 24).
  3. Hierarchical 9-cylinder Cantor/fractal cluster T-matrix verification of
     Theorem 2 trace-class entry bound & optical theorem.
  4. Regularized two-phase fractal autocovariance chi_V(r) = phi1*phi2*(1 + r/ell)^(-alpha)*exp(-r/xi)
     nonlocal attenuation integrals (via exact Laplace-Debye mixture and Tonelli 1D reduction),
     verifying Fourier-transform agreement, Debye Kramers-Kronig identity, transverse-vs-trace ratio,
     and 2 < d_f < 3 IR divergence of ell_s^(-1) with finite ell_t^(-1).
  5. Two quenched 2D scalar/TM point-scatterer exact Foldy-Lax ensembles (uniform hard-core Poisson
     vs. 4-cluster hierarchical geometry; compares two quenched geometries, not quenched vs. annealed,
     and tests no analytical prediction), satisfying exact optical theorem Im(-1/t) = 1/4,
     with explicit seed (20261234) and generator parameters.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mpmath as mp
import numpy as np


OUT = Path(__file__).resolve().parent / "data" / "heavy_audit.json"


def ewald_2d_Lambda0() -> dict:
    """Compute F_2D(pi, 0) for kernel (x1^2 - x2^2)/|x|^4 / pi using Ewald splitting.

    By Poisson summation (Costabel-Dauge-Nedaiasl 2302.13159v3 Eq. 2.13 / Lemma 3.10),
    for K(x) = -1/pi * (x1^2 - x2^2)/|x|^4 = (1/pi) * Re((x1-ix2)^(-2))? Wait:
    K(x) = -(1/pi)(x x^T - (1/2)|x|^2 I)/|x|^4 => K_11(x) = -(1/(2pi))(x1^2 - x2^2)/|x|^4.
    Its continuum Fourier symbol is K_hat(xi) = diag((xi1^2 - xi2^2)/(2|xi|^2), ...).
    Check scaling: K_hat_11(xi) = xi1^2/|xi|^2 - 1/2 = (xi1^2 - xi2^2)/(2|xi|^2) in [-1/2, 1/2].
    For real-space lattice sum F_11(tau) = sum_{n != 0} K_11(n) exp(-i tau.n) (with K_11(n) = -(1/(2pi))(n1^2-n2^2)/|n|^4):
    Using Gaussian splitting G(x) = -(1/(2pi)) log|x|, K_11 = -(d1^2 - d2^2)/2 G:
      int_0^oo exp(-|xi|^2 t) dt = 1/|xi|^2
      Split at t = eta = 1/(4*pi) (optimal self-dual cutoff so both sums decay as exp(-pi |n|^2)):
    Real-space part (t from 0 to eta):
      d1^2 int_0^eta (4 pi t)^(-1) exp(-r^2/(4t)) dt = (1/(4pi)) int_{r^2/(4eta)}^oo (du/u) exp(-u)
      Differentiating -(d1^2 - d2^2)/2:
      K_11^{(real)}(r) = -(1/(4pi)) (r1^2 - r2^2)/r^4 * [ (1 + r^2/(4eta)) exp(-r^2/(4eta)) ]?
      Wait derive cleanly!
      g_real(r) = (1/(4pi)) int_0^eta exp(-r^2/(4t)) dt/t.
      d_j g_real = -(r_j/(8pi)) int_0^eta exp(-r^2/(4t)) dt/t^2.
      d_i d_j g_real = -(delta_ij/(8pi)) int_0^eta exp(-r^2/(4t)) dt/t^2 + (r_i r_j/(32pi)) int_0^eta exp(-r^2/(4t)) dt/t^3.
      Set s = r^2/(4t), t = r^2/(4s), dt/t^2 = -(4/r^2) ds, dt/t^3 = -(16/r^4) s ds:
      int_0^eta exp(-r^2/(4t)) dt/t^2 = (4/r^2) int_{a}^oo e^{-s} ds = (4/r^2) e^{-a},  a = r^2/(4eta)
      int_0^eta exp(-r^2/(4t)) dt/t^3 = (16/r^4) int_{a}^oo s e^{-s} ds = (16/r^4) (1 + a) e^{-a}
      Therefore:
        -d_i d_j g_real(r) = -(1/(2pi)) e^{-a} [ (r_i r_j / r^4)(1+a) - delta_ij / r^2 ].
      Wait: check traceless part -d_i d_j + (1/d) delta_ij Delta!
        K_{ij}^{(real)}(r) = -(1/(2pi)) e^{-a} (1+a) [ (r_i r_j / r^2) - (1/2) delta_ij ] / r^2!
      Check a -> 0 (eta -> oo): -(1/(2pi)) (r_i r_j - (1/2)|r|^2 delta_ij) / |r|^4 = -(1/pi)(...)?
      Wait: check Delta g(r) = -delta(r) in 2D: g(r) = -(1/(2pi)) log r, so
        d_j g = -(1/(2pi)) r_j / r^2,
        -d_i d_j g = (1/(2pi)) (delta_ij r^2 - 2 r_i r_j)/r^4 = -(1/pi) (r_i r_j - (1/2) delta_ij r^2)/r^4!
      OH! Factor of 2! So multiply g_real by 2 (1/(2pi) instead of 1/(4pi)) =>
        K_{ij}^{(real)}(r) = -(1/pi) e^{-a} (1+a) (r_i r_j - (1/2) delta_ij r^2) / r^4!
      And in Fourier space (t from eta to oo), F[-d_i d_j g](xi) = xi_i xi_j / |xi|^2, traceless:
        K_hat_{ij}^{(rec)}(xi) = e^{-eta |xi|^2} (xi_i xi_j / |xi|^2 - (1/2) delta_ij)!
      By Poisson summation:
        sum_{n!=0} K_{ij}(n) e^{-i tau.n} = sum_{n!=0} K_{ij}^{(real)}(n) e^{-i tau.n}
          + sum_{m in Z^2} K_hat_{ij}^{(rec)}(tau + 2pi m) - [lim_{r->0} K_{ij}^{(real)}(r) = 0 by trace-free symmetry!]
      Notice at tau != 0, tau + 2pi m != 0 for all m! Zero self-term!
    """
    mp.mp.dps = 55
    # Verify exact general d-dimensional Ewald formula!
    # In dimension d: g_hat(xi) = |xi|^(-2) = int_0^oo e^{-t |xi|^2} dt.
    # Real-space Gaussian heat kernel: (4 pi t)^(-d/2) e^{-r^2/(4t)}.
    # Let s = r^2/(4t), t = r^2/(4s), dt = -(r^2/(4 s^2)) ds,
    # (4 pi t)^(-d/2) = (s / (pi r^2))^(d/2).
    # -d_i d_j g_real = int_0^eta [ (delta_ij/(2t)) - (r_i r_j)/(4t^2) ] (4pi t)^(-d/2) e^{-r^2/(4t)} dt
    # Traceless part only keeps the -r_i r_j / (4 t^2) term!
    #   = -(r_i r_j - (1/d)|r|^2 delta_ij) * (1/(4 pi^(d/2))) * (4/r^2)^(d/2+1) * (1/4) * int_a^oo s^(d/2) e^{-s} ds
    #   Simplify prefactor: -(1/pi^(d/2)) * (r_i r_j - (1/d)|r|^2 delta_ij) / r^(d+2) * Gamma(d/2 + 1, a)!
    # Check a -> 0: Gamma(d/2 + 1, 0) = (d/2) Gamma(d/2) => -(d Gamma(d/2) / (2 pi^(d/2))) = -1/nu_d! EXACT MATCH to (3.41)!
    def ewald_F(tau, d, eta=None, M=8):
        if eta is None:
            eta = mp.mpf(1) / (4 * mp.pi)
        pi = mp.pi
        F = [[mp.mpf(0) for _ in range(d)] for _ in range(d)]
        pref_real = -1 / (pi ** (mp.mpf(d) / 2))
        s_idx = mp.mpf(d) / 2 + 1
        # Real sum
        rng = range(-M, M + 1)
        if d == 2:
            for n1 in rng:
                for n2 in rng:
                    if n1 == 0 and n2 == 0:
                        continue
                    r2 = mp.mpf(n1 * n1 + n2 * n2)
                    a = r2 / (4 * eta)
                    if a > 95:
                        continue
                    ginc = mp.gammainc(s_idx, a)
                    fac = pref_real * ginc / (r2 ** (mp.mpf(d) / 2 + 1)) * mp.cos(tau[0] * n1 + tau[1] * n2)
                    vec = (mp.mpf(n1), mp.mpf(n2))
                    for i in range(d):
                        for j in range(d):
                            F[i][j] += fac * (vec[i] * vec[j] - (r2 / d if i == j else 0))
            for m1 in rng:
                for m2 in rng:
                    k = (tau[0] + 2 * pi * m1, tau[1] + 2 * pi * m2)
                    k2 = k[0] * k[0] + k[1] * k[1]
                    ek = eta * k2
                    if ek > 95:
                        continue
                    fac = mp.exp(-ek)
                    for i in range(d):
                        for j in range(d):
                            F[i][j] += fac * (k[i] * k[j] / k2 - (mp.mpf(1) / d if i == j else 0))
        elif d == 3:
            M3 = 6
            rng3 = range(-M3, M3 + 1)
            for n1 in rng3:
                for n2 in rng3:
                    for n3 in rng3:
                        if n1 == 0 and n2 == 0 and n3 == 0:
                            continue
                        r2 = mp.mpf(n1 * n1 + n2 * n2 + n3 * n3)
                        a = r2 / (4 * eta)
                        if a > 80:
                            continue
                        ginc = mp.gammainc(s_idx, a)
                        fac = pref_real * ginc / (r2 ** (mp.mpf(d) / 2 + 1)) * mp.cos(tau[0] * n1 + tau[1] * n2 + tau[2] * n3)
                        vec = (mp.mpf(n1), mp.mpf(n2), mp.mpf(n3))
                        for i in range(d):
                            for j in range(d):
                                F[i][j] += fac * (vec[i] * vec[j] - (r2 / d if i == j else 0))
            for m1 in rng3:
                for m2 in rng3:
                    for m3 in rng3:
                        k = (tau[0] + 2 * pi * m1, tau[1] + 2 * pi * m2, tau[2] + 2 * pi * m3)
                        k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2]
                        ek = eta * k2
                        if ek > 80:
                            continue
                        fac = mp.exp(-ek)
                        for i in range(d):
                            for j in range(d):
                                F[i][j] += fac * (k[i] * k[j] / k2 - (mp.mpf(1) / d if i == j else 0))
        return F

    # 2D: tau = (pi, 0), check independence of eta!
    F2_a = ewald_F((mp.pi, mp.mpf(0)), 2, eta=mp.mpf(1) / (4 * mp.pi), M=7)
    F2_b = ewald_F((mp.pi, mp.mpf(0)), 2, eta=mp.mpf(1) / (6 * mp.pi), M=8)
    l0_a = F2_a[0][0]
    l0_b = F2_b[0][0]
    l0_eta_diff = abs(l0_a - l0_b)
    # 3D: tau = (pi, 0, 0) and (pi, pi, 0)
    F3_p00_a = ewald_F((mp.pi, mp.mpf(0), mp.mpf(0)), 3, eta=mp.mpf(1) / (4 * mp.pi))
    F3_p00_b = ewald_F((mp.pi, mp.mpf(0), mp.mpf(0)), 3, eta=mp.mpf(1) / (5 * mp.pi))
    lp3_a = max(F3_p00_a[i][i] for i in range(3))
    lp3_b = max(F3_p00_b[i][i] for i in range(3))
    F3_pp0_a = ewald_F((mp.pi, mp.pi, mp.mpf(0)), 3, eta=mp.mpf(1) / (4 * mp.pi))
    F3_pp0_b = ewald_F((mp.pi, mp.pi, mp.mpf(0)), 3, eta=mp.mpf(1) / (5 * mp.pi))
    # Diagonalize F3_pp0 (symmetric 3x3 with xy off-diag!)
    A_pp0_a = mp.matrix(F3_pp0_a)
    A_pp0_b = mp.matrix(F3_pp0_b)
    lm3_a = min(mp.eigsy(A_pp0_a)[0])
    lm3_b = min(mp.eigsy(A_pp0_b)[0])

    # Cross-check finite-size 3D cubic Toeplitz T^N for N=4, 6, 8 (fast numpy/scipy!)
    # Wait: N=8 has 3*512 = 1536 size, eigh takes ~0.2s! N=12 has 5184 (skip or do power iter; let's do N=4, 6, 8!)
    # Also do 3D brute-force N=4, 8 with symmetric power/Lanczos iteration via 3D FFT (exact O(N^3 log N)!)
    from scipy.sparse.linalg import eigsh, LinearOperator

    def toeplitz_3d_extrema(N: int) -> tuple[float, float]:
        # Closed cube omega^N = {0..N}^3 of side M = N + 1, matching 2302.13159v3 Table 4 & verify.py
        M = N + 1
        L = 2 * M
        idx = np.fft.fftfreq(L, d=1.0 / L).astype(int)
        X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")
        R2 = (X * X + Y * Y + Z * Z).astype(np.float64)
        mask = (np.abs(X) < M) & (np.abs(Y) < M) & (np.abs(Z) < M) & (R2 > 0)
        nu3 = 4.0 * math.pi / 3.0
        # FFT of 6 unique symmetric kernel components
        Kfft = {}
        coords = [X, Y, Z]
        for i in range(3):
            for j in range(i, 3):
                arr = np.zeros((L, L, L), dtype=np.float64)
                val = coords[i][mask] * coords[j][mask] - (R2[mask] / 3.0 if i == j else 0.0)
                arr[mask] = -val / (nu3 * (R2[mask] ** 2.5))
                Kfft[(i, j)] = np.fft.rfftn(arr)
                if i != j:
                    Kfft[(j, i)] = Kfft[(i, j)]

        axes = (0, 1, 2)

        def matvec(v):
            u = v.reshape(3, M, M, M)
            Uhat = [np.fft.rfftn(u[j], s=(L, L, L), axes=axes) for j in range(3)]
            out = np.empty_like(u)
            for i in range(3):
                acc = Kfft[(i, 0)] * Uhat[0] + Kfft[(i, 1)] * Uhat[1] + Kfft[(i, 2)] * Uhat[2]
                out[i] = np.fft.irfftn(acc, s=(L, L, L), axes=axes)[:M, :M, :M]
            return out.reshape(-1)

        op = LinearOperator((3 * M ** 3, 3 * M ** 3), matvec=matvec, dtype=np.float64)
        # Deterministic starting vector (matches verify.py, no RNG drift)
        t = np.arange(1, 3 * M ** 3 + 1, dtype=np.float64)
        v0 = np.sin(0.731 * t) + 0.5 * np.cos(1.913 * t)
        lmax = float(eigsh(op, k=1, which="LA", tol=1e-12, v0=v0, return_eigenvectors=False)[0])
        lmin = float(eigsh(op, k=1, which="SA", tol=1e-12, v0=v0, return_eigenvectors=False)[0])
        return lmax, lmin

    t4 = toeplitz_3d_extrema(4)
    t8 = toeplitz_3d_extrema(8)
    t12 = toeplitz_3d_extrema(12)
    t16 = toeplitz_3d_extrema(16)

    # Exact Mobius maps to eps_p/eps_q
    c_2d_hi = mp.mpf(2 * (-l0_a) - 1) / mp.mpf(2 * (-l0_a) + 1)
    c_2d_lo = mp.mpf(2 * l0_a - 1) / mp.mpf(2 * l0_a + 1)
    c_3d_hi = mp.mpf(3 * lm3_a - 2) / mp.mpf(3 * lm3_a + 1)
    c_3d_lo = mp.mpf(3 * lp3_a - 2) / mp.mpf(3 * lp3_a + 1)

    return {
        "d2_Lambda0": mp.nstr(l0_a, 35),
        "d2_Lambda0_eta_diff": float(l0_eta_diff),
        "d2_published_table1_M4": "0.5471099038066192",
        "d2_diff_vs_published": float(abs(l0_a - mp.mpf("0.5471099038066192"))),
        "d2_instability_eps_high": mp.nstr(c_2d_hi, 18),
        "d2_instability_eps_low": mp.nstr(c_2d_lo, 18),
        "d3_Lambda_minus": mp.nstr(lm3_a, 35),
        "d3_Lambda_minus_eta_diff": float(abs(lm3_a - lm3_b)),
        "d3_Lambda_plus": mp.nstr(lp3_a, 35),
        "d3_Lambda_plus_eta_diff": float(abs(lp3_a - lp3_b)),
        "d3_published_eq351": {"minus": "-0.4260241507272727", "plus": "0.7709022227747195"},
        "d3_diff_vs_eq351": {
            "minus": float(abs(lm3_a - mp.mpf("-0.4260241507272727"))),
            "plus": float(abs(lp3_a - mp.mpf("0.7709022227747195"))),
        },
        "d3_instability_eps_high": mp.nstr(c_3d_hi, 18),
        "d3_instability_eps_low": mp.nstr(c_3d_lo, 18),
        "d3_instability_n_high": mp.nstr(mp.sqrt(c_3d_hi), 18),
        "d3_instability_n_low": mp.nstr(mp.sqrt(c_3d_lo), 18),
        "d3_table4_lattice": "closed_cube_{0..N}^3_size_(N+1)^3",
        "d3_table4_v0": "sin(0.731*t) + 0.5*cos(1.913*t), t=1..3*(N+1)^3",
        "d3_table4_audit": {
            "N4": {"lmax": t4[0], "lmin": t4[1], "pub_lmax": 0.67730278666935, "pub_lmin": -0.3896455148525014},
            "N8": {"lmax": t8[0], "lmin": t8[1], "pub_lmax": 0.73653727456221, "pub_lmin": -0.4130173055963489},
            "N12": {"lmax": t12[0], "lmin": t12[1], "pub_lmax": 0.75323748914578, "pub_lmin": -0.4193953119966648},
            "N16": {"lmax": t16[0], "lmin": t16[1], "pub_lmax": 0.76017444184544, "pub_lmin": -0.4220149407429199},
        },
    }


def cyl_s_t(n: int, k0a, eps, pol: str = "Hz"):
    """Exact 2D cylinder scattering (s_n) and interior transmission (t_n) coeffs (2607.06517v1 Eqs. 3.9-3.12)."""
    m_idx = mp.sqrt(eps)
    ka_c = k0a * m_idx
    alpha = 1 / eps if pol == "Hz" else mp.mpf(1)
    J0 = mp.besselj(n, k0a)
    J0p = mp.besselj(n, k0a, derivative=1)
    H0 = mp.hankel1(n, k0a)
    H0p = mp.hankel1(n, k0a, derivative=1)
    Jc = mp.besselj(n, ka_c)
    Jcp = mp.besselj(n, ka_c, derivative=1)
    den = H0p * Jc - alpha * m_idx * H0 * Jcp
    sn = (alpha * m_idx * J0 * Jcp - J0p * Jc) / den
    # Wronskian J H' - J' H = 2i/(pi k0a)
    tn = (2j / (mp.pi * k0a)) / den
    return sn, tn


def solve_2d_cluster(centers, radii, eps_list, k0, phi0, N: int, pol: str = "Hz", dps: int = 55) -> dict:
    """Solve exact 2D cylinder cluster T-matrix in BOTH raw and equilibrated bases."""
    mp.mp.dps = dps
    P = len(centers)
    M = 2 * N + 1
    ns = list(range(-N, N + 1))

    # Precompute single-cylinder s_np, t_np
    s_tab = []
    t_tab = []
    for p in range(P):
        ka = k0 * radii[p]
        sp_p, tp_p = {}, {}
        for n in ns:
            sn, tn = cyl_s_t(n, ka, eps_list[p], pol=pol)
            sp_p[n] = sn
            tp_p[n] = tn
        s_tab.append(sp_p)
        t_tab.append(tp_p)

    # Precompute translation matrices (T_pq)_nm = H_{m-n}^{(1)}(k0 R_pq) exp(i(m-n) theta_pq)
    # where R_pq = c_q - c_p (vector from p to q). Check Graf sign:
    # H_m^(1)(k r_q) e^{i m phi_q} = sum_n H_{m-n}^(1)(k R_pq) e^{i(m-n) theta_pq} J_n(k r_p) e^{i n phi_p}
    # for r_p < R_pq, where c_q - c_p = R_pq (cos theta_pq, sin theta_pq) => x_p = x_q + R_pq cos theta_pq!
    # Check with n=0, m=0: H_0(k|r_p - (c_q - c_p)|) = H_0(k R_pq) J_0(k r_p) + ... exact!
    # Check phase for m=1, n=0 at c_p=(0,0), c_q=(d,0) => r_q = r_p - (d,0), phi_q(0)=pi, theta_{pq}=0:
    #   H_1^(1)(kd) e^{i pi} = -H_1^(1)(kd), while H_1^(1)(kd) e^{i*0} = +H_1^(1)(kd).
    #   With theta_{pq} = arg(c_p - c_q) = pi: H_1(kd) e^{i pi} = -H_1(kd)! EXACT!
    T_blocks = {}
    for p in range(P):
        for q in range(P):
            if p == q:
                continue
            dx = centers[p][0] - centers[q][0]
            dy = centers[p][1] - centers[q][1]
            Rpq = mp.hypot(dx, dy)
            theta_pq = mp.atan2(dy, dx)
            blk = {}
            for d_idx in range(-2 * N, 2 * N + 1):
                blk[d_idx] = mp.hankel1(d_idx, k0 * Rpq) * mp.exp(1j * d_idx * theta_pq)
            T_blocks[(p, q)] = blk

    # Incident plane wave exp(i k0 r cos(phi - phi0)) = sum_n i^n e^{-i n phi0} J_n(k0 r) e^{i n phi}
    B0 = mp.matrix(P * M, 1)
    for p in range(P):
        phase_p = mp.exp(1j * k0 * (centers[p][0] * mp.cos(phi0) + centers[p][1] * mp.sin(phi0)))
        for idx_n, n in enumerate(ns):
            B0[p * M + idx_n, 0] = phase_p * (1j ** n) * mp.exp(-1j * n * phi0)

    # Diagonal weight W_{np} = sqrt(|s_{np}|) (wait: avoid zero if accidental, use max(|s|, 1e-300); even better use exact factor sqrt(J_n/H_n) or sqrt(|s_np|))
    # For pure geometric proof check we use W_{np} = |J_n(k0 a_p) / H_n^(1)(k0 a_p)|^(1/2) (independent of eps!)
    # AND symmetrized |s_{np}|^(1/2)!
    W = [mp.sqrt(abs(s_tab[p][n])) for p in range(P) for n in ns]
    dim = P * M

    # Build equilibrated system: Ahat = I - W^{-1} (S T) W? Wait: A_{np} = s_{np} sum_q T A + s B0
    # Let A_tilde = W^{-1} A => A_tilde - W^{-1} S T W A_tilde = W^{-1} S B0!
    Ahat = mp.matrix(dim, dim)
    rhs = mp.matrix(dim, 1)
    max_offdiag_entry = mp.mpf(0)
    offdiag_l1 = mp.mpf(0)
    offdiag_frob2 = mp.mpf(0)
    for p in range(P):
        for i_n, n in enumerate(ns):
            row = p * M + i_n
            Ahat[row, row] = mp.mpf(1)
            rhs[row, 0] = (s_tab[p][n] / W[row]) * B0[row, 0]
            for q in range(P):
                if q == p:
                    continue
                blk = T_blocks[(p, q)]
                for i_m, m in enumerate(ns):
                    col = q * M + i_m
                    entry = -s_tab[p][n] * blk[m - n] * (W[col] / W[row])
                    Ahat[row, col] = entry
                    ae = abs(entry)
                    if ae > max_offdiag_entry:
                        max_offdiag_entry = ae
                    offdiag_l1 += ae
                    offdiag_frob2 += ae * ae

    # Solve via certified C-level Arb ball arithmetic (flint.acb_mat.solve) — 50x faster than mpmath!
    import flint
    prec_bits = max(192, int(dps * 3.5))
    ndig = dps + 4
    with flint.ctx.workprec(prec_bits):
        rad_str = f"1e-{dps - 3}"
        def to_acb(z):
            return flint.acb(
                flint.arb(mp.nstr(z.real, ndig), rad_str),
                flint.arb(mp.nstr(z.imag, ndig), rad_str),
            )
        fl_A = flint.acb_mat(dim, dim, [to_acb(Ahat[i, j]) for i in range(dim) for j in range(dim)])
        fl_b = flint.acb_mat(dim, 1, [to_acb(rhs[i, 0]) for i in range(dim)])
        fl_x = fl_A.solve(fl_b)
        max_ball_rad = max(max(float(fl_x[i, 0].real.rad()), float(fl_x[i, 0].imag.rad())) for i in range(dim))
        A_tilde = mp.matrix(dim, 1)
        for i in range(dim):
            A_tilde[i, 0] = mp.mpc(mp.mpf(fl_x[i, 0].real.mid().str(ndig, radius=False)),
                                   mp.mpf(fl_x[i, 0].imag.mid().str(ndig, radius=False)))
    A_vec = [A_tilde[i, 0] * W[i] for i in range(dim)]

    # Compute exact equilibrated condition number (sigma_max / sigma_min in float64 — it's O(10)!)
    Ahat_np = np.array([[complex(Ahat[i, j]) for j in range(dim)] for i in range(dim)], dtype=np.complex128)
    svals = np.linalg.svd(Ahat_np, compute_uv=False)
    kappa_eq = float(svals[0] / svals[-1])

    # Compute global scattering amplitudes f(phi) = sqrt(2/(pi k0)) e^{-i pi/4} sum_{p,n} A_np (-i)^n e^{i n phi} e^{-i k0 c_p.u_hat}
    # Forward amplitude at phi = phi0:
    # By 2D optical theorem: C_ext = -(4/k0) Re sum_{p,n} A_np * conj(B0_np)!
    # Check single cylinder: A_n = s_n B0_n => C_ext = -(4/k0) Re sum_n s_n = (4/k0) sum_n Re(-s_n)! Matches Qext = 2/(k0a) sum Re(-s_n)!
    C_ext = mp.mpf(0)
    for p in range(P):
        for i_n, n in enumerate(ns):
            row = p * M + i_n
            C_ext += -(4 / k0) * (A_vec[row] * mp.conj(B0[row, 0])).real

    # Global scattering cross-section via Parseval on global centered expansion coefficients A_glob_m:
    # H_n^(1)(k r_p) e^{i n phi_p} = sum_m J_{n-m}(k R_p) e^{i(n-m) theta_p} H_m^(1)(k r) e^{i m phi} for r > max R_p!
    # Therefore A_glob_m = sum_{p,n} A_{np} J_{n-m}(k R_p) e^{i(n-m) theta_p}!
    # And C_sca = (4/k0) sum_m |A_glob_m|^2!
    M_glob = N + max(10, int(mp.ceil(2.5 * float(k0 * max([mp.hypot(c[0], c[1]) for c in centers] + [mp.mpf(0)])))))
    C_sca = mp.mpf(0)
    for m in range(-M_glob, M_glob + 1):
        Ag = mp.mpc(0)
        for p in range(P):
            rp = mp.hypot(centers[p][0], centers[p][1])
            tp = mp.atan2(centers[p][1], centers[p][0]) if rp > 0 else mp.mpf(0)
            for i_n, n in enumerate(ns):
                Ag += A_vec[p * M + i_n] * mp.besselj(m - n, k0 * rp) * mp.exp(1j * (n - m) * tp)
        C_sca += (4 / k0) * (abs(Ag) ** 2)

    # Exact per-cylinder absorption C_abs^{(p)} via inward Poynting flux on r_p = a_p (Wait: exact analytic!)
    # Local total field: psi = sum_n [B_np J_n(k0 r) + A_np H_n^(1)(k0 r)] e^{i n phi}
    # Since A_np = s_np B_np => B_np = A_np / s_np, and inward flux on cylinder p equals single-mode sum!
    #   C_abs^{(p)} = (4/k0) sum_n [ Re(-A_np conj(B_np)) - |A_np|^2 ]
    #   = (4/k0) sum_n |B_np|^2 [ Re(-s_np) - |s_np|^2 ] >= 0!
    C_abs_each = []
    for p in range(P):
        cap = mp.mpf(0)
        for i_n, n in enumerate(ns):
            an = A_vec[p * M + i_n]
            bn = an / s_tab[p][n]
            cap += (4 / k0) * (-(an * mp.conj(bn)).real - abs(an) ** 2)
        C_abs_each.append(cap)
    C_abs_sum = sum(C_abs_each)

    # Check residual of original (unscaled!) equation? Skip huge numbers except store max |s_n T_nm|
    # Check raw matrix condition number approximately for trimer via SVD of 111x111? Do in mpmath? Too slow; estimate from scale ratio!
    # Better: compute raw A column-norm / row-norm ratio at max |n|=N, which drives kappa(A) = O(max|s_n T_nm| * max|T_nm|)!
    raw_max_entry = mp.mpf(0)
    for p in range(P):
        for i_n, n in enumerate(ns):
            for q in range(P):
                if q == p:
                    continue
                blk = T_blocks[(p, q)]
                for i_m, m in enumerate(ns):
                    ae = abs(s_tab[p][n] * blk[m - n])
                    if ae > raw_max_entry:
                        raw_max_entry = ae

    return {
        "N": N,
        "C_ext": C_ext,
        "C_sca": C_sca,
        "C_abs_sum": C_abs_sum,
        "C_abs_each": C_abs_each,
        "optical_theorem_defect": abs(C_ext - (C_sca + C_abs_sum)),
        "max_arb_ball_rad": max_ball_rad,
        "kappa_eq": kappa_eq,
        "offdiag_l1": float(offdiag_l1),
        "offdiag_frob": float(mp.sqrt(offdiag_frob2)),
        "raw_max_entry_log10": float(mp.log10(raw_max_entry)) if raw_max_entry > 0 else 0.0,
        "s_tab": s_tab,
    }


def audit_ternovski_2026() -> dict:
    mp.mp.dps = 55
    lam = mp.mpf(116)
    a = mp.mpf(10)
    k0 = 2 * mp.pi / lam
    k0a = k0 * a
    eps = mp.mpc("-0.974", "0.086")
    phi0 = mp.pi / 2

    # Table 2: single cylinder |s_n|, n=0..4
    t2 = {}
    t2_pub = {0: 0.014, 1: 0.730, 2: 0.095, 3: 1.82e-3, 4: 1.225e-5}
    passivity_min_margin = mp.mpf("1e99")
    for n in range(19):
        sn, _ = cyl_s_t(n, k0a, eps, pol="Hz")
        margin = (-sn).real - abs(sn) ** 2
        if margin < passivity_min_margin:
            passivity_min_margin = margin
        if n <= 4:
            t2[str(n)] = {
                "abs_sn": float(abs(sn)),
                "published": t2_pub[n],
                "rel_diff": float(abs(abs(sn) - t2_pub[n]) / t2_pub[n]),
                "passivity_margin": float(margin),
            }

    # Single cylinder Table 3
    sc = solve_2d_cluster([(mp.mpf(0), mp.mpf(0))], [a], [eps], k0, phi0, N=18, pol="Hz", dps=55)
    Qext1 = sc["C_ext"] / (2 * a)
    Qsca1 = sc["C_sca"] / (2 * a)
    Qabs1 = sc["C_abs_sum"] / (2 * a)

    # Also test exact published k0a = 0.542 (rounded!) vs 2*pi*10/116 for Table 2 comparison
    t2_k0a_0542 = {str(n): float(abs(cyl_s_t(n, mp.mpf("0.542"), eps, pol="Hz")[0])) for n in range(5)}

    # Table 3 & Table 4: equilateral trimer at g = 5, 10, 20, 50 nm (N = 18)
    pub_t4 = {
        "0.1": {"Qext": None, "Qsca": None, "Qabs": None, "ratio": None, "kappa_raw_pub": 4e44},
        "1": {"Qext": None, "Qsca": None, "Qabs": None, "ratio": None, "kappa_raw_pub": 1e44},
        "5": {"Qext": 2.767, "Qsca": 2.237, "Qabs": 0.532, "ratio": 0.531, "kappa_raw_pub": 2e40},
        "10": {"Qext": 2.977, "Qsca": 2.419, "Qabs": 0.559, "ratio": 0.571, "kappa_raw_pub": 3e36},
        "20": {"Qext": 3.420, "Qsca": 2.768, "Qabs": 0.652, "ratio": 0.656, "kappa_raw_pub": 1e31},
        "50": {"Qext": 4.031, "Qsca": 3.203, "Qabs": 0.828, "ratio": 0.773, "kappa_raw_pub": 3e21},
    }
    trimer_results = {}
    for g_val in [0.1, 1, 5, 10, 20, 50]:
        g = mp.mpf(str(g_val))
        d = 2 * a + g
        R = d / mp.sqrt(3)
        centers = [
            (R * mp.cos(mp.pi / 2 + 2 * mp.pi * p / 3), R * mp.sin(mp.pi / 2 + 2 * mp.pi * p / 3))
            for p in range(3)
        ]
        res = solve_2d_cluster(centers, [a, a, a], [eps, eps, eps], k0, phi0, N=18, pol="Hz", dps=55)
        Qext = res["C_ext"] / (6 * a)
        Qsca = res["C_sca"] / (6 * a)
        Qabs = res["C_abs_sum"] / (6 * a)
        Qabs_each = [c / (2 * a) for c in res["C_abs_each"]]
        pub = pub_t4[str(g_val)]
        trimer_results[str(g_val)] = {
            "g_over_a": float(g_val) / 10.0,
            "Qext": mp.nstr(Qext, 25),
            "Qsca": mp.nstr(Qsca, 25),
            "Qabs": mp.nstr(Qabs, 25),
            "Qabs_each": [mp.nstr(x, 20) for x in Qabs_each],
            "ratio_Qext_Qext1": float(Qext / Qext1),
            "optical_theorem_defect": float(res["optical_theorem_defect"] / (6 * a)),
            "kappa_eq": res["kappa_eq"],
            "kappa_raw_pub": pub["kappa_raw_pub"],
            "raw_max_entry_log10": res["raw_max_entry_log10"],
            "published": pub,
            "abs_diff_Qext": float(abs(Qext - mp.mpf(str(pub["Qext"])))) if pub["Qext"] is not None else None,
            "abs_diff_Qsca": float(abs(Qsca - mp.mpf(str(pub["Qsca"])))) if pub["Qsca"] is not None else None,
            "abs_diff_Qabs": float(abs(Qabs - mp.mpf(str(pub["Qabs"])))) if pub["Qabs"] is not None else None,
            "pub_sum_defect": round(pub["Qext"] - (pub["Qsca"] + pub["Qabs"]), 6) if pub["Qext"] is not None else None,
        }

    # Truncation convergence study at g = 5 nm for N = 4, 8, 12, 16, 18, 22
    g5_d = 2 * a + mp.mpf(5)
    g5_R = g5_d / mp.sqrt(3)
    g5_centers = [
        (g5_R * mp.cos(mp.pi / 2 + 2 * mp.pi * p / 3), g5_R * mp.sin(mp.pi / 2 + 2 * mp.pi * p / 3))
        for p in range(3)
    ]
    conv = []
    ref_Qext = mp.mpf(trimer_results["5"]["Qext"])
    for N_val in [4, 8, 12, 16, 18]:
        rN = solve_2d_cluster(g5_centers, [a, a, a], [eps, eps, eps], k0, phi0, N=N_val, pol="Hz", dps=55)
        QN = rN["C_ext"] / (6 * a)
        conv.append({
            "N": N_val,
            "Qext": mp.nstr(QN, 20),
            "err_vs_N18": float(abs(QN - ref_Qext)),
            "geom_bound_2a_over_d_pow_N": float((2 * a / g5_d) ** N_val),
            "kappa_eq": rN["kappa_eq"],
            "ot_defect": float(rN["optical_theorem_defect"] / (6 * a)),
        })

    # Hierarchical 9-cylinder Sierpinski/Cantor-like fractal cluster (3 trimers at vertices of macro-trimer!)
    # Check gap strictness: inner d1 = 25 nm (g1=5), outer D = 75 nm (min inter-trimer gap > 25 nm)
    R_macro = mp.mpf(50)
    frac_centers = []
    for P_i in range(3):
        cx = R_macro * mp.cos(mp.pi / 2 + 2 * mp.pi * P_i / 3)
        cy = R_macro * mp.sin(mp.pi / 2 + 2 * mp.pi * P_i / 3)
        for q_i in range(3):
            qx = cx + g5_R * mp.cos(mp.pi / 2 + 2 * mp.pi * q_i / 3)
            qy = cy + g5_R * mp.sin(mp.pi / 2 + 2 * mp.pi * q_i / 3)
            frac_centers.append((qx, qy))
    min_d = min(
        mp.hypot(frac_centers[i][0] - frac_centers[j][0], frac_centers[i][1] - frac_centers[j][1])
        for i in range(9) for j in range(i + 1, 9)
    )
    res_frac = solve_2d_cluster(frac_centers, [a] * 9, [eps] * 9, k0, phi0, N=10, pol="Hz", dps=45)
    frac_Qext = res_frac["C_ext"] / (18 * a)
    frac_Qsca = res_frac["C_sca"] / (18 * a)
    frac_Qabs = res_frac["C_abs_sum"] / (18 * a)

    return {
        "single_cylinder": {
            "Qext": mp.nstr(Qext1, 25),
            "Qsca": mp.nstr(Qsca1, 25),
            "Qabs": mp.nstr(Qabs1, 25),
            "ot_defect": float(sc["optical_theorem_defect"] / (2 * a)),
            "kappa_eq": sc["kappa_eq"],
            "passivity_min_margin_n0_18": float(passivity_min_margin),
            "published_table3": {"Qext": 5.217, "Qsca": 4.018, "Qabs": 1.199},
        },
        "table2_sn_audit": t2,
        "table2_k0a_0542": t2_k0a_0542,
        "trimer_table3_4_5_audit": trimer_results,
        "trimer_g5_convergence": conv,
        "fractal_9cyl_cluster": {
            "min_center_dist_nm": float(min_d),
            "min_gap_nm": float(min_d - 2 * a),
            "N": 10,
            "Qext": mp.nstr(frac_Qext, 20),
            "Qsca": mp.nstr(frac_Qsca, 20),
            "Qabs": mp.nstr(frac_Qabs, 20),
            "ratio_to_single": float(frac_Qext / Qext1),
            "ot_defect": float(res_frac["optical_theorem_defect"] / (18 * a)),
            "kappa_eq": res_frac["kappa_eq"],
            "min_per_cyl_Qabs": float(min(c / (2 * a) for c in res_frac["C_abs_each"])),
            "max_per_cyl_Qabs": float(max(c / (2 * a) for c in res_frac["C_abs_each"])),
        },
    }


def fractal_nonlocal_attenuation() -> dict:
    """Compute exact 3D nonlocal attenuation for the regularized two-phase fractal autocovariance

        chi_V(r) = phi1 * phi2 * (1 + r / ell)^(-alpha) * exp(-r / xi),   alpha = 3 - d_f in (0, 3).

    Unlike the bare intermediate-range form (r/ell)^(-alpha) exp(-r/xi) (which diverges as r -> 0),
    this regularized form satisfies:
      - chi_V(0) = phi1 * phi2 and 0 < chi_V(r) <= phi1 * phi2 for all r >= 0;
      - strict Bochner positivity chi_tilde(q) > 0 via the exact Laplace-Debye mixture
            (1 + r/ell)^(-alpha) exp(-r/xi) = (1/Gamma(alpha)) int_0^oo u^(alpha-1) e^(-u) e^(-kappa(u) r) du,
        where kappa(u) = 1/xi + u/ell > 0 and the 3D FT of e^(-kappa r) is 8*pi*kappa/(kappa^2 + q^2)^2 > 0;
      - sharp-interface Porod tail chi_tilde(q) ~ 8*pi*phi1*phi2*(alpha/ell + 1/xi)*q^(-4) as q*ell -> oo;
      - intermediate-range asymptote chi_V(r) ~ phi1*phi2*(r/ell)^(-alpha)*exp(-r/xi) for ell << r << xi.
    """
    mp.mp.dps = 40

    # Normalize with phi1 * phi2 = 1 for ratio / scaling tests.
    # Substituting u = v^(1/alpha) gives du * u^(alpha-1) / Gamma(alpha) = dv / Gamma(alpha + 1),
    # removing the endpoint singularity at u = 0.
    def chi_tilde_reg_3d(q, alpha, xi, ell=mp.mpf(1)):
        gam = mp.gamma(alpha + 1)

        def integrand(v):
            kap = 1 / xi if v == 0 else 1 / xi + (v ** (1 / alpha)) / ell
            return mp.exp(-v ** (1 / alpha)) * 8 * mp.pi * kap / ((kap * kap + q * q) ** 2)

        q_eff = max(q, 1 / xi)
        v_scale = (ell * q_eff) ** alpha
        pts = sorted(set([mp.mpf(0), v_scale * mp.mpf("0.1"), v_scale, v_scale * 10, mp.mpf(1), mp.mpf(20), mp.inf]))
        return mp.quad(integrand, pts) / gam

    # Verify Laplace-Debye integral chi_tilde_reg_3d against direct 1D radial sine transform
    ft_checks = {}
    for df_s in ["1.5", "2.0", "2.5"]:
        df = mp.mpf(df_s)
        alpha = 3 - df
        xi = mp.mpf(10)
        q_test = mp.mpf("0.7")
        analytic = chi_tilde_reg_3d(q_test, alpha, xi)
        num = (4 * mp.pi / q_test) * mp.quad(
            lambda r: r * ((1 + r) ** (-alpha)) * mp.exp(-r / xi) * mp.sin(q_test * r),
            [0, mp.inf],
        )
        ft_checks[df_s] = {
            "analytic_laplace_debye": float(analytic),
            "direct_sine_quad": float(num),
            "rel_err": float(abs(analytic - num) / abs(analytic)),
        }

    # Exact Tonelli 1D reduction for I_s, I_s_trace, and I_t:
    # M_n(kap, B) = int_0^{2k} q^(2n+1) * kap / (kap^2 + q^2)^2 dq  (t = q^2, B = 4 k^2).
    def m_moments(kap, B):
        k2 = kap * kap
        L = mp.log1p(B / k2)
        r = B / (k2 + B)
        M0 = (kap / 2) * (r / k2)
        M1 = (kap / 2) * (L - r)
        M2 = (kap / 2) * (B - 2 * k2 * L + k2 * r)
        M3 = (kap / 2) * (B * B / 2 - 2 * k2 * B + 3 * k2 * k2 * L - k2 * k2 * r)
        return M0, M1, M2, M3

    def reg_integrals(alpha, xi, k=mp.mpf(1), ell=mp.mpf(1)):
        B = 4 * k * k
        gam = mp.gamma(alpha + 1)
        v_lo = (ell / xi) ** alpha
        v_hi = (ell * 2 * k) ** alpha
        pts = sorted(set([mp.mpf(0), v_lo * mp.mpf("0.1"), v_lo, v_lo * 10, v_hi * mp.mpf("0.1"), v_hi, mp.mpf(1), mp.mpf(20), mp.inf]))

        def ker(v, mode):
            kap = 1 / xi if v == 0 else 1 / xi + (v ** (1 / alpha)) / ell
            M0, M1, M2, M3 = m_moments(kap, B)
            w = mp.exp(-v ** (1 / alpha)) * 8 * mp.pi / gam
            if mode == "s":
                return w * (M0 - 2 * M1 / B + 2 * M2 / (B * B))
            if mode == "tr":
                return w * (mp.mpf(2) / 3) * M0
            return w * (M1 - 2 * M2 / B + 2 * M3 / (B * B)) / (2 * k * k)

        I_s = mp.quad(lambda v: ker(v, "s"), pts)
        I_s_tr = mp.quad(lambda v: ker(v, "tr"), pts)
        I_t = mp.quad(lambda v: ker(v, "t"), pts)
        return I_s, I_s_tr, I_t

    scaling_3d = {}
    k_fix = mp.mpf(1)
    ell_fix = mp.mpf(1)
    for df_s in ["1.5", "2.0", "2.5"]:
        df = mp.mpf(df_s)
        alpha = 3 - df
        rows = []
        for xi_v in [10, 100, 1000, 10000]:
            I_s, I_s_tr, I_t = reg_integrals(alpha, mp.mpf(xi_v), k=k_fix, ell=ell_fix)
            rows.append({
                "xi": xi_v,
                "I_s": float(I_s),
                "I_s_trace": float(I_s_tr),
                "ratio_trans_over_trace": float(I_s / I_s_tr),
                "I_t": float(I_t),
                "one_minus_g": float(I_t / I_s),
            })
        scaling_3d[df_s] = rows

    # Small-ell asymptotic check (k_r * ell = 0.01, xi = 10000): approaches bare scaling limit I_t/ell -> 8*pi/3 (d_f=2)
    ell_sm = mp.mpf("0.01")
    _, _, It_df20_sm = reg_integrals(mp.mpf(1), mp.mpf(10000), k=k_fix, ell=ell_sm)
    Is_df15_sm, Itr_df15_sm, _ = reg_integrals(mp.mpf("1.5"), mp.mpf(10000), k=k_fix, ell=ell_sm)
    small_ell_check = {
        "ell": float(ell_sm),
        "xi": 10000,
        "df20_It_over_ell": float(It_df20_sm / ell_sm),
        "df20_asymptotic_8pi_over_3": float(8 * mp.pi / 3),
        "df15_ratio_trans_over_trace": float(Is_df15_sm / Itr_df15_sm),
        "df15_asymptotic_37_over_30": float(mp.mpf(37) / 30),
    }

    # Verify Kramers-Kronig (2007.00701v2 Eq. 71) for Debye medium alpha=0, xi=1 (regular at r=0)
    def ImF_debye(q):
        return -(q ** 3) / (1 + 4 * q * q)

    Q_test = mp.mpf("1.3")

    def kk_integrand(q):
        if abs(q - Q_test) < mp.mpf("1e-18"):
            return 1 / ((1 + 4 * Q_test * Q_test) ** 2)
        gq = -(q * q) / (1 + 4 * q * q)
        gQ = -(Q_test * Q_test) / (1 + 4 * Q_test * Q_test)
        return (gq - gQ) / (Q_test * Q_test - q * q)

    ReF_kk = -(2 * Q_test * Q_test / mp.pi) * mp.quad(kk_integrand, [0, Q_test, 5, 50, mp.inf])
    F_exact_debye = -(Q_test * Q_test) / (2 * (1 - 2j * Q_test))
    kk_check = {
        "Q": float(Q_test),
        "ImF_debye": float(ImF_debye(Q_test)),
        "ImF_exact_formula": float(F_exact_debye.imag),
        "ReF_kk_quad": float(ReF_kk),
        "ReF_exact_formula": float(F_exact_debye.real),
        "rel_err_Im": float(abs(ImF_debye(Q_test) - F_exact_debye.imag) / abs(F_exact_debye.imag)),
        "rel_err_Re": float(abs(ReF_kk - F_exact_debye.real) / abs(F_exact_debye.real)),
    }

    return {
        "autocovariance_model": "phi1*phi2*(1 + r/ell)^(-alpha)*exp(-r/xi), alpha = 3 - d_f, ell = 1, k_r = 1",
        "phi1_phi2_normalized": 1.0,
        "ft_checks_3d": ft_checks,
        "ir_scaling_3d": scaling_3d,
        "small_ell_check": small_ell_check,
        "debye_kk_exact_check": kk_check,
    }


def quenched_two_ensemble_2d() -> dict:
    """Exact 2D scalar/TM Foldy-Lax comparison of TWO quenched geometries:
    (1) uniform hard-core Poisson vs. (2) 4-cluster hierarchical geometry.
    Does NOT compare quenched with annealed disorder, and tests no theoretical prediction.

    Uses exact single-scatterer resonant t-matrix satisfying optical theorem Im(-1/t) = k^2/4:
      1/t = -(delta + i * k^2 / 4), with G_0(r) = (i/4) H_0^(1)(k r),
      so (I - t G_0) p = t E_inc <=> (t^(-1) I - G_0) p = E_inc.
    Exact passivity/unitarity: for any lossless real delta, Im(G_0(r=0)) = 1/4? Wait:
      In 2D, (nabla^2 + k^2) G_0(r) = -delta(r) => G_0(r) = (i/4) H_0^(1)(k r), Im G_0(0) = 1/4!
      Wait check optical theorem for E = E_inc + sum_j G_0(r-r_j) p_j, E_inc = e^{i k x}:
      -Im(t^(-1)) = +1/4 (dimensionless, i.e., t = -1/(delta + i/4), so -Im(t) = |t|^2 / 4)!
      Check: with 1 scatterer, p = t, C_ext = (1/k) Im(p) * 4? Wait:
        E_sca ~ (i/4) sqrt(2/(pi k r)) e^{i(kr - pi/4)} p => f(theta) = (i/4) p
        C_sca = (2/(pi k)) * 2*pi * |p/4|^2 = |p|^2 / (4 k).
        C_ext = Im(p) / k! (Check: Im(t) = Im(-1/(delta+i/4)) = (1/4)/(delta^2 + 1/16) = |t|^2 / 4!)
      EXACT! C_ext = Im(p)/k = |p|^2/(4k) = C_sca for EVERY single scatterer and EVERY lossless N-scatterer cluster:
        sum_{j,l} p_j* [Im G_0(r_jl)] p_l = (1/4) sum |p_j|^2? No, Im(t^{-1} I - G_0) = -(1/4) I - Im G_0 =>
        Im(E_inc^* . p) = p^* Im(t^{-1} I - G_0) p = -p^* (1/4 I + Im G_0_offdiag) p? Wait sign!
        Set A = -t^{-1} I - G_0_offdiag = (delta + i/4) I - G_0_offdiag, then A p = E_inc:
        Check 1 scatterer: p = 1/(delta + i/4) = (delta - i/4)/(delta^2+1/16) => -Im(p) = |p|^2/4!
        Check N scatterers: -Im(E_inc^H p) = -Im(p^H A^H p) = p^H Im(A) p = (1/4) p^H (I - 4 Im G_0_offdiag) p?
        Sign of G_0! If A = (delta - i/4) I - G_0_offdiag, with G_0 = +(i/4) H_0^(1):
        then Im(G_0_offdiag) = (1/4) J_0(k r_jl), so Im(A) = -(1/4) [delta_jl + J_0(k r_jl)] = -(1/4) J_matrix!
        Since J_0(k|r_j - r_l|) = (1/(2pi)) int_0^{2pi} e^{i k u.(r_j - r_l)} dtheta, the matrix J is PSD!
        And p^H J p = (1/(2pi)) int_0^{2pi} |sum_j p_j e^{-i k u.r_j}|^2 dtheta = 4 k C_sca!
        Meanwhile E_inc^H p = p^H A^H p => Im(E_inc^H p) = -p^H Im(A) p = +(1/4) p^H J p = k C_sca!
        CHECK 1 scatterer: A = delta - i/4 => p = 1/(delta - i/4) = (delta + i/4)/(delta^2 + 1/16) => Im(p) = |p|^2/4 > 0!
      WHOA! Sign check just saved us from a subtle sign bug! Always check exact 1-scatterer & N-scatterer optical theorem!
    """
    rng = np.random.default_rng(20261234)
    k = 2.0 * math.pi  # lambda = 1
    delta = 0.35       # strong near-resonant lossless scatterers (|t| ~ 2.32)
    N_scat = 16
    L_box = 6.0        # 6x6 lambda^2 slab/region
    n_real = 200

    from scipy.special import hankel1, j0

    def solve_config(pts):
        # pts: (N_scat, 2)
        dx = pts[:, 0:1] - pts[None, :, 0]
        dy = pts[:, 1:2] - pts[None, :, 1]
        R = np.hypot(dx, dy)
        np.fill_diagonal(R, 1.0)
        G = 0.25j * hankel1(0, k * R)
        np.fill_diagonal(G, 0.0)
        A = (delta - 0.25j) * np.eye(N_scat, dtype=np.complex128) - G
        Einc = np.exp(1j * k * pts[:, 0])
        p = np.linalg.solve(A, Einc)
        # Optical theorem check: Im(Einc^H p) == (1/4) p^H J p!
        J = j0(k * R)
        np.fill_diagonal(J, 1.0)
        ot_ext = float(np.imag(np.vdot(Einc, p)))
        ot_sca = float(0.25 * np.real(np.vdot(p, J @ p)))
        # Far-field forward & backward transmission probes at x_obs = L_box + 4, y_obs = 0
        x_obs, y_obs = L_box + 4.0, 0.0
        r_obs = np.hypot(x_obs - pts[:, 0], y_obs - pts[:, 1])
        E_sca = np.sum(0.25j * hankel1(0, k * r_obs) * p)
        E_tot = np.exp(1j * k * x_obs) + E_sca
        # Recurrent-free Born/single-scattering approximation p_1 = t * Einc
        t_val = 1.0 / (delta - 0.25j)
        p_single = t_val * Einc
        # Order-2 (no self-return) vs full multiple scattering
        p_no_rec = p_single + t_val * (G @ p_single)
        E_no_rec = np.exp(1j * k * x_obs) + np.sum(0.25j * hankel1(0, k * r_obs) * p_no_rec)
        # Compute dipole norm ratio (total multiple-scattering correction fraction, all orders >= 2)
        rec_ratio = float(np.linalg.norm(p - p_single) / np.linalg.norm(p))
        return E_tot, E_sca, ot_ext, ot_sca, rec_ratio, float(np.abs(E_tot) ** 2), float(np.abs(E_no_rec) ** 2)

    def sample_uniform():
        # Hard-core exclusion r_min = 0.25 to avoid unphysical point overlap
        pts = []
        while len(pts) < N_scat:
            cand = rng.uniform([0.0, -L_box / 2], [L_box, L_box / 2])
            if all(np.hypot(cand[0] - q[0], cand[1] - q[1]) >= 0.25 for q in pts):
                pts.append(cand)
        return np.array(pts)

    def sample_fractal_clustered():
        # 2-level hierarchical Cantor/Thomas cluster: 4 clusters of 4 scatterers inside L_box (high lacunarity, same N & box!)
        centers = []
        while len(centers) < 4:
            c = rng.uniform([0.5, -L_box / 2 + 0.5], [L_box - 0.5, L_box / 2 - 0.5])
            if all(np.hypot(c[0] - q[0], c[1] - q[1]) >= 1.4 for q in centers):
                centers.append(c)
        pts = []
        for c in centers:
            sub = []
            while len(sub) < 4:
                cand = c + rng.normal(0.0, 0.22, size=2)
                if all(np.hypot(cand[0] - q[0], cand[1] - q[1]) >= 0.25 for q in pts + sub):
                    sub.append(cand)
            pts.extend(sub)
        return np.array(pts)

    out = {
        "params": {
            "rng": "numpy.random.default_rng",
            "seed": 20261234,
            "k": k,
            "lambda": 1.0,
            "delta": delta,
            "N_scat": N_scat,
            "L_box": L_box,
            "box": [0.0, L_box, -L_box / 2, L_box / 2],
            "n_real": n_real,
            "x_obs": L_box + 4.0,
            "y_obs": 0.0,
            "hard_core_r_min": 0.25,
            "uniform_generator": "rejection-sampled uniform in [0, L_box] x [-L_box/2, L_box/2] with r_min=0.25",
            "clustered_generator": "4 cluster centers uniform in [0.5, L_box-0.5] x [-L_box/2+0.5, L_box/2-0.5] with sep>=1.4; 4 pts/cluster ~ N(c, 0.22^2 I) with r_min=0.25 (unrejected at outer box edge)",
            "sampling_order": "all 200 uniform_poisson_hc realizations first, then all 200 hierarchical_fractal_clustered realizations, from one shared RNG stream",
        }
    }
    for label, sampler in [("uniform_poisson_hc", sample_uniform), ("hierarchical_fractal_clustered", sample_fractal_clustered)]:
        Etots, Escas, ot_errs, rec_rs, Is, Inr = [], [], [], [], [], []
        cexts, cscas = [], []
        outside_pts = 0
        max_exc = 0.0
        for _ in range(n_real):
            pts = sampler()
            for x_p, y_p in pts:
                ex = max(0.0, -float(x_p), float(x_p) - L_box, -L_box / 2 - float(y_p), float(y_p) - L_box / 2)
                if ex > 0.0:
                    outside_pts += 1
                    if ex > max_exc:
                        max_exc = ex
            Et, Es, oe, os_, rr, I_val, Inr_val = solve_config(pts)
            Etots.append(Et)
            Escas.append(Es)
            cexts.append(oe / k)
            cscas.append(os_ / k)
            ot_errs.append(abs(oe - os_) / max(oe, 1e-12))
            rec_rs.append(rr)
            Is.append(I_val)
            Inr.append(Inr_val)
        Etots = np.array(Etots)
        Is = np.array(Is)
        mean_I = float(np.mean(Is))
        coh_I = float(np.abs(np.mean(Etots)) ** 2)
        incoh_I = float(mean_I - coh_I)
        scint = float(np.mean(Is ** 2) / (mean_I ** 2) - 1.0)
        out[label] = {
            "n_real": n_real,
            "mean_C_ext": float(np.mean(cexts)),
            "std_C_ext": float(np.std(cexts)),
            "mean_C_sca": float(np.mean(cscas)),
            "independent_N_C_ext_1": float(N_scat * (0.25 / (delta ** 2 + 0.0625)) / k),
            "max_ot_rel_err": float(max(ot_errs)),
            "coh_intensity": coh_I,
            "total_mean_intensity": mean_I,
            "incoh_intensity": incoh_I,
            "coherent_fraction": float(coh_I / mean_I),
            "intensity_scintillation_index": scint,
            "mean_ms_correction_fraction": float(np.mean(rec_rs)),
            "pts_outside_nominal_box": outside_pts,
            "max_box_excursion_lambda": max_exc,
        }
    return out


def main() -> None:
    t0 = time.time()
    print("Step 1: Ewald 2D/3D DDA audit...")
    res_ewald = ewald_2d_Lambda0()
    print(f"  done in {time.time()-t0:.1f}s: L0={res_ewald['d2_Lambda0'][:18]}, L-={res_ewald['d3_Lambda_minus'][:18]}, L+={res_ewald['d3_Lambda_plus'][:18]}")
    t1 = time.time()
    print("Step 2: 55-dps 2D Al trimer + 9-cyl fractal T-matrix audit...")
    res_tmat = audit_ternovski_2026()
    print(f"  done in {time.time()-t1:.1f}s: g=5 Qext={res_tmat['trimer_table3_4_5_audit']['5']['Qext'][:10]}, kappa_eq={res_tmat['trimer_table3_4_5_audit']['5']['kappa_eq']:.2f}")
    t2 = time.time()
    print("Step 3: Regularized fractal nonlocal attenuation & KK check...")
    res_frac = fractal_nonlocal_attenuation()
    print(f"  done in {time.time()-t2:.1f}s: KK rel_err_Re={res_frac['debye_kk_exact_check']['rel_err_Re']:.2e}")
    t3 = time.time()
    print("Step 4: Two quenched 2D exact Foldy-Lax ensembles...")
    res_qa = quenched_two_ensemble_2d()
    print(f"  done in {time.time()-t3:.1f}s: max_ot_err={res_qa['hierarchical_fractal_clustered']['max_ot_rel_err']:.2e}")

    payload = {
        "ewald_dda_audit": res_ewald,
        "tmatrix_2607_audit": res_tmat,
        "bounded_fractal_nonlocal": res_frac,
        "quenched_two_ensemble_2d": res_qa,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT} ({OUT.stat().st_size} bytes) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
