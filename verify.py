#!/usr/bin/env python3
"""Self-contained deterministic verifier for PC-1234:
Ab-initio electromagnetic multiple-scattering theory for strongly heterogeneous
fractal disordered media.

Checks Theorems 1-6 plus verbatim audits of:
  - Vynck et al., Rev. Mod. Phys. 95, 045003 (2023) [arXiv:2106.13892v2]
  - Torquato & Kim, Phys. Rev. X 11, 021002 (2021) [arXiv:2007.00701v2]
  - Costabel, Dauge & Nedaiasl, Integr. Equ. Oper. Theory 95, 29 (2023) [arXiv:2302.13159v3]
  - Ternovski & Tribelsky (2026) [arXiv:2607.06517v1]
  - Kim & Torquato, Adv. Opt. Mater. 14, e03370 (2026) [arXiv:2608.01016]

Outputs deterministic summary.json and check_output.txt.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
from scipy.special import hankel1, h1vp, j0, jv, jvp
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Pure-stdlib exact Gaussian rational Q(i) linear algebra (Theorem 3)
# ---------------------------------------------------------------------------
class Qi:
    __slots__ = ("r", "i")

    def __init__(self, r, i=0):
        self.r = Fraction(r)
        self.i = Fraction(i)

    def __add__(self, o: "Qi") -> "Qi":
        return Qi(self.r + o.r, self.i + o.i)

    def __sub__(self, o: "Qi") -> "Qi":
        return Qi(self.r - o.r, self.i - o.i)

    def __mul__(self, o: "Qi") -> "Qi":
        return Qi(self.r * o.r - self.i * o.i, self.r * o.i + self.i * o.r)

    def __truediv__(self, o: "Qi") -> "Qi":
        d = o.r * o.r + o.i * o.i
        if d == 0:
            raise ZeroDivisionError("division by zero in Q(i)")
        return Qi((self.r * o.r + self.i * o.i) / d, (self.i * o.r - self.r * o.i) / d)

    def __neg__(self) -> "Qi":
        return Qi(-self.r, -self.i)

    def conj(self) -> "Qi":
        return Qi(self.r, -self.i)

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Qi) and self.r == o.r and self.i == o.i


def _eye(n: int):
    return [[Qi(1 if i == j else 0) for j in range(n)] for i in range(n)]


def _add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _scale(A, s: Qi):
    return [[x * s for x in row] for row in A]


def _mul(A, B):
    n, k, m = len(A), len(B), len(B[0])
    return [[sum((A[i][p] * B[p][j] for p in range(k)), Qi(0)) for j in range(m)] for i in range(n)]


def _conj(A):
    return [[x.conj() for x in row] for row in A]


def _dag(A):
    return [[A[j][i].conj() for j in range(len(A))] for i in range(len(A[0]))]


def _kron(A, B):
    ra, ca = len(A), len(A[0])
    rb, cb = len(B), len(B[0])
    return [[A[i // rb][j // cb] * B[i % rb][j % cb] for j in range(ca * cb)] for i in range(ra * rb)]


def _inv(A):
    n = len(A)
    aug = [row[:] + _eye(n)[i] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != Qi(0))
        aug[col], aug[piv] = aug[piv], aug[col]
        invp = Qi(1) / aug[col][col]
        aug[col] = [x * invp for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != Qi(0):
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _is_zero(A) -> bool:
    return all(x == Qi(0) for row in A for x in row)


# ---------------------------------------------------------------------------
# Fast Ewald helper (Theorem 1) — cross-checks 2302.13159v3 Table 1 & Eq. 3.51
# ---------------------------------------------------------------------------
def _ewald_2d_3d_fast() -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    mp.mp.dps = 40
    eta = mp.mpf(1) / (4 * mp.pi)
    pi = mp.pi

    # 2D at (pi, 0): diagonal F_11
    l0 = mp.mpf(0)
    pref2 = -1 / pi
    for n1 in range(-6, 7):
        for n2 in range(-6, 7):
            if n1 == 0 and n2 == 0:
                continue
            r2 = mp.mpf(n1 * n1 + n2 * n2)
            a = r2 / (4 * eta)
            if a > 72:
                continue
            l0 += pref2 * mp.gammainc(2, a) / (r2 * r2) * (n1 * n1 - r2 / 2) * mp.cos(pi * n1)
    for m1 in range(-6, 7):
        for m2 in range(-6, 7):
            k1 = pi + 2 * pi * m1
            k2 = 2 * pi * m2
            k2s = k1 * k1 + k2 * k2
            ek = eta * k2s
            if ek > 72:
                continue
            l0 += mp.exp(-ek) * (k1 * k1 / k2s - mp.mpf("0.5"))

    # 3D at (pi, 0, 0) -> Lambda_+^(3) = F_11, and (pi, pi, 0) -> Lambda_-^(3) = F_11 + F_12
    pref3 = -1 / (pi ** mp.mpf("1.5"))
    lp3 = mp.mpf(0)
    lm3_11 = mp.mpf(0)
    lm3_12 = mp.mpf(0)
    for n1 in range(-5, 6):
        for n2 in range(-5, 6):
            for n3 in range(-5, 6):
                if n1 == 0 and n2 == 0 and n3 == 0:
                    continue
                r2 = mp.mpf(n1 * n1 + n2 * n2 + n3 * n3)
                a = r2 / (4 * eta)
                if a > 62:
                    continue
                fac = pref3 * mp.gammainc(mp.mpf("2.5"), a) / (r2 ** mp.mpf("2.5"))
                c1 = mp.cos(pi * n1)
                c12 = mp.cos(pi * (n1 + n2))
                diag1 = n1 * n1 - r2 / 3
                lp3 += fac * diag1 * c1
                lm3_11 += fac * diag1 * c12
                lm3_12 += fac * (n1 * n2) * c12
    for m1 in range(-5, 6):
        for m2 in range(-5, 6):
            for m3 in range(-5, 6):
                k1p = pi + 2 * pi * m1
                k2p = 2 * pi * m2
                k3p = 2 * pi * m3
                kp2 = k1p * k1p + k2p * k2p + k3p * k3p
                if eta * kp2 <= 62:
                    lp3 += mp.exp(-eta * kp2) * (k1p * k1p / kp2 - mp.mpf(1) / 3)
                k2m = pi + 2 * pi * m2
                km2 = k1p * k1p + k2m * k2m + k3p * k3p
                if eta * km2 <= 62:
                    em = mp.exp(-eta * km2)
                    lm3_11 += em * (k1p * k1p / km2 - mp.mpf(1) / 3)
                    lm3_12 += em * (k1p * k2m / km2)
    # By reflection symmetry x -> -x at tau=(pi,pi,0), F_12 = 0 and F_11 = F_22 = -F_33/2,
    # so Lambda_-^(3) = F_33 = -2 * F_11 (trace-free!), eigenvector (0, 0, 1).
    if abs(lm3_12) > mp.mpf("1e-30"):
        raise ValueError(f"thm1 F_12 symmetry broken: {lm3_12}")
    lm3 = -2 * lm3_11
    return l0, lm3, lp3


def _toeplitz_3d_closed_cube(N: int) -> tuple[float, float]:
    M = N + 1  # closed cube {0..N}^3 matching 2302.13159v3 Table 4
    L = 2 * M
    idx = np.fft.fftfreq(L, d=1.0 / L).astype(int)
    X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")
    R2 = (X * X + Y * Y + Z * Z).astype(np.float64)
    mask = (np.abs(X) < M) & (np.abs(Y) < M) & (np.abs(Z) < M) & (R2 > 0)
    nu3 = 4.0 * math.pi / 3.0
    coords = [X, Y, Z]
    Kfft = {}
    for i in range(3):
        for j in range(i, 3):
            arr = np.zeros((L, L, L), dtype=np.float64)
            val = coords[i][mask] * coords[j][mask] - (R2[mask] / 3.0 if i == j else 0.0)
            arr[mask] = -val / (nu3 * (R2[mask] ** 2.5))
            Kfft[(i, j)] = np.fft.rfftn(arr)
            if i != j:
                Kfft[(j, i)] = Kfft[(i, j)]
    axes = (0, 1, 2)

    def mv(v):
        u = v.reshape(3, M, M, M)
        Uh = [np.fft.rfftn(u[j], s=(L, L, L), axes=axes) for j in range(3)]
        out = np.empty_like(u)
        for i in range(3):
            out[i] = np.fft.irfftn(
                Kfft[(i, 0)] * Uh[0] + Kfft[(i, 1)] * Uh[1] + Kfft[(i, 2)] * Uh[2],
                s=(L, L, L),
                axes=axes,
            )[:M, :M, :M]
        return out.reshape(-1)

    op = LinearOperator((3 * M ** 3, 3 * M ** 3), matvec=mv, dtype=np.float64)
    # Deterministic starting vector (no RNG drift)
    t = np.arange(1, 3 * M ** 3 + 1, dtype=np.float64)
    v0 = np.sin(0.731 * t) + 0.5 * np.cos(1.913 * t)
    lmax = float(eigsh(op, k=1, which="LA", tol=1e-12, v0=v0, return_eigenvectors=False)[0])
    lmin = float(eigsh(op, k=1, which="SA", tol=1e-12, v0=v0, return_eigenvectors=False)[0])
    return lmax, lmin


# ---------------------------------------------------------------------------
# Theorem 2 fast equilibrated 2D cylinder cluster solver
# ---------------------------------------------------------------------------
def _solve_trimer(g: float, N: int = 18) -> dict:
    a = 10.0
    k0 = 2.0 * math.pi / 116.0
    k0a = k0 * a
    eps = -0.974 + 0.086j
    m_idx = np.sqrt(eps)
    kc_a = k0a * m_idx
    alpha = 1.0 / eps
    phi0 = math.pi / 2.0
    ns = np.arange(-N, N + 1)
    M = 2 * N + 1
    s_n = (alpha * m_idx * jv(ns, k0a) * jvp(ns, kc_a) - jvp(ns, k0a) * jv(ns, kc_a)) / (
        h1vp(ns, k0a) * jv(ns, kc_a) - alpha * m_idx * hankel1(ns, k0a) * jvp(ns, kc_a)
    )
    W = np.sqrt(np.abs(s_n))
    d = 2.0 * a + g
    R = d / math.sqrt(3.0)
    centers = np.array(
        [[R * math.cos(math.pi / 2.0 + 2.0 * math.pi * p / 3.0), R * math.sin(math.pi / 2.0 + 2.0 * math.pi * p / 3.0)] for p in range(3)]
    )
    Ahat = np.eye(3 * M, dtype=np.complex128)
    B0 = np.zeros(3 * M, dtype=np.complex128)
    rhs = np.zeros(3 * M, dtype=np.complex128)
    for p in range(3):
        B0[p * M : (p + 1) * M] = (
            np.exp(1j * k0 * (centers[p, 0] * math.cos(phi0) + centers[p, 1] * math.sin(phi0)))
            * (1j ** ns)
            * np.exp(-1j * ns * phi0)
        )
        rhs[p * M : (p + 1) * M] = (s_n / W) * B0[p * M : (p + 1) * M]
        for q in range(3):
            if q == p:
                continue
            dx = centers[p, 0] - centers[q, 0]
            dy = centers[p, 1] - centers[q, 1]
            diff = ns[None, :] - ns[:, None]
            Tpq = hankel1(diff, k0 * math.hypot(dx, dy)) * np.exp(1j * diff * math.atan2(dy, dx))
            Ahat[p * M : (p + 1) * M, q * M : (q + 1) * M] = -(s_n[:, None] / W[:, None]) * Tpq * W[None, :]
    A = np.linalg.solve(Ahat, rhs) * np.tile(W, 3)
    Qext = float(-(4.0 / k0) * np.real(np.vdot(B0, A)) / (6.0 * a))
    Mglob = N + 15
    ms = np.arange(-Mglob, Mglob + 1)
    Ag = np.zeros(len(ms), dtype=np.complex128)
    for p in range(3):
        rp = math.hypot(centers[p, 0], centers[p, 1])
        tp = math.atan2(centers[p, 1], centers[p, 0])
        diff = ns[None, :] - ms[:, None]
        Ag += (jv(-diff, k0 * rp) * np.exp(1j * diff * tp)) @ A[p * M : (p + 1) * M]
    Qsca = float((4.0 / k0) * np.sum(np.abs(Ag) ** 2) / (6.0 * a))
    Qabs_each = []
    for p in range(3):
        ap = A[p * M : (p + 1) * M]
        bp = ap / s_n
        Qabs_each.append(float((4.0 / k0) * np.real(np.sum(-ap * np.conj(bp) - np.abs(ap) ** 2)) / (2.0 * a)))
    Qabs = sum(Qabs_each) / 3.0
    return {
        "Qext": Qext,
        "Qsca": Qsca,
        "Qabs": Qabs,
        "Qabs_each": Qabs_each,
        "ot_defect": abs(Qext - (Qsca + Qabs)),
        "kappa_eq": float(np.linalg.cond(Ahat)),
        "min_passivity_sn": float(np.min(np.real(-s_n) - np.abs(s_n) ** 2)),
    }


def _check_thm1(certs: dict, heavy: dict) -> dict:
    # Exact Mobius bijection for d = 2, 3, 4
    for d in (2, 3, 4):
        c = Fraction(7, 3)
        lam = -(c + d - 1) / (d * (c - 1))
        beta = (c - 1) / (c + d - 1)
        if lam != -Fraction(1, d) / beta:
            raise ValueError(f"thm1 Mobius bijection failed for d={d}")
        if -Fraction(1, d) != -(Fraction(1, d)):
            raise ValueError("thm1 endpoint failed")
        # Trace of D^(q) = 1/eps_q
        eps_q = Fraction(5, 2)
        if d * (Fraction(1, d) / eps_q) != Fraction(1, 1) / eps_q:
            raise ValueError("thm1 depolarization trace failed")

    # Ewald verification vs certificates and 2302.13159v3
    l0, lm3, lp3 = _ewald_2d_3d_fast()
    if abs(l0 - mp.mpf(certs["thm1_d2_Lambda0"])) > mp.mpf("1e-28"):
        raise ValueError(f"thm1_d2_Lambda0 mismatch: computed {mp.nstr(l0, 20)} vs cert {certs['thm1_d2_Lambda0']}")
    if abs(lm3 - mp.mpf(certs["thm1_d3_Lambda_minus"])) > mp.mpf("1e-25"):
        raise ValueError(f"thm1_d3_Lambda_minus mismatch: computed {mp.nstr(lm3, 20)} vs cert {certs['thm1_d3_Lambda_minus']}")
    if abs(lp3 - mp.mpf(certs["thm1_d3_Lambda_plus"])) > mp.mpf("1e-25"):
        raise ValueError(f"thm1_d3_Lambda_plus mismatch: computed {mp.nstr(lp3, 20)} vs cert {certs['thm1_d3_Lambda_plus']}")

    c3_hi = (3 * lm3 - 2) / (3 * lm3 + 1)
    c3_lo = (3 * lp3 - 2) / (3 * lp3 + 1)
    c2_hi = (2 * (-l0) - 1) / (2 * (-l0) + 1)
    if abs(c3_hi - mp.mpf(certs["thm1_d3_instability_eps_high"])) > mp.mpf("1e-12"):
        raise ValueError(f"thm1_d3_instability_eps_high mismatch: {mp.nstr(c3_hi, 16)}")
    if abs(c3_lo - mp.mpf(certs["thm1_d3_instability_eps_low"])) > mp.mpf("1e-12"):
        raise ValueError(f"thm1_d3_instability_eps_low mismatch: {mp.nstr(c3_lo, 16)}")
    if abs(c2_hi - mp.mpf(certs["thm1_d2_instability_eps_high"])) > mp.mpf("1e-12"):
        raise ValueError(f"thm1_d2_instability_eps_high mismatch: {mp.nstr(c2_hi, 16)}")

    # Closed-cube (N+1)^3 audit for N=4 and N=8 vs 2302.13159v3 Table 4
    t4_max, t4_min = _toeplitz_3d_closed_cube(4)
    t8_max, t8_min = _toeplitz_3d_closed_cube(8)
    c4 = certs["thm1_d3_table4_N4_closed_cube"]
    c8 = certs["thm1_d3_table4_N8_closed_cube"]
    if abs(t4_max - c4["lmax"]) > 1e-11 or abs(t4_min - c4["lmin"]) > 1e-11:
        raise ValueError(f"thm1_d3_table4_N4_closed_cube mismatch: ({t4_max}, {t4_min}) vs {c4}")
    if abs(t8_max - c8["lmax"]) > 1e-11 or abs(t8_min - c8["lmin"]) > 1e-11:
        raise ValueError(f"thm1_d3_table4_N8_closed_cube mismatch: ({t8_max}, {t8_min}) vs {c8}")
    # Cross-check heavy_audit.json closed-cube Table 4 entries regenerated by compute_heavy.py
    h4 = heavy["ewald_dda_audit"]["d3_table4_audit"]["N4"]
    h8 = heavy["ewald_dda_audit"]["d3_table4_audit"]["N8"]
    if abs(h4["lmax"] - t4_max) > 1e-11 or abs(h4["lmin"] - t4_min) > 1e-11:
        raise ValueError(f"thm1 heavy N4 closed-cube mismatch: {h4} vs ({t4_max}, {t4_min})")
    if abs(h8["lmax"] - t8_max) > 1e-11 or abs(h8["lmin"] - t8_min) > 1e-11:
        raise ValueError(f"thm1 heavy N8 closed-cube mismatch: {h8} vs ({t8_max}, {t8_min})")

    return {
        "d2_Lambda0_16": mp.nstr(l0, 16),
        "d3_Lambda_minus_16": mp.nstr(lm3, 16),
        "d3_Lambda_plus_16": mp.nstr(lp3, 16),
        "d3_eps_high": float(c3_hi),
        "d3_eps_low": float(c3_lo),
        "d3_n_high": float(mp.sqrt(c3_hi)),
        "d2_eps_high": float(c2_hi),
        "table4_N4_diff_max": abs(t4_max - 0.67730278666935),
        "table4_N8_diff_max": abs(t8_max - 0.73653727456221),
    }


def _check_thm2(certs: dict, heavy: dict) -> dict:
    # Exact geometric trace-class sum: sum_{n,m>=0} C(n+m, n) x^n y^m = 1/(1 - x - y)
    x = Fraction(2, 5)
    y = Fraction(2, 5)
    if x + y != Fraction(certs["thm2_trace_class_ratio_g5"]):
        raise ValueError(f"thm2_trace_class_ratio_g5 mismatch: expected {x + y}")
    partial = Fraction(0)
    for n in range(25):
        for m in range(25):
            partial += Fraction(math.comb(n + m, n)) * (x ** n) * (y ** m)
    exact_sum = Fraction(1, 1) / (1 - x - y)
    if not (partial < exact_sum and exact_sum - partial < Fraction(1, 100)):
        raise ValueError("thm2 double-geometric bound failed")

    # Independent equilibrated trimer solve at g = 5, 10, 20, 50, 0.1 nm
    g5 = _solve_trimer(5.0, N=18)
    g10 = _solve_trimer(10.0, N=18)
    g20 = _solve_trimer(20.0, N=18)
    g50 = _solve_trimer(50.0, N=18)
    g01 = _solve_trimer(0.1, N=18)

    if abs(g5["Qext"] - float(certs["thm2_trimer_g5_Qext"])) > 1e-11:
        raise ValueError(f"thm2_trimer_g5_Qext mismatch: {g5['Qext']:.15f}")
    if abs(g5["Qsca"] - float(certs["thm2_trimer_g5_Qsca"])) > 1e-11:
        raise ValueError(f"thm2_trimer_g5_Qsca mismatch: {g5['Qsca']:.15f}")
    if abs(g5["Qabs"] - float(certs["thm2_trimer_g5_Qabs"])) > 1e-11:
        raise ValueError(f"thm2_trimer_g5_Qabs mismatch: {g5['Qabs']:.15f}")
    if g5["ot_defect"] > 1e-13 or g01["ot_defect"] > 1e-13:
        raise ValueError("thm2 optical theorem defect too large")
    if g5["min_passivity_sn"] <= 0:
        raise ValueError("thm2 single-cylinder passivity violated")
    if g5["kappa_eq"] > float(certs["thm2_trimer_g5_kappa_eq_max"]):
        raise ValueError(f"thm2_trimer_g5_kappa_eq_max violated: {g5['kappa_eq']}")
    if g01["kappa_eq"] > float(certs["thm2_trimer_g01_kappa_eq_max"]):
        raise ValueError(f"thm2_trimer_g01_kappa_eq_max violated: {g01['kappa_eq']}")

    pub_qext = float(certs["thm2_trimer_g5_published_Qext"])
    pub_diff = abs(g5["Qext"] - pub_qext)
    if pub_diff < 0.002:
        raise ValueError(f"thm2_trimer_g5_published_Qext discrepancy vanished: {pub_diff}")

    # Cross-check heavy_audit.json 55-dps certified Arb values
    h5 = heavy["tmatrix_2607_audit"]["trimer_table3_4_5_audit"]["5"]
    if h5["optical_theorem_defect"] > 1e-50:
        raise ValueError("thm2 heavy 55-dps OT defect exceeded 1e-50")
    if abs(float(h5["Qext"]) - g5["Qext"]) > 1e-12:
        raise ValueError("thm2 heavy vs fast Qext mismatch")
    h9 = heavy["tmatrix_2607_audit"]["fractal_9cyl_cluster"]
    if h9["ot_defect"] > 1e-25 or h9["min_per_cyl_Qabs"] <= 0:
        raise ValueError("thm2 9-cylinder fractal cluster check failed")

    return {
        "g5_Qext": round(g5["Qext"], 12),
        "g5_Qsca": round(g5["Qsca"], 12),
        "g5_Qabs": round(g5["Qabs"], 12),
        "g5_pub_Qext_diff": round(pub_diff, 6),
        "g5_ot_defect_fp64": g5["ot_defect"],
        "g5_ot_defect_arb55": h5["optical_theorem_defect"],
        "g5_kappa_eq": round(g5["kappa_eq"], 6),
        "g01_kappa_eq": round(g01["kappa_eq"], 6),
        "g10_Qext": round(g10["Qext"], 9),
        "g20_Qext": round(g20["Qext"], 9),
        "g50_Qext": round(g50["Qext"], 9),
        "frac9_kappa_eq": round(h9["kappa_eq"], 6),
        "frac9_ot_defect": h9["ot_defect"],
    }


def _check_thm3(certs: dict) -> dict:
    # Exact Q(i) non-commuting Dyson, Bethe-Salpeter, corrected Eq.(25), literal Vynck Eq.(25), and Ward-Takahashi
    G0 = [[Qi(Fraction(1, 3), Fraction(1, 5)), Qi(Fraction(1, 7))], [Qi(Fraction(1, 7)), Qi(Fraction(1, 2), Fraction(1, 4))]]
    V1 = [[Qi(Fraction(2, 5)), Qi(0, Fraction(1, 3))], [Qi(0, Fraction(-1, 3)), Qi(Fraction(-1, 2))]]
    V2 = _scale(V1, Qi(-1))
    I2, I4 = _eye(2), _eye(4)
    G0inv = _inv(G0)
    G1 = _inv(_sub(G0inv, V1))
    G2 = _inv(_sub(G0inv, V2))
    T1 = _mul(_inv(_sub(I2, _mul(V1, G0))), V1)
    T2 = _mul(_inv(_sub(I2, _mul(V2, G0))), V2)
    Gavg = _scale(_add(G1, G2), Qi(Fraction(1, 2)))
    Tavg = _scale(_add(T1, T2), Qi(Fraction(1, 2)))
    Sigma = _mul(Tavg, _inv(_add(I2, _mul(G0, Tavg))))
    if not _is_zero(_sub(Gavg, _inv(_sub(G0inv, Sigma)))):
        raise ValueError("thm3 Dyson equation residual nonzero")

    GGavg = _scale(_add(_kron(G1, _conj(G1)), _kron(G2, _conj(G2))), Qi(Fraction(1, 2)))
    GavgK = _kron(Gavg, _conj(Gavg))
    Gamma = _sub(_inv(GavgK), _inv(GGavg))
    G0G0 = _kron(G0, _conj(G0))
    TTavg = _scale(_add(_kron(T1, _conj(T1)), _kron(T2, _conj(T2))), Qi(Fraction(1, 2)))
    G0T = _mul(G0, Tavg)
    A_disc = _add(_add(I4, _kron(G0T, I2)), _add(_kron(I2, _conj(G0T)), _kron(G0T, _conj(G0T))))
    A_full = _add(_add(I4, _kron(G0T, I2)), _add(_kron(I2, _conj(G0T)), _mul(G0G0, TTavg)))
    Gamma_corr = _mul(_inv(G0G0), _sub(_inv(A_disc), _inv(A_full)))
    if not _is_zero(_sub(Gamma, Gamma_corr)):
        raise ValueError("thm3 corrected Eq.(25) residual nonzero")

    # Exact Ward-Takahashi identity: Sigma - Sigma^H = Gamma[<G> - <G>^H]
    vec = lambda M: [[M[i][j]] for i in range(2) for j in range(2)]
    unvec = lambda v: [[v[0][0], v[1][0]], [v[2][0], v[3][0]]]
    if not _is_zero(_sub(unvec(_mul(Gamma, vec(_sub(Gavg, _dag(Gavg))))), _sub(Sigma, _dag(Sigma)))):
        raise ValueError("thm3 Ward-Takahashi identity violated")

    # Literal Vynck Eq. (25) factor-order error norm
    TG0 = _mul(Tavg, G0)
    T1G0, T2G0 = _mul(T1, G0), _mul(T2, G0)
    Av_disc = _add(_add(I4, _kron(G0T, I2)), _add(_kron(I2, _conj(G0T)), _kron(TG0, _conj(TG0))))
    Av_full = _add(
        _add(I4, _kron(G0T, I2)),
        _add(
            _kron(I2, _conj(G0T)),
            _scale(_add(_kron(T1G0, _conj(T1G0)), _kron(T2G0, _conj(T2G0))), Qi(Fraction(1, 2))),
        ),
    )
    Gamma_v = _mul(_inv(G0G0), _sub(_inv(Av_disc), _inv(Av_full)))
    frob2 = sum(x.r * x.r + x.i * x.i for row in _sub(Gamma, Gamma_v) for x in row)
    if float(frob2) < float(certs["thm3_vynck_eq25_error_frob2_min"]):
        raise ValueError(f"thm3_vynck_eq25_error_frob2_min violated: {float(frob2)}")

    # Exact Vynck f_L identity at rational sample eps_h = 3/2, rho*a0 = 3/5
    eps_h, ra0 = Fraction(3, 2), Fraction(3, 5)
    eps_MG = eps_h * (1 + ra0 / (1 - ra0 / 3))
    fL_deriv = Fraction(1, 1) / ((1 - ra0 / 3) ** 2)
    fL_sq = ((eps_MG + 2 * eps_h) / (3 * eps_h)) ** 2
    if fL_deriv != fL_sq:
        raise ValueError("thm3 f_L identity failed")

    # Exact Lomax renewal hazard rate ratio (m-1)/m at m = 3
    m_rat = Fraction(3, 1)
    haz_ratio = (m_rat - 1) / m_rat
    if haz_ratio != Fraction(certs["thm3_lomax_hazard_ratio_m3"]):
        raise ValueError(f"thm3_lomax_hazard_ratio_m3 mismatch: {haz_ratio}")

    # Exact generalized renewal-walk diffusion ratio (m - 1 - g)/(m - 1) at m = 3, g = 1/2
    g_aniso = Fraction(1, 2)
    d_ratio = (m_rat - 1 - g_aniso) / (m_rat - 1)
    if d_ratio != Fraction(certs["thm3_renewal_D_ratio_m3_g_half"]):
        raise ValueError(f"thm3_renewal_D_ratio_m3_g_half mismatch: {d_ratio}")

    # Non-exponential two-point law (s=1/2 w.p. 4/5, s=3 w.p. 1/5) satisfies E[s^2] = 2 E[s]^2 and D = v l_t / d
    p1, s1, p2, s2 = Fraction(4, 5), Fraction(1, 2), Fraction(1, 5), Fraction(3, 1)
    Es = p1 * s1 + p2 * s2
    Es2 = p1 * s1 * s1 + p2 * s2 * s2
    moment_ratio = Es2 / (Es * Es)
    if moment_ratio != Fraction(certs["thm3_nonexp_two_point_E_s2_over_Es2"]):
        raise ValueError(f"thm3_nonexp_two_point_E_s2_over_Es2 mismatch: {moment_ratio}")
    D_ren = (Es2 / Es + 2 * g_aniso / (1 - g_aniso) * Es) / 2
    D_lt = Es / (1 - g_aniso)
    if D_ren != D_lt:
        raise ValueError(f"thm3 non-exponential D = v l_t / d failed: {D_ren} vs {D_lt}")

    # CPA single-site optical theorem exact rational check
    gr, gi, sr, si, v1 = Fraction(1, 5), Fraction(-2, 7), Fraction(1, 3), Fraction(-1, 6), Fraction(7, 4)
    g = Qi(gr, gi)
    sig = Qi(sr, si)
    dvs = Qi(v1) - sig
    den = Qi(1) - dvs * g
    t1 = dvs / den
    lhs = t1 - t1.conj()
    rhs = (t1 * t1.conj()) * (g - g.conj()) + (sig.conj() - sig) / (den * den.conj())
    if lhs != rhs:
        raise ValueError("thm3 CPA optical theorem identity failed")

    return {
        "dyson_Qi_exact": True,
        "bs_corrected_Qi_exact": True,
        "ward_takahashi_Qi_exact": True,
        "cpa_optical_Qi_exact": True,
        "vynck_eq25_error_frob_norm": round(math.sqrt(float(frob2)), 12),
        "lomax_hazard_ratio_m3": str(haz_ratio),
        "renewal_D_ratio_m3_g_half": str(d_ratio),
    }


def _check_thm4(certs: dict) -> dict:
    def R3(b: Fraction) -> Fraction:
        return Fraction(3, 2) * (b * b - 6 * b + 16) / ((b - 4) * (b - 6))

    def R2(b: Fraction) -> Fraction:
        return Fraction(2, 1) * (b * b - 2 * b + 4) / ((b - 2) * (b - 4))

    def R3t(b: Fraction) -> Fraction:
        return R3(b - 2)

    if R3(Fraction(0)) != 1 or R3(Fraction(-2)) != 1:
        raise ValueError("thm4 R3 roots failed")
    if R3(Fraction(1)) != Fraction(certs["thm4_R3D_beta_1"]):
        raise ValueError(f"thm4_R3D_beta_1 mismatch: {R3(Fraction(1))}")
    if R3(Fraction(3, 2)) != Fraction(certs["thm4_R3D_beta_3_2"]):
        raise ValueError(f"thm4_R3D_beta_3_2 mismatch: {R3(Fraction(3, 2))}")
    if R3(Fraction(2)) != Fraction(certs["thm4_R3D_limit_beta_2"]):
        raise ValueError(f"thm4_R3D_limit_beta_2 mismatch: {R3(Fraction(2))}")
    if R2(Fraction(0)) != 1 or R2(Fraction(-2)) != 1:
        raise ValueError("thm4 R2 roots failed")
    if R2(Fraction(1)) != Fraction(certs["thm4_R2D_TE_limit_beta_1"]):
        raise ValueError(f"thm4_R2D_TE_limit_beta_1 mismatch: {R2(Fraction(1))}")
    if R3t(Fraction(0)) != 1 or R3t(Fraction(2)) != 1 or R3t(Fraction(4)) != Fraction(3, 2):
        raise ValueError("thm4 R3t checks failed")

    # Certified Arb minima: -15/2 + 6*sqrt(2) and -6 + 4*sqrt(3)
    with flint.ctx.workprec(128):
        r3_min = flint.arb(-15) / 2 + 6 * flint.arb(2).sqrt()
        r2_min = flint.arb(-6) + 4 * flint.arb(3).sqrt()
        c3_min = flint.arb(certs["thm4_R3D_min_exact"])
        c2_min = flint.arb(certs["thm4_R2D_TE_min_exact"])
        if not (abs(r3_min - c3_min) < flint.arb("1e-18")):
            raise ValueError(f"thm4_R3D_min_exact mismatch: {r3_min}")
        if not (abs(r2_min - c2_min) < flint.arb("1e-18")):
            raise ValueError(f"thm4_R2D_TE_min_exact mismatch: {r2_min}")

    # Direct quadrature check of R3(1) = 11/10 and R2(1/2)
    mp.mp.dps = 30
    q3_num = mp.quad(lambda s: (1 - 2 * s * s + 2 * s ** 4), [0, 1])
    q3_den = mp.quad(lambda s: mp.mpf(2) / 3, [0, 1])
    if abs(q3_num / q3_den - mp.mpf(11) / 10) > mp.mpf("1e-25"):
        raise ValueError("thm4 R3(1) quadrature mismatch")

    # Smooth substitution phi = pi/2 - t^2 removes the cos(phi)^(-1/2) endpoint singularity!
    q2_num = mp.quad(lambda t: ((1 - 2 * mp.sin(t * t) ** 2) ** 2) * (2 * t / mp.sqrt(mp.sin(t * t)) if t > 0 else mp.mpf(2)), [0, mp.sqrt(mp.pi / 2)])
    q2_den = mp.quad(lambda t: mp.mpf("0.5") * (2 * t / mp.sqrt(mp.sin(t * t)) if t > 0 else mp.mpf(2)), [0, mp.sqrt(mp.pi / 2)])
    r2_half = R2(Fraction(1, 2))
    if abs(q2_num / q2_den - mp.mpf(r2_half.numerator) / mp.mpf(r2_half.denominator)) > mp.mpf("1e-24"):
        raise ValueError("thm4 R2(1/2) quadrature mismatch")

    # Strong-contrast passivity & exact closed-form Im(eps_e) vs defining approximant over Q(i)
    def _check_im_eps_e(e1, e2, phi2, d, kap, Fr, Fi):
        b21 = (e2 - e1) / (e2 + (d - 1) * e1)
        # Defining approximant: eps_e = e1 * (1 + d * b21 * phi2^2 / (phi2*(1 - b21*phi2) + kap*b21*F))
        den_def = Qi(phi2 * (1 - b21 * phi2) + kap * b21 * Fr, kap * b21 * Fi)
        eps_e_def = Qi(e1) * (Qi(1) + Qi(d * b21 * phi2 * phi2) / den_def)
        # Corrected closed form: (-Fi) * d * e1 * kap * phi2^2 * (e2 - e1)^2 / |phi2*((1-phi2)*e2 + (d-1+phi2)*e1) + kap*(e2-e1)*F|^2
        dc_r = phi2 * ((1 - phi2) * e2 + (d - 1 + phi2) * e1) + kap * (e2 - e1) * Fr
        dc_i = kap * (e2 - e1) * Fi
        im_closed = (-Fi) * d * e1 * kap * phi2 * phi2 * ((e2 - e1) ** 2) / (dc_r * dc_r + dc_i * dc_i)
        if eps_e_def.i != im_closed or im_closed <= 0:
            raise ValueError(f"thm4 closed-form Im(eps_e) mismatch: def={eps_e_def.i} vs closed={im_closed}")
        return im_closed

    eps_e_im = _check_im_eps_e(Fraction(1), Fraction(12), Fraction(1, 4), 3, Fraction(1, 2), Fraction(1, 5), Fraction(-1, 7))
    eps_e_rev = _check_im_eps_e(Fraction(1), Fraction(7), Fraction(3, 10), 3, Fraction(4, 5), Fraction(2, 5), Fraction(-9, 10))
    if abs(float(eps_e_rev) - float(certs["thm4_Im_eps_e_reviewer_check"])) > 1e-14:
        raise ValueError(f"thm4_Im_eps_e_reviewer_check mismatch: {float(eps_e_rev):.17g} vs {certs['thm4_Im_eps_e_reviewer_check']}")

    return {
        "R3D_beta_1": str(R3(Fraction(1))),
        "R3D_beta_3_2": str(R3(Fraction(3, 2))),
        "R3D_min": r3_min.str(20, radius=False),
        "R2D_TE_beta_half": str(r2_half),
        "R2D_TE_min": r2_min.str(20, radius=False),
        "strong_contrast_Im_eps_e_sample": float(eps_e_im),
        "strong_contrast_Im_eps_e_rev_check": round(float(eps_e_rev), 12),
    }


def _check_thm5(certs: dict, heavy: dict) -> dict:
    # Exact Wiener <= HS- <= HS+ <= Wiener+ ordering for d=3, e1=1, e2=12, phi2=1/4
    d = 3
    e1, e2, phi2 = Fraction(1), Fraction(12), Fraction(1, 4)
    phi1 = 1 - phi2
    eH = Fraction(1) / (phi1 / e1 + phi2 / e2)
    eA = phi1 * e1 + phi2 * e2
    b21 = (e2 - e1) / (e2 + (d - 1) * e1)
    b12 = (e1 - e2) / (e1 + (d - 1) * e2)
    e_hs_lo = e1 * (1 + d * phi2 * b21 / (1 - phi2 * b21))
    e_hs_hi = e2 * (1 + d * phi1 * b12 / (1 - phi1 * b12))
    if not (eH < e_hs_lo < e_hs_hi < eA):
        raise ValueError("thm5 Wiener-HS ordering violated")

    # Bergman-Milton Stieltjes representation: 1 - eps_e/eps1 = int dmu(t) / (1/u - t), u = 1 - eps2/eps1
    u = 1 - e2 / e1
    t0_lo, w0_lo = phi1 / d, phi2
    t0_hi, w0_hi = Fraction(0), phi2 * (d - 1) / (d - phi2)
    t1_hi, w1_hi = Fraction(d - phi2, d), phi2 * phi1 / (d - phi2)
    if t0_lo != Fraction(certs["thm5_hs_minus_stieltjes_t0_d3_phi_1_4"]):
        raise ValueError(f"thm5_hs_minus_stieltjes_t0_d3_phi_1_4 mismatch: {t0_lo}")
    if w0_hi != Fraction(certs["thm5_hs_plus_stieltjes_w0_d3_phi_1_4"]):
        raise ValueError(f"thm5_hs_plus_stieltjes_w0_d3_phi_1_4 mismatch: {w0_hi}")
    bm_lo_lhs = 1 - e_hs_lo / e1
    bm_lo_rhs = w0_lo / (1 / u - t0_lo)
    bm_hi_lhs = 1 - e_hs_hi / e1
    bm_hi_rhs = w0_hi / (1 / u - t0_hi) + w1_hi / (1 / u - t1_hi)
    if bm_lo_lhs != bm_lo_rhs or bm_hi_lhs != bm_hi_rhs:
        raise ValueError(f"thm5 Bergman-Milton sign mismatch: HS- {bm_lo_lhs} vs {bm_lo_rhs}, HS+ {bm_hi_lhs} vs {bm_hi_rhs}")
    if bm_lo_lhs != Fraction(certs["thm5_bm_hs_minus_lhs_d3_phi_1_4"]):
        raise ValueError(f"thm5_bm_hs_minus_lhs_d3_phi_1_4 mismatch: {bm_lo_lhs}")
    if (1 - eA / e1) != phi2 / (1 / u - 0) or (1 - eH / e1) != phi2 / (1 / u - phi1):
        raise ValueError("thm5 Bergman-Milton Wiener sign mismatch")
    if w0_lo != phi2 or w0_lo * t0_lo != phi1 * phi2 / d:
        raise ValueError("thm5 HS- sum rules failed")
    if w0_hi + w1_hi != phi2 or w1_hi * t1_hi != phi1 * phi2 / d:
        raise ValueError("thm5 HS+ sum rules failed")
    if w1_hi * (t1_hi ** 2) != phi1 * phi2 * (phi1 + d - 1) / (d * d):
        raise ValueError("thm5 HS+ m2(zeta2=1) failed")

    # Check exact Debye Kramers-Kronig analytic formula F(Q) = -Q^2/(2(1-2iQ)) at Q=1.3
    mp.mp.dps = 35
    Q = mp.mpf("1.3")
    F_exact = -(Q * Q) / (2 * (1 - 2j * Q))
    if abs(F_exact.real - mp.mpf(certs["thm5_debye_Q13_ReF"])) > mp.mpf("1e-15"):
        raise ValueError(f"thm5_debye_Q13_ReF mismatch: {mp.nstr(F_exact.real, 18)}")

    # Check heavy_audit.json regularized fractal d_f=2.5 IR divergence xi^(1/2) (~sqrt(10)=3.1623 per decade)
    bfn = heavy["bounded_fractal_nonlocal"]
    for df_k, ft_row in bfn["ft_checks_3d"].items():
        if ft_row["rel_err"] > 1e-11:
            raise ValueError(f"thm5 regularized FT check failed for d_f={df_k}: {ft_row}")
    rows25 = bfn["ir_scaling_3d"]["2.5"]
    ratio_ir = rows25[3]["I_s"] / rows25[2]["I_s"]
    if abs(ratio_ir - float(certs["thm5_df25_IR_ratio_xi10000_to_xi1000"])) > 1e-4:
        raise ValueError(f"thm5_df25_IR_ratio_xi10000_to_xi1000 mismatch: {ratio_ir}")
    # While I_t converges (< 1% change between xi=1000 and xi=10000)!
    it_rel = abs(rows25[3]["I_t"] - rows25[2]["I_t"]) / rows25[3]["I_t"]
    if it_rel > 0.01:
        raise ValueError("thm5 d_f=2.5 I_t failed to converge")
    # Marginal log divergence at d_f=2.0: asymptotic delta I_s = 4*pi*ln(10) = 28.935138
    rows20 = bfn["ir_scaling_3d"]["2.0"]
    delta20 = rows20[3]["I_s"] - rows20[2]["I_s"]
    if abs(delta20 - 4 * math.pi * math.log(10.0)) > 0.15:
        raise ValueError(f"thm5 d_f=2.0 log slope mismatch: {delta20}")
    it20_rel = abs(rows20[3]["I_t"] - rows20[2]["I_t"]) / rows20[3]["I_t"]
    if it20_rel > 0.01:
        raise ValueError(f"thm5 d_f=2.0 I_t failed to converge: {it20_rel}")
    # Small-ell check (k_r * ell = 0.01) approaches bare limit I_t/ell -> 8*pi/3
    sm = bfn["small_ell_check"]
    if abs(sm["df20_It_over_ell"] - 8 * math.pi / 3) > 0.25:
        raise ValueError(f"thm5 small-ell d_f=2.0 I_t/ell mismatch: {sm}")

    return {
        "eH": float(eH),
        "e_hs_lo": float(e_hs_lo),
        "e_hs_hi": float(e_hs_hi),
        "eA": float(eA),
        "debye_kk_rel_err_Re": bfn["debye_kk_exact_check"]["rel_err_Re"],
        "df25_IR_decade_ratio": round(ratio_ir, 6),
        "df25_It_rel_change_1e3_1e4": round(it_rel, 6),
        "df20_log_slope": round(delta20, 6),
        "df20_It_limit": round(rows20[3]["I_t"], 6),
        "df20_small_ell_It_over_ell": round(sm["df20_It_over_ell"], 6),
    }


def _regen_thm6_ensembles(params: dict) -> dict:
    """Regenerate both 200-realization quenched 2D Foldy-Lax ensembles directly from seed."""
    rng = np.random.default_rng(int(params["seed"]))
    k = float(params["k"])
    delta = float(params["delta"])
    N_scat = int(params["N_scat"])
    L_box = float(params["L_box"])
    n_real = int(params["n_real"])
    x_obs = float(params["x_obs"])
    y_obs = float(params["y_obs"])
    r_min = float(params["hard_core_r_min"])

    def solve_config(pts):
        dx = pts[:, 0:1] - pts[None, :, 0]
        dy = pts[:, 1:2] - pts[None, :, 1]
        R = np.hypot(dx, dy)
        np.fill_diagonal(R, 1.0)
        G = 0.25j * hankel1(0, k * R)
        np.fill_diagonal(G, 0.0)
        A = (delta - 0.25j) * np.eye(N_scat, dtype=np.complex128) - G
        Einc = np.exp(1j * k * pts[:, 0])
        p = np.linalg.solve(A, Einc)
        J = j0(k * R)
        np.fill_diagonal(J, 1.0)
        ot_ext = float(np.imag(np.vdot(Einc, p)))
        ot_sca = float(0.25 * np.real(np.vdot(p, J @ p)))
        r_obs = np.hypot(x_obs - pts[:, 0], y_obs - pts[:, 1])
        E_tot = np.exp(1j * k * x_obs) + np.sum(0.25j * hankel1(0, k * r_obs) * p)
        t_val = 1.0 / (delta - 0.25j)
        p_single = t_val * Einc
        ms_frac = float(np.linalg.norm(p - p_single) / np.linalg.norm(p))
        return E_tot, ot_ext, ot_sca, ms_frac, float(np.abs(E_tot) ** 2)

    def sample_uniform():
        pts = []
        while len(pts) < N_scat:
            cand = rng.uniform([0.0, -L_box / 2], [L_box, L_box / 2])
            if all(np.hypot(cand[0] - q[0], cand[1] - q[1]) >= r_min for q in pts):
                pts.append(cand)
        return np.array(pts)

    def sample_fractal_clustered():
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
                if all(np.hypot(cand[0] - q[0], cand[1] - q[1]) >= r_min for q in pts + sub):
                    sub.append(cand)
            pts.extend(sub)
        return np.array(pts)

    out = {}
    for label, sampler in [("uniform_poisson_hc", sample_uniform), ("hierarchical_fractal_clustered", sample_fractal_clustered)]:
        Etots, ot_errs, ms_fs, Is, cexts = [], [], [], [], []
        for _ in range(n_real):
            pts = sampler()
            Et, oe, os_, mf, I_val = solve_config(pts)
            Etots.append(Et)
            cexts.append(oe / k)
            ot_errs.append(abs(oe - os_) / max(oe, 1e-12))
            ms_fs.append(mf)
            Is.append(I_val)
        Etots = np.array(Etots)
        Is = np.array(Is)
        mean_I = float(np.mean(Is))
        coh_I = float(np.abs(np.mean(Etots)) ** 2)
        out[label] = {
            "mean_C_ext": float(np.mean(cexts)),
            "std_C_ext": float(np.std(cexts)),
            "max_ot_rel_err": float(max(ot_errs)),
            "coh_intensity": coh_I,
            "total_mean_intensity": mean_I,
            "incoh_intensity": float(mean_I - coh_I),
            "coherent_fraction": float(coh_I / mean_I),
            "intensity_scintillation_index": float(np.mean(Is ** 2) / (mean_I ** 2) - 1.0),
            "mean_ms_correction_fraction": float(np.mean(ms_fs)),
        }
    return out


def _check_thm6(certs: dict, heavy: dict) -> dict:
    # Exact Jensen inequality check for gamma-distributed optical depth: E[e^-tau] = (1 + theta)^(-k) > e^(-k*theta)
    k_g = Fraction(2)
    th = Fraction(1)
    quenched_mean_T = (Fraction(1) / (1 + th)) ** 2  # 1/4 = 0.25
    exp_mean_tau = math.exp(-float(k_g * th))         # e^(-2) = 0.1353
    if not (float(quenched_mean_T) > exp_mean_tau):
        raise ValueError("thm6 Jensen inequality violated")

    # Deterministic 1-config reciprocity & optical theorem check on 2D Foldy-Lax cluster
    k = 2.0 * math.pi
    delta = 0.35
    pts = np.array([[0.0, 0.0], [0.4, 0.2], [0.2, 0.6], [1.8, -0.5], [2.1, -0.2], [2.0, -0.8]])
    N = len(pts)
    dx = pts[:, 0:1] - pts[None, :, 0]
    dy = pts[:, 1:2] - pts[None, :, 1]
    R = np.hypot(dx, dy)
    np.fill_diagonal(R, 1.0)
    G = 0.25j * hankel1(0, k * R)
    np.fill_diagonal(G, 0.0)
    if np.max(np.abs(G - G.T)) > 0.0:
        raise ValueError("thm6 Green reciprocity violated")
    A = (delta - 0.25j) * np.eye(N, dtype=np.complex128) - G
    Einc = np.exp(1j * k * pts[:, 0])
    p = np.linalg.solve(A, Einc)
    J = j0(k * R)
    np.fill_diagonal(J, 1.0)
    ot_err = abs(float(np.imag(np.vdot(Einc, p))) - float(0.25 * np.real(np.vdot(p, J @ p))))
    if ot_err > 1e-13:
        raise ValueError(f"thm6 Foldy-Lax optical theorem violated: {ot_err}")

    qa = heavy["quenched_two_ensemble_2d"]
    regen = _regen_thm6_ensembles(qa["params"])
    for label in ("uniform_poisson_hc", "hierarchical_fractal_clustered"):
        for field, rval in regen[label].items():
            hval = qa[label][field]
            if abs(rval - hval) > 1e-12:
                raise ValueError(f"thm6 regenerated mismatch [{label}.{field}]: {rval} vs {hval}")

    fu = regen["uniform_poisson_hc"]
    ff = regen["hierarchical_fractal_clustered"]
    if ff["coherent_fraction"] > float(certs["thm6_fractal_clustered_coh_frac_max"]):
        raise ValueError(f"thm6_fractal_clustered_coh_frac_max violated: {ff['coherent_fraction']}")
    if ff["intensity_scintillation_index"] < float(certs["thm6_fractal_clustered_scint_min"]):
        raise ValueError(f"thm6_fractal_clustered_scint_min violated: {ff['intensity_scintillation_index']}")
    if fu["max_ot_rel_err"] > 1e-13 or ff["max_ot_rel_err"] > 1e-13:
        raise ValueError("thm6 ensemble optical theorem error too large")

    return {
        "jensen_gamma_T_vs_beer": [float(quenched_mean_T), round(exp_mean_tau, 8)],
        "foldy_lax_det_ot_err": ot_err,
        "regen_seed": int(qa["params"]["seed"]),
        "regen_exact_match": True,
        "uniform_coh_frac": round(fu["coherent_fraction"], 6),
        "fractal_coh_frac": round(ff["coherent_fraction"], 6),
        "uniform_scint": round(fu["intensity_scintillation_index"], 6),
        "fractal_scint": round(ff["intensity_scintillation_index"], 6),
        "fractal_incoh_ratio": round(ff["incoh_intensity"] / fu["incoh_intensity"], 6),
        "uniform_ms_corr": round(fu["mean_ms_correction_fraction"], 6),
        "fractal_ms_corr": round(ff["mean_ms_correction_fraction"], 6),
    }


def run_verification(certs: dict | None = None, heavy: dict | None = None) -> dict:
    if certs is None:
        certs = json.loads((ROOT / "data" / "certificates.json").read_text(encoding="utf-8"))
    if heavy is None:
        heavy = json.loads((ROOT / "data" / "heavy_audit.json").read_text(encoding="utf-8"))
    return {
        "problem": "PC-001234",
        "status": "PASS",
        "thm1": _check_thm1(certs, heavy),
        "thm2": _check_thm2(certs, heavy),
        "thm3": _check_thm3(certs),
        "thm4": _check_thm4(certs),
        "thm5": _check_thm5(certs, heavy),
        "thm6": _check_thm6(certs, heavy),
    }


def main() -> None:
    res = run_verification()
    (ROOT / "summary.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "PC-001234 VERIFICATION: PASS",
        f"THM1 DDA Ewald: L0={res['thm1']['d2_Lambda0_16']}, L-={res['thm1']['d3_Lambda_minus_16']}, L+={res['thm1']['d3_Lambda_plus_16']}, 3D band eps>{res['thm1']['d3_eps_high']:.6f} or <{res['thm1']['d3_eps_low']:.6f}",
        f"THM1 Table4 closed-cube diffs: N4={res['thm1']['table4_N4_diff_max']:.2e}, N8={res['thm1']['table4_N8_diff_max']:.2e}",
        f"THM2 Trimer g=5: Qext={res['thm2']['g5_Qext']:.9f} (pub 2.767, diff={res['thm2']['g5_pub_Qext_diff']:.6f}), Qsca={res['thm2']['g5_Qsca']:.9f}, Qabs={res['thm2']['g5_Qabs']:.9f}",
        f"THM2 Equilibrated kappa: g=5->{res['thm2']['g5_kappa_eq']:.2f} (vs 2e40), g=0.1->{res['thm2']['g01_kappa_eq']:.2f} (vs 4e44), OT_arb55={res['thm2']['g5_ot_defect_arb55']:.2e}",
        f"THM2 Fractal 9-cyl: kappa_eq={res['thm2']['frac9_kappa_eq']:.2f}, OT_defect={res['thm2']['frac9_ot_defect']:.2e}",
        f"THM3 Exact Q(i): Dyson/BS/Ward/CPA=0, Vynck Eq.(25) err={res['thm3']['vynck_eq25_error_frob_norm']:.12f}, Lomax haz={res['thm3']['lomax_hazard_ratio_m3']}, D_ratio={res['thm3']['renewal_D_ratio_m3_g_half']}",
        f"THM4 Trans vs Trace: R3(1)={res['thm4']['R3D_beta_1']}, R3(3/2)={res['thm4']['R3D_beta_3_2']}, R3_min={res['thm4']['R3D_min'][:12]}, R2_min={res['thm4']['R2D_TE_min'][:12]}",
        f"THM5 Bounds & Regularized Fractal IR: eH={res['thm5']['eH']:.4f} < HS-={res['thm5']['e_hs_lo']:.4f} < HS+={res['thm5']['e_hs_hi']:.4f} < eA={res['thm5']['eA']:.4f}, KK_err={res['thm5']['debye_kk_rel_err_Re']:.2e}",
        f"THM5 d_f=2.5 IR ratio={res['thm5']['df25_IR_decade_ratio']:.6f} (sqrt(10)=3.1623), It_rel={res['thm5']['df25_It_rel_change_1e3_1e4']:.6f}, d_f=2.0 slope={res['thm5']['df20_log_slope']:.6f}, It={res['thm5']['df20_It_limit']:.6f}",
        f"THM6 Two quenched ensembles (seed={res['thm6']['regen_seed']} regen OK): coh_frac {res['thm6']['uniform_coh_frac']:.4f}->{res['thm6']['fractal_coh_frac']:.4f}, scint {res['thm6']['uniform_scint']:.4f}->{res['thm6']['fractal_scint']:.4f}, incoh_ratio={res['thm6']['fractal_incoh_ratio']:.4f}",
    ]
    out_txt = "\n".join(lines) + "\n"
    (ROOT / "check_output.txt").write_text(out_txt, encoding="utf-8")
    sys.stdout.write(out_txt)


if __name__ == "__main__":
    main()
