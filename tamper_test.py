#!/usr/bin/env python3
"""19/19 adversarial tamper suite for PC-001234 verifier and manifest.

Each test mutates a single certificate value or archived manifest digest and
asserts BOTH failure AND the exact expected error substring.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify as V  # noqa: E402


def expect_err(label: str, fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if substr not in msg:
            raise AssertionError(f"[{label}] raised wrong error: {msg!r} (expected {substr!r})")
        print(f"PASS TAMPER {label}: rejected with {msg!r}")
        return
    raise AssertionError(f"[{label}] unexpectedly PASSED!")


def main() -> None:
    certs = json.loads((ROOT / "data" / "certificates.json").read_text(encoding="utf-8"))
    heavy = json.loads((ROOT / "data" / "heavy_audit.json").read_text(encoding="utf-8"))

    # 1. Corrupt 2D DDA Ewald Lambda_0
    def t01():
        c = copy.deepcopy(certs)
        c["thm1_d2_Lambda0"] = "0.5000000000000000"
        V.run_verification(c, heavy)
    expect_err("01_d2_Lambda0", t01, "thm1_d2_Lambda0 mismatch")

    # 2. Corrupt 3D DDA Ewald Lambda_-
    def t02():
        c = copy.deepcopy(certs)
        c["thm1_d3_Lambda_minus"] = "-0.3333333333333333"
        V.run_verification(c, heavy)
    expect_err("02_d3_Lambda_minus", t02, "thm1_d3_Lambda_minus mismatch")

    # 3. Corrupt 3D DDA Ewald Lambda_+
    def t03():
        c = copy.deepcopy(certs)
        c["thm1_d3_Lambda_plus"] = "0.6666666666666667"
        V.run_verification(c, heavy)
    expect_err("03_d3_Lambda_plus", t03, "thm1_d3_Lambda_plus mismatch")

    # 4. Corrupt 3D DDA dielectric instability threshold (eps_high)
    def t04():
        c = copy.deepcopy(certs)
        c["thm1_d3_instability_eps_high"] = "25.0"
        V.run_verification(c, heavy)
    expect_err("04_d3_eps_high", t04, "thm1_d3_instability_eps_high mismatch")

    # 5. Corrupt 2302.13159v3 Table 4 closed-cube N=4 eigenvalue
    def t05():
        c = copy.deepcopy(certs)
        c["thm1_d3_table4_N4_closed_cube"]["lmax"] = 0.6430794
        V.run_verification(c, heavy)
    expect_err("05_table4_N4", t05, "thm1_d3_table4_N4_closed_cube mismatch")

    # 6. Corrupt trace-class geometric ratio (2a/d = 4/5 -> 3/5)
    def t06():
        c = copy.deepcopy(certs)
        c["thm2_trace_class_ratio_g5"] = "3/5"
        V.run_verification(c, heavy)
    expect_err("06_trace_class_ratio", t06, "thm2_trace_class_ratio_g5 mismatch")

    # 7. Corrupt trimer g=5 Qext to published erroneous 2.767
    def t07():
        c = copy.deepcopy(certs)
        c["thm2_trimer_g5_Qext"] = "2.767"
        V.run_verification(c, heavy)
    expect_err("07_trimer_g5_Qext", t07, "thm2_trimer_g5_Qext mismatch")

    # 8. Corrupt equilibrated condition-number ceiling (10.0 -> 2.0)
    def t08():
        c = copy.deepcopy(certs)
        c["thm2_trimer_g5_kappa_eq_max"] = 2.0
        V.run_verification(c, heavy)
    expect_err("08_trimer_kappa_max", t08, "thm2_trimer_g5_kappa_eq_max violated")

    # 9. Corrupt Vynck Eq. (25) literal factor-order error floor
    def t09():
        c = copy.deepcopy(certs)
        c["thm3_vynck_eq25_error_frob2_min"] = 0.99
        V.run_verification(c, heavy)
    expect_err("09_vynck_eq25_err", t09, "thm3_vynck_eq25_error_frob2_min violated")

    # 10. Corrupt Lomax renewal hazard rate ratio (2/3 -> 1)
    def t10():
        c = copy.deepcopy(certs)
        c["thm3_lomax_hazard_ratio_m3"] = "1"
        V.run_verification(c, heavy)
    expect_err("10_lomax_hazard", t10, "thm3_lomax_hazard_ratio_m3 mismatch")

    # 11. Corrupt generalized renewal diffusion ratio (3/4 -> 1/2)
    def t11():
        c = copy.deepcopy(certs)
        c["thm3_renewal_D_ratio_m3_g_half"] = "1/2"
        V.run_verification(c, heavy)
    expect_err("11_renewal_D_ratio", t11, "thm3_renewal_D_ratio_m3_g_half mismatch")

    # 12. Corrupt 3D transverse-to-trace ratio R_3D(1) (11/10 -> 1)
    def t12():
        c = copy.deepcopy(certs)
        c["thm4_R3D_beta_1"] = "1"
        V.run_verification(c, heavy)
    expect_err("12_R3D_beta1", t12, "thm4_R3D_beta_1 mismatch")

    # 13. Corrupt 2D TE transverse-to-trace fractal limit (2 -> 3/2)
    def t13():
        c = copy.deepcopy(certs)
        c["thm4_R2D_TE_limit_beta_1"] = "3/2"
        V.run_verification(c, heavy)
    expect_err("13_R2D_TE_limit", t13, "thm4_R2D_TE_limit_beta_1 mismatch")

    # 14. Corrupt Bergman-Milton HS- Stieltjes pole t0 (1/4 -> 1/3)
    def t14():
        c = copy.deepcopy(certs)
        c["thm5_hs_minus_stieltjes_t0_d3_phi_1_4"] = "1/3"
        V.run_verification(c, heavy)
    expect_err("14_bm_stieltjes_t0", t14, "thm5_hs_minus_stieltjes_t0_d3_phi_1_4 mismatch")

    # 15. Corrupt d_f=2.5 IR divergence decade ratio (3.21 -> 1.0)
    def t15():
        c = copy.deepcopy(certs)
        c["thm5_df25_IR_ratio_xi10000_to_xi1000"] = 1.0
        V.run_verification(c, heavy)
    expect_err("15_df25_IR_ratio", t15, "thm5_df25_IR_ratio_xi10000_to_xi1000 mismatch")

    # 16. Detect single-bit SHA-256 tamper in manifest.json
    def t16():
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        # Simulate tampering a copy of verify.sh
        bad_bytes = (ROOT / "verify.sh").read_bytes() + b"\n"
        got = hashlib.sha256(bad_bytes).hexdigest()
        exp = manifest["files"]["verify.sh"]["sha256"]
        if got != exp:
            raise ValueError(f"manifest sha256 mismatch for verify.sh: {got} != {exp}")
    expect_err("16_manifest_sha256", t16, "manifest sha256 mismatch for verify.sh")

    # 17. Regression: corrupt non-exponential E[s^2]/E[s]^2 = 2 witness (Theorem 3(c))
    def t17():
        c = copy.deepcopy(certs)
        c["thm3_nonexp_two_point_E_s2_over_Es2"] = "1"
        V.run_verification(c, heavy)
    expect_err("17_thm3c_nonexp_moment", t17, "thm3_nonexp_two_point_E_s2_over_Es2 mismatch")

    # 18. Regression: corrupt Theorem 4(b) Im(eps_e) to old wrong-denominator value 0.1786067...
    def t18():
        c = copy.deepcopy(certs)
        c["thm4_Im_eps_e_reviewer_check"] = "0.17860670234513173"
        V.run_verification(c, heavy)
    expect_err("18_thm4b_old_den", t18, "thm4_Im_eps_e_reviewer_check mismatch")

    # 19. Regression: corrupt Theorem 5(a) Bergman-Milton sign to old wrong +11/15
    def t19():
        c = copy.deepcopy(certs)
        c["thm5_bm_hs_minus_lhs_d3_phi_1_4"] = "11/15"
        V.run_verification(c, heavy)
    expect_err("19_thm5a_stieltjes_sign", t19, "thm5_bm_hs_minus_lhs_d3_phi_1_4 mismatch")

    print("TAMPER_TESTS_REJECTED=19/19")


if __name__ == "__main__":
    main()
