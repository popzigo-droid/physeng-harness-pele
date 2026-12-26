"""Unit and integration tests for PhysEngHarness v1.0 (pure stdlib unittest)."""

from __future__ import annotations

import math
import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physeng_harness import (  # noqa: E402
    BackendResponse,
    CandidateDraft,
    DIMENSIONLESS,
    DeterministicMockBackend,
    Dimension,
    DimensionalMismatchError,
    EngineeringProblem,
    PhysEngHarness,
    Quantity,
    SandboxExecutionError,
    SandboxSecurityError,
    UnknownUnitError,
    biot_number,
    buckingham_pi_analysis,
    canonicalize_sigfigs,
    carnot_efficiency,
    check_absolute_temperature,
    check_carnot_bound,
    check_conservation,
    check_dimensionless_regime,
    check_homogeneity,
    check_routh_hurwitz,
    convert,
    evaluate_expression,
    fourier_number,
    mach_number,
    parse_unit,
    reynolds_number,
    run_sandboxed,
    sensitivity_check,
    to_si,
    validate_ast,
    verify_solution,
    within_tolerance,
)


class TestUnitsAndDimensions(unittest.TestCase):
    def test_01_si_base_algebra(self) -> None:
        force = Dimension(M=1, L=1, T=-2)
        area = Dimension(L=2)
        pressure = force / area
        self.assertEqual(pressure, Dimension(M=1, L=-1, T=-2))

    def test_02_fractional_dimension_stress_intensity(self) -> None:
        spec = parse_unit("MPa*m^(1/2)")
        self.assertEqual(spec.dimension.M, Fraction(1))
        self.assertEqual(spec.dimension.L, Fraction(-1, 2))
        self.assertEqual(spec.dimension.T, Fraction(-2))

    def test_03_pressure_conversions(self) -> None:
        self.assertAlmostEqual(convert(1.0, "GPa", "MPa"), 1000.0, places=6)
        self.assertAlmostEqual(convert(1.0, "bar", "kPa"), 100.0, places=6)
        self.assertAlmostEqual(convert(14.6959488, "psi", "atm"), 1.0, places=4)

    def test_04_temperature_affine_conversions(self) -> None:
        self.assertAlmostEqual(convert(0.0, "degC", "K"), 273.15, places=6)
        self.assertAlmostEqual(convert(100.0, "degC", "°F"), 212.0, places=6)
        self.assertAlmostEqual(convert(32.0, "degF", "K"), 273.15, places=6)

    def test_05_angle_and_rpm_conversions(self) -> None:
        self.assertAlmostEqual(convert(180.0, "deg", "rad"), math.pi, places=9)
        self.assertAlmostEqual(convert(60.0, "rpm", "rad/s"), 2.0 * math.pi, places=9)

    def test_06_power_and_energy_conversions(self) -> None:
        self.assertAlmostEqual(convert(1.0, "hp", "W"), 745.6998715822702, places=6)
        self.assertAlmostEqual(convert(1.0, "kW", "hp"), 1000.0 / 745.6998715822702, places=6)
        self.assertAlmostEqual(convert(1.0, "eV", "J"), 1.602176634e-19, places=28)
        self.assertAlmostEqual(convert(1.0, "kWh", "MJ"), 3.6, places=9)

    def test_07_quantity_arithmetic_and_mismatch(self) -> None:
        d1 = Quantity.from_unit(2.0, "m")
        d2 = Quantity.from_unit(50.0, "cm")
        self.assertAlmostEqual((d1 + d2).to("mm"), 2500.0, places=6)
        with self.assertRaises(DimensionalMismatchError):
            _ = d1 + Quantity.from_unit(3.0, "s")

    def test_08_convert_incompatible_units_raises(self) -> None:
        with self.assertRaises(DimensionalMismatchError):
            convert(10.0, "MPa", "kW")

    def test_09_offset_temp_multiplication_blocked(self) -> None:
        with self.assertRaises(UnknownUnitError):
            parse_unit("degC*m")

    def test_10_check_homogeneity(self) -> None:
        ok, _ = check_homogeneity("N*m", "J")
        self.assertTrue(ok)
        ok_bad, msg = check_homogeneity("J", "W")
        self.assertFalse(ok_bad)
        self.assertIn("mismatch", msg.lower())

    def test_11_buckingham_pi_reynolds(self) -> None:
        res = buckingham_pi_analysis(
            {"rho": "kg/m^3", "v": "m/s", "D": "m", "mu": "Pa*s"}
        )
        self.assertEqual(res["n_variables"], 4)
        self.assertEqual(res["rank"], 3)
        self.assertEqual(res["n_pi_groups"], 1)
        g0 = res["pi_groups"][0]
        # Either Re or 1/Re depending on pivot ordering
        self.assertEqual(abs(g0["rho"]), 1)
        self.assertEqual(g0["rho"], g0["v"])
        self.assertEqual(g0["rho"], g0["D"])
        self.assertEqual(g0["rho"], -g0["mu"])

    def test_12_buckingham_pi_compound_dimensions(self) -> None:
        # Drag force F depends on rho, v, D, mu -> 5 vars, rank 3, 2 Pi groups (C_D and Re)
        res = buckingham_pi_analysis(
            {"F": "N", "rho": "kg/m^3", "v": "m/s", "D": "m", "mu": "Pa*s"}
        )
        self.assertEqual(res["n_pi_groups"], 2)

    def test_13_si_unit_string_dimensionless(self) -> None:
        self.assertEqual(DIMENSIONLESS.si_unit_string(), "1")
        self.assertAlmostEqual(to_si(25.0, "%")[0], 0.25, places=9)

    def test_14_unknown_unit_raises(self) -> None:
        with self.assertRaises(UnknownUnitError):
            parse_unit("furlongs_per_fortnight_invalid")


class TestSandbox(unittest.TestCase):
    def test_15_ast_blocks_os_and_subprocess(self) -> None:
        ok, reason = validate_ast("import os\nresult = 1\n")
        self.assertFalse(ok)
        self.assertIn("os", reason or "")
        ok2, _ = validate_ast("from subprocess import run\nresult = 1\n")
        self.assertFalse(ok2)

    def test_16_ast_blocks_open_and_dunder_escape(self) -> None:
        ok, _ = validate_ast("x = open('secret.txt').read()\nresult = 1\n")
        self.assertFalse(ok)
        ok2, _ = validate_ast("x = ().__class__.__bases__\nresult = 1\n")
        self.assertFalse(ok2)

    def test_17_ast_blocks_eval_exec_and_global(self) -> None:
        self.assertFalse(validate_ast("eval('1+1')\nresult = 2\n")[0])
        self.assertFalse(validate_ast("global x\nresult = 1\n")[0])
        self.assertFalse(validate_ast("class Foo:\n    pass\nresult = 1\n")[0])

    def test_18_sandbox_executes_math_isolated(self) -> None:
        res = run_sandboxed(
            "import math\nresult = math.sqrt(a**2 + b**2)\nunit = 'm'\noutputs = {'area': 0.5*a*b}\n",
            variables={"a": 3.0, "b": 4.0},
        )
        self.assertTrue(res.ok, msg=res.stderr)
        self.assertAlmostEqual(res.value, 5.0, places=9)
        self.assertEqual(res.unit, "m")
        self.assertAlmostEqual(res.values["area"], 6.0, places=9)

    def test_19_sandbox_blocks_secret_env_leak(self) -> None:
        import os

        os.environ["PHYSENG_TEST_SECRET"] = "TOP_SECRET_DO_NOT_LEAK"
        try:
            # Cannot even import os due to AST allowlist
            res = run_sandboxed("import os\nresult = os.environ.get('PHYSENG_TEST_SECRET')\n")
            self.assertFalse(res.ok)
            self.assertIsNotNone(res.blocked_reason)
        finally:
            os.environ.pop("PHYSENG_TEST_SECRET", None)

    def test_20_sandbox_enforces_timeout(self) -> None:
        res = run_sandboxed("while True:\n    pass\nresult = 1\n", timeout_s=0.4)
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out)

    def test_21_sandbox_handles_nonfinite_and_complex(self) -> None:
        res = run_sandboxed("import cmath\nresult = cmath.sqrt(-4.0)\nunit = '1'\n")
        self.assertTrue(res.ok)
        self.assertIsInstance(res.value, complex)
        self.assertAlmostEqual(res.value.imag, 2.0, places=9)

    def test_22_evaluate_expression_helper(self) -> None:
        val = evaluate_expression("math.pi * r**2", {"r": 2.0})
        self.assertAlmostEqual(val, 4.0 * math.pi, places=9)
        with self.assertRaises(SandboxSecurityError):
            evaluate_expression("__import__('os').listdir('.')")
        with self.assertRaises(SandboxExecutionError):
            evaluate_expression("1 / 0")


class TestVerifier(unittest.TestCase):
    def test_23_carnot_ceiling_and_kelvin_check(self) -> None:
        self.assertAlmostEqual(carnot_efficiency(600.0, 300.0), 0.5, places=9)
        self.assertTrue(check_carnot_bound(0.42, 600.0, 300.0).passed)
        self.assertFalse(check_carnot_bound(0.65, 600.0, 300.0).passed)
        self.assertFalse(check_absolute_temperature(-10.0, "T_c").passed)
        self.assertTrue(check_absolute_temperature(293.15, "T_c").passed)

    def test_24_conservation_energy_and_mass(self) -> None:
        self.assertTrue(check_conservation("mass", 10.0, 9.999, 0.0, rel_tol=1e-3).passed)
        self.assertFalse(check_conservation("energy", 100.0, 75.0, 0.0, rel_tol=1e-3).passed)

    def test_25_dimensionless_numbers_and_regimes(self) -> None:
        re = reynolds_number(998.0, 0.015, 0.05, 0.001002)
        self.assertTrue(check_dimensionless_regime("Re", re, "laminar").passed)
        self.assertFalse(check_dimensionless_regime("Re", re, "turbulent").passed)

        ma = mach_number(100.0, 343.0)
        self.assertTrue(check_dimensionless_regime("Ma", ma, "incompressible").passed)
        self.assertFalse(check_dimensionless_regime("Ma", ma, "supersonic").passed)

        bi = biot_number(50.0, 0.01, 205.0)
        self.assertTrue(check_dimensionless_regime("Bi", bi, "lumped_valid").passed)
        self.assertFalse(check_dimensionless_regime("Bi", bi, "spatial_gradient_required").passed)

        fo = fourier_number(1e-5, 10.0, 0.05)
        self.assertTrue(check_dimensionless_regime("Fo", fo).passed)

    def test_26_routh_hurwitz_stability(self) -> None:
        self.assertTrue(check_routh_hurwitz([1.0, 6.0, 11.0, 36.0]).passed)
        self.assertFalse(check_routh_hurwitz([1.0, 6.0, 11.0, 81.0]).passed)
        self.assertFalse(check_routh_hurwitz([1.0, -2.0, 5.0]).passed)

    def test_27_sigfigs_and_tolerance(self) -> None:
        self.assertAlmostEqual(canonicalize_sigfigs(12345.6, 3), 12300.0, places=6)
        self.assertAlmostEqual(canonicalize_sigfigs(0.0045678, 3), 0.00457, places=9)
        ok, rel = within_tolerance(100.05, 100.0, rel_tol=1e-3)
        self.assertTrue(ok)
        self.assertLess(rel, 1e-3)

    def test_28_sensitivity_perturbation(self) -> None:
        ok = sensitivity_check(lambda p: p["F"] * p["L"] / p["A"], {"F": 1000.0, "L": 2.0, "A": 0.01})
        self.assertTrue(ok.passed)
        warn = sensitivity_check(lambda p: 1.0 / (p["x"] - 1.0), {"x": 1.00001}, delta_frac=1e-6, max_elasticity=100.0)
        self.assertFalse(warn.passed)

    def test_29_verify_solution_rejects_nan_and_mismatch(self) -> None:
        rep_nan = verify_solution(float("nan"), "m", expected_unit="m")
        self.assertFalse(rep_nan.passed)
        rep_dim = verify_solution(10.0, "kg", expected_unit="m")
        self.assertFalse(rep_dim.passed)
        self.assertTrue(any("mismatch" in v.lower() for v in rep_dim.violations))


class TestHarnessPipeline(unittest.TestCase):
    def test_30_dual_path_consensus_with_unit_conversion(self) -> None:
        prob = EngineeringProblem(
            problem_id="T1",
            domain="solid_mechanics",
            statement="Force conversion check",
            target_unit="kN",
            variables={"m": (10.0, "kg"), "a": (5.0, "m/s^2")},
            strict_positive=True,
        )
        backend = DeterministicMockBackend(
            {
                "T1": lambda _a, _fb: BackendResponse(
                    candidates=[
                        CandidateDraft("analytical", "result = m * a\nunit = 'N'\n"),
                        CandidateDraft("numerical", "result = (m * a) / 1000.0\nunit = 'kN'\n"),
                    ]
                )
            }
        )
        res = PhysEngHarness(backend).solve(prob)
        self.assertTrue(res.accepted)
        self.assertTrue(res.consensus_agreement)
        self.assertAlmostEqual(res.value or 0.0, 0.05, places=9)
        self.assertGreater(res.confidence, 0.9)

    def test_31_repair_loop_recovers_from_dimensional_bug(self) -> None:
        prob = EngineeringProblem(
            problem_id="T2",
            domain="energy",
            statement="Kinetic energy",
            target_unit="J",
            variables={"m": (2.0, "kg"), "v": (3.0, "m/s")},
            strict_positive=True,
        )
        seen_feedback = []

        def handler(attempt: int, feedback: str | None) -> BackendResponse:
            if feedback:
                seen_feedback.append(feedback)
            if attempt == 0:
                return BackendResponse([CandidateDraft("bad", "result = m * v\nunit = 'kg*m/s'\n")])
            return BackendResponse(
                [
                    CandidateDraft("fixed_a", "result = 0.5 * m * v**2\nunit = 'J'\n"),
                    CandidateDraft("fixed_b", "result = 0.5 * m * v * v\nunit = 'N*m'\n"),
                ]
            )

        res = PhysEngHarness(DeterministicMockBackend({"T2": handler}), max_repairs=2).solve(prob)
        self.assertTrue(res.accepted)
        self.assertEqual(res.attempts_used, 2)
        self.assertIn("dimensional_error", res.error_categories_caught)
        self.assertTrue(len(seen_feedback) == 1)
        self.assertAlmostEqual(res.value or 0.0, 9.0, places=9)

    def test_32_full_24_problem_benchmark_passes(self) -> None:
        from benchmarks.engineering_24_bench import run_benchmark

        summary = run_benchmark()
        self.assertEqual(summary["clean_suite"]["passed"], 24)
        self.assertEqual(summary["adversarial_suite"]["after_harness_errors_caught"], 24)
        self.assertEqual(summary["adversarial_suite"]["after_harness_recovered_correct"], 24)
        self.assertEqual(summary["unrecoverable_rejection_suite"]["rejected"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
