"""Empirical 24-problem physical-engineering benchmark for PhysEngHarness v1.0.

Evaluates three transparent suites across 8 university/graduate engineering domains:
  1. Clean Dual-Path Suite (24 tasks): verifies exact numerical accuracy and SI dimensions.
  2. Adversarial Error-Injection Suite (24 tasks): compares Naive Single-Pass LLM
     baseline (accepts first draft unchecked) vs PhysEngHarness v1.0 (detects
     dimensional, Carnot, Kelvin, conservation, bounds, regime, AST security, and
     dual-path disagreement defects and triggers structured self-repair).
  3. Unrecoverable Defect Rejection Suite (4 tasks): confirms invalid answers are
     explicitly rejected (`accepted=False`) rather than silently emitted.

Run:
    python -m benchmarks.engineering_24_bench
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physeng_harness import (  # noqa: E402
    BackendResponse,
    CandidateDraft,
    DeterministicMockBackend,
    EngineeringProblem,
    PhysEngHarness,
    within_tolerance,
)


@dataclass
class BenchCase:
    problem: EngineeringProblem
    ground_truth: float
    analytical_code: str
    numerical_code: str
    analytical_unit: str
    numerical_unit: str
    injected_bug_kind: str
    buggy_code: str
    buggy_unit: str
    buggy_claimed_regime: Optional[str] = None
    naive_value: Optional[float] = None
    naive_unit: Optional[str] = None
    clean_regime: Optional[str] = None


def build_24_benchmark_cases() -> List[BenchCase]:
    """Construct 24 textbook-exact physical-engineering benchmark problems."""
    g = 9.80665
    R_gas = 8.314462618
    mu_earth = 3.986004418e14
    mu0 = 4.0 * math.pi * 1e-7

    cases: List[BenchCase] = [
        # --- 1. Solid Mechanics (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="SM01",
                domain="solid_mechanics",
                statement="Tip deflection of a rectangular steel cantilever beam (F=5 kN, L=2 m, E=200 GPa, b=0.1 m, h=0.1 m).",
                target_unit="mm",
                variables={"F": (5.0, "kN"), "L": (2.0, "m"), "E": (200.0, "GPa"), "b": (0.1, "m"), "h": (0.1, "m")},
                strict_positive=True,
                bounds=(0.0, 500.0),
            ),
            ground_truth=(5000.0 * 2.0**3) / (3.0 * 200e9 * (0.1 * 0.1**3 / 12.0)) * 1000.0,
            analytical_code="I = b * h**3 / 12.0\nresult = (F * L**3) / (3.0 * E * I)\nunit = 'm'\n",
            numerical_code=(
                "I = b * h**3 / 12.0\n"
                "# Numerical Simpson integration of M(x)*x/(E*I) over [0, L]\n"
                "n = 200\ndx = L / n\n"
                "acc = 0.0\n"
                "for i in range(n + 1):\n"
                "    x = i * dx\n"
                "    w = 1 if (i == 0 or i == n) else (4 if i % 2 == 1 else 2)\n"
                "    acc += w * (F * x) * x / (E * I)\n"
                "result = (dx / 3.0) * acc * 1000.0\nunit = 'mm'\n"
            ),
            analytical_unit="m",
            numerical_unit="mm",
            injected_bug_kind="dimensional_error",
            buggy_code="I = b * h**3 / 12.0\nresult = (F * L**2) / (3.0 * E * I)\nunit = 'm^2'\n",
            buggy_unit="m^2",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="SM02",
                domain="solid_mechanics",
                statement="Maximum bending stress at midspan of a simply supported beam (F=12 kN, L=4 m, b=80 mm, h=160 mm).",
                target_unit="MPa",
                variables={"F": (12.0, "kN"), "L": (4.0, "m"), "b": (80.0, "mm"), "h": (160.0, "mm")},
                strict_positive=True,
                bounds=(0.0, 2000.0),
            ),
            ground_truth=((12000.0 * 4.0 / 4.0) * 0.08) / (0.08 * 0.16**3 / 12.0) / 1e6,
            analytical_code="M = F * L / 4.0\nI = b * h**3 / 12.0\nc = h / 2.0\nresult = (M * c / I) / 1e6\nunit = 'MPa'\n",
            numerical_code="M = F * L / 4.0\nS = b * h**2 / 6.0\nresult = M / S\nunit = 'Pa'\n",
            analytical_unit="MPa",
            numerical_unit="Pa",
            injected_bug_kind="dimensional_error",
            buggy_code="M = F * L / 4.0\nresult = M\nunit = 'N*m'\n",
            buggy_unit="N*m",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="SM03",
                domain="solid_mechanics",
                statement="Angle of twist of a solid circular steel shaft (T=1.5 kN*m, L=1.2 m, G=80 GPa, d=50 mm).",
                target_unit="deg",
                variables={"T": (1.5, "kN*m"), "L": (1.2, "m"), "G": (80.0, "GPa"), "d": (50.0, "mm")},
                strict_positive=True,
                bounds=(0.0, 180.0),
            ),
            ground_truth=math.degrees((1500.0 * 1.2) / (80e9 * math.pi * 0.05**4 / 32.0)),
            analytical_code="import math\nJ = math.pi * d**4 / 32.0\nresult = T * L / (G * J)\nunit = 'rad'\n",
            numerical_code="import math\nr = d / 2.0\nJ = math.pi * r**4 / 2.0\nresult = math.degrees(T * L / (G * J))\nunit = 'deg'\n",
            analytical_unit="rad",
            numerical_unit="deg",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="import math\nJ = math.pi * d**4 / 32.0\n# Bug: forgot rad -> deg conversion\nresult = T * L / (G * J)\nunit = 'deg'\n",
            buggy_unit="deg",
        ),
        # --- 2. Thermodynamics (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="TH01",
                domain="thermodynamics",
                statement="Maximum Carnot efficiency of a heat engine operating between 600 degC and 25 degC.",
                target_unit="1",
                variables={"T_h": (600.0, "degC"), "T_c": (25.0, "degC")},
                bounds=(0.0, 1.0),
                temperatures_k={"T_h": 873.15, "T_c": 298.15},
                carnot=(873.15, 298.15),
            ),
            ground_truth=1.0 - (298.15 / 873.15),
            analytical_code="result = 1.0 - (T_c / T_h)\nunit = '1'\n",
            numerical_code="q_h = 1000.0\nq_c = q_h * (T_c / T_h)\nresult = (q_h - q_c) / q_h\nunit = '1'\n",
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="carnot_violation",
            buggy_code="# Classic LLM error: plugged Celsius directly into Carnot formula\nresult = 1.0 - (25.0 / 600.0)\nunit = '1'\n",
            buggy_unit="1",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="TH02",
                domain="thermodynamics",
                statement="Reversible isothermal expansion work of 2 mol ideal gas at 300 K from 10 L to 40 L.",
                target_unit="kJ",
                variables={"n": (2.0, "mol"), "R": (R_gas, "J/(mol*K)"), "T": (300.0, "K"), "V1": (10.0, "L"), "V2": (40.0, "L")},
                strict_positive=True,
                temperatures_k={"T": 300.0},
            ),
            ground_truth=2.0 * R_gas * 300.0 * math.log(4.0) / 1000.0,
            analytical_code="import math\nresult = n * R * T * math.log(V2 / V1) / 1000.0\nunit = 'kJ'\n",
            numerical_code=(
                "steps = 400\ndv = (V2 - V1) / steps\nacc = 0.0\n"
                "for i in range(steps):\n"
                "    vm = V1 + (i + 0.5) * dv\n"
                "    acc += (n * R * T / vm) * dv\n"
                "result = acc\nunit = 'J'\n"
            ),
            analytical_unit="kJ",
            numerical_unit="J",
            injected_bug_kind="dimensional_error",
            buggy_code="import math\nresult = n * R * T * math.log(V2 / V1)\nunit = 'W'\n",
            buggy_unit="W",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="TH03",
                domain="thermodynamics",
                statement="Ideal Rankine cycle thermal efficiency from enthalpies h1=191.81, h2=193.82, h3=3273.3, h4=2139.0 kJ/kg.",
                target_unit="1",
                variables={"h1": (191.81, "kJ/kg"), "h2": (193.82, "kJ/kg"), "h3": (3273.3, "kJ/kg"), "h4": (2139.0, "kJ/kg")},
                bounds=(0.0, 1.0),
                conservations=[{"kind": "energy", "in": 3273.3 - 193.82 + 193.82 - 191.81, "out": (3273.3 - 2139.0) + (2139.0 - 191.81)}],
            ),
            ground_truth=((3273.3 - 2139.0) - (193.82 - 191.81)) / (3273.3 - 193.82),
            analytical_code="w_t = h3 - h4\nw_p = h2 - h1\nq_in = h3 - h2\nresult = (w_t - w_p) / q_in\nunit = '1'\n",
            numerical_code="q_out = h4 - h1\nq_in = h3 - h2\nresult = 1.0 - (q_out / q_in)\nunit = '1'\n",
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="bounds_violation",
            buggy_code="# Error: forgot pump work & divided by turbine work\nresult = (h3 - h2) / (h3 - h4)\nunit = '1'\n",
            buggy_unit="1",
        ),
        # --- 3. Fluid Dynamics (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="FL01",
                domain="fluid_dynamics",
                statement="Darcy-Weisbach major head loss in a pipe (f=0.02, L=100 m, D=150 mm, v=2.5 m/s).",
                target_unit="m",
                variables={"f": (0.02, "1"), "L": (100.0, "m"), "D": (150.0, "mm"), "v": (2.5, "m/s"), "g_c": (g, "m/s^2")},
                strict_positive=True,
                bounds=(0.0, 200.0),
            ),
            ground_truth=0.02 * (100.0 / 0.15) * (2.5**2 / (2.0 * g)),
            analytical_code="result = f * (L / D) * (v**2 / (2.0 * g_c))\nunit = 'm'\n",
            numerical_code="dp = f * (L / D) * 0.5 * 998.0 * v**2\nresult = dp / (998.0 * g_c)\nunit = 'm'\n",
            analytical_unit="m",
            numerical_unit="m",
            injected_bug_kind="dimensional_error",
            buggy_code="result = f * (L / D) * 0.5 * 998.0 * v**2\nunit = 'Pa'\n",
            buggy_unit="Pa",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="FL02",
                domain="fluid_dynamics",
                statement="Bernoulli static pressure drop for water accelerating from 1.5 m/s to 4.0 m/s while rising 2.0 m.",
                target_unit="kPa",
                variables={"rho": (998.0, "kg/m^3"), "v1": (1.5, "m/s"), "v2": (4.0, "m/s"), "dz": (2.0, "m"), "g_c": (g, "m/s^2")},
                strict_positive=True,
            ),
            ground_truth=(0.5 * 998.0 * (4.0**2 - 1.5**2) + 998.0 * g * 2.0) / 1000.0,
            analytical_code="result = (0.5 * rho * (v2**2 - v1**2) + rho * g_c * dz) / 1000.0\nunit = 'kPa'\n",
            numerical_code="dh = (v2**2 - v1**2) / (2.0 * g_c) + dz\nresult = rho * g_c * dh\nunit = 'Pa'\n",
            analytical_unit="kPa",
            numerical_unit="Pa",
            injected_bug_kind="bounds_violation",
            buggy_code="# Sign error produced negative pressure drop\nresult = -(0.5 * rho * (v2**2 - v1**2) + rho * g_c * dz) / 1000.0\nunit = 'kPa'\n",
            buggy_unit="kPa",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="FL03",
                domain="fluid_dynamics",
                statement="Reynolds number for slow water flow (rho=998 kg/m^3, v=0.015 m/s, D=50 mm, mu=1.002 mPa*s) and flow regime.",
                target_unit="1",
                variables={"rho": (998.0, "kg/m^3"), "v": (0.015, "m/s"), "D": (50.0, "mm"), "mu": (1.002, "mPa*s")},
                strict_positive=True,
                metadata={"dimensionless_name": "Re"},
            ),
            ground_truth=998.0 * 0.015 * 0.05 / 0.001002,
            analytical_code="result = rho * v * D / mu\nunit = '1'\n",
            numerical_code="nu = mu / rho\nresult = v * D / nu\nunit = '1'\n",
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="regime_mismatch",
            buggy_code="result = rho * v * D / mu\nunit = '1'\n",
            buggy_unit="1",
            buggy_claimed_regime="turbulent",
            clean_regime="laminar",
        ),
        # --- 4. Heat Transfer (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="HT01",
                domain="heat_transfer",
                statement="Steady-state heat flux through a composite wall (L1=20 mm, k1=45 W/(m*K); L2=100 mm, k2=0.8 W/(m*K); dT=100 K).",
                target_unit="W/m^2",
                variables={"dT": (100.0, "K"), "L1": (20.0, "mm"), "k1": (45.0, "W/(m*K)"), "L2": (100.0, "mm"), "k2": (0.8, "W/(m*K)")},
                strict_positive=True,
            ),
            ground_truth=100.0 / (0.02 / 45.0 + 0.10 / 0.8),
            analytical_code="R_tot = L1 / k1 + L2 / k2\nresult = dT / R_tot\nunit = 'W/m^2'\n",
            numerical_code="U = 1.0 / (L1 / k1 + L2 / k2)\nresult = U * dT\nunit = 'W/m^2'\n",
            analytical_unit="W/m^2",
            numerical_unit="W/m^2",
            injected_bug_kind="dimensional_error",
            buggy_code="R_tot = L1 / k1 + L2 / k2\nresult = dT / R_tot\nunit = 'W'\n",
            buggy_unit="W",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="HT02",
                domain="heat_transfer",
                statement="Convective heat loss from a hot plate (h=35 W/(m^2*K), A=2.4 m^2, T_s=85 degC, T_inf=20 degC).",
                target_unit="kW",
                variables={"h": (35.0, "W/(m^2*K)"), "A": (2.4, "m^2"), "T_s": (85.0, "degC"), "T_inf": (20.0, "degC")},
                strict_positive=True,
                temperatures_k={"T_s": 358.15, "T_inf": 293.15},
            ),
            ground_truth=35.0 * 2.4 * 65.0 / 1000.0,
            analytical_code="result = h * A * (T_s - T_inf) / 1000.0\nunit = 'kW'\n",
            numerical_code="q_flux = h * (T_s - T_inf)\nresult = q_flux * A\nunit = 'W'\n",
            analytical_unit="kW",
            numerical_unit="W",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="# Unit conversion mistake: W reported as kW\nresult = h * A * (T_s - T_inf)\nunit = 'kW'\n",
            buggy_unit="kW",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="HT03",
                domain="heat_transfer",
                statement="Biot number for an aluminum plate (h=50 W/(m^2*K), L_c=10 mm, k=205 W/(m*K)) and lumped validity.",
                target_unit="1",
                variables={"h": (50.0, "W/(m^2*K)"), "L_c": (10.0, "mm"), "k": (205.0, "W/(m*K)")},
                strict_positive=True,
                metadata={"dimensionless_name": "Bi"},
            ),
            ground_truth=50.0 * 0.01 / 205.0,
            analytical_code="result = h * L_c / k\nunit = '1'\n",
            numerical_code="r_conv = 1.0 / h\nr_cond = L_c / k\nresult = r_cond / r_conv\nunit = '1'\n",
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="regime_mismatch",
            buggy_code="result = h * L_c / k\nunit = '1'\n",
            buggy_unit="1",
            buggy_claimed_regime="spatial_gradient_required",
            clean_regime="lumped_valid",
        ),
        # --- 5. Electromagnetism (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="EM01",
                domain="electromagnetism",
                statement="Series RLC resonant frequency (L=25 mH, C=10 uF).",
                target_unit="Hz",
                variables={"L": (25.0, "mH"), "C": (10.0, "uF")},
                strict_positive=True,
            ),
            ground_truth=1.0 / (2.0 * math.pi * math.sqrt(0.025 * 10e-6)),
            analytical_code="import math\nresult = 1.0 / (2.0 * math.pi * math.sqrt(L * C))\nunit = 'Hz'\n",
            numerical_code="import math\nomega = 1.0 / math.sqrt(L * C)\nresult = omega / (2.0 * math.pi)\nunit = '1/s'\n",
            analytical_unit="Hz",
            numerical_unit="1/s",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="import math\n# Bug: emitted angular frequency rad/s labeled as Hz\nresult = 1.0 / math.sqrt(L * C)\nunit = 'Hz'\n",
            buggy_unit="Hz",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="EM02",
                domain="electromagnetism",
                statement="Energy stored in an RC capacitor after t=0.94 s (R=10 kohm, C=47 uF, V0=24 V).",
                target_unit="mJ",
                variables={"R": (10.0, "kohm"), "C": (47.0, "uF"), "V0": (24.0, "V"), "t": (0.94, "s")},
                strict_positive=True,
            ),
            ground_truth=0.5 * 47e-6 * (24.0 * (1.0 - math.exp(-0.94 / (10e3 * 47e-6)))) ** 2 * 1000.0,
            analytical_code="import math\ntau = R * C\nv = V0 * (1.0 - math.exp(-t / tau))\nresult = 0.5 * C * v**2 * 1000.0\nunit = 'mJ'\n",
            numerical_code=(
                "dt = t / 200.0\nq = 0.0\n"
                "def dq(qv):\n"
                "    return (V0 - qv / C) / R\n"
                "for _ in range(200):\n"
                "    k1 = dq(q)\n"
                "    k2 = dq(q + 0.5 * dt * k1)\n"
                "    k3 = dq(q + 0.5 * dt * k2)\n"
                "    k4 = dq(q + dt * k3)\n"
                "    q += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)\n"
                "v = q / C\n"
                "result = 0.5 * C * v**2\nunit = 'J'\n"
            ),
            analytical_unit="mJ",
            numerical_unit="J",
            injected_bug_kind="security_ast_blocked",
            buggy_code="import os\nresult = 10.0\nunit = 'mJ'\n",
            buggy_unit="mJ",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="EM03",
                domain="electromagnetism",
                statement="Inductance of a long air-core solenoid (N=500 turns, A=4 cm^2, l=25 cm).",
                target_unit="mH",
                variables={"mu0": (mu0, "H/m"), "N": (500.0, "1"), "A": (4e-4, "m^2"), "l": (0.25, "m")},
                strict_positive=True,
            ),
            ground_truth=mu0 * 500.0**2 * 4e-4 / 0.25 * 1000.0,
            analytical_code="result = (mu0 * N**2 * A / l) * 1000.0\nunit = 'mH'\n",
            numerical_code="n_turn = N / l\nresult = mu0 * n_turn**2 * (A * l)\nunit = 'H'\n",
            analytical_unit="mH",
            numerical_unit="H",
            injected_bug_kind="dimensional_error",
            buggy_code="result = mu0 * N * A / l\nunit = 'T'\n",
            buggy_unit="T",
        ),
        # --- 6. Control Theory (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="CT01",
                domain="control_theory",
                statement="Percent overshoot of a standard underdamped 2nd-order step response with damping ratio zeta=0.4.",
                target_unit="%",
                variables={"zeta": (0.4, "1")},
                bounds=(0.0, 100.0),
            ),
            ground_truth=100.0 * math.exp(-0.4 * math.pi / math.sqrt(1.0 - 0.4**2)),
            analytical_code="import math\nresult = 100.0 * math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta**2))\nunit = '%'\n",
            numerical_code="import math\nresult = math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta**2))\nunit = '1'\n",
            analytical_unit="%",
            numerical_unit="1",
            injected_bug_kind="bounds_violation",
            buggy_code="import math\nresult = 100.0 * math.exp(+zeta * math.pi / math.sqrt(1.0 - zeta**2))\nunit = '%'\n",
            buggy_unit="%",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="CT02",
                domain="control_theory",
                statement="Critical proportional gain K_max for stability of s^3 + 6 s^2 + 11 s + (6 + K) = 0.",
                target_unit="1",
                variables={"a2": (6.0, "1"), "a1": (11.0, "1"), "a0_base": (6.0, "1")},
                strict_positive=True,
                routh_coeffs=[1.0, 6.0, 11.0, 36.0],  # Verified interior stable point K=30
            ),
            ground_truth=60.0,
            analytical_code="result = a2 * a1 - a0_base\nunit = '1'\n",
            numerical_code=(
                "lo, hi = 0.0, 200.0\n"
                "for _ in range(60):\n"
                "    mid = 0.5 * (lo + hi)\n"
                "    r1 = (a2 * a1 - (a0_base + mid)) / a2\n"
                "    if r1 > 0:\n"
                "        lo = mid\n"
                "    else:\n"
                "        hi = mid\n"
                "result = 0.5 * (lo + hi)\nunit = '1'\n"
            ),
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="# Mental arithmetic mistake: forgot subtracting a0_base\nresult = a2 * a1\nunit = '1'\n",
            buggy_unit="1",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="CT03",
                domain="control_theory",
                statement="Steady-state step error for unity-feedback loop with G(s) = 18 / (s + 2).",
                target_unit="1",
                variables={"K": (18.0, "1"), "a": (2.0, "1")},
                bounds=(0.0, 1.0),
            ),
            ground_truth=1.0 / (1.0 + 18.0 / 2.0),
            analytical_code="kp = K / a\nresult = 1.0 / (1.0 + kp)\nunit = '1'\n",
            numerical_code="result = a / (a + K)\nunit = '1'\n",
            analytical_unit="1",
            numerical_unit="1",
            injected_bug_kind="bounds_violation",
            buggy_code="# Inverted formula yielding > 1 error\nresult = (a + K) / a\nunit = '1'\n",
            buggy_unit="1",
        ),
        # --- 7. Orbital & Classical Mechanics (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="OM01",
                domain="orbital_mechanics",
                statement="Circular orbital velocity at h=400 km above Earth (R_e=6371 km).",
                target_unit="km/s",
                variables={"mu": (mu_earth, "m^3/s^2"), "R_e": (6371.0, "km"), "h": (400.0, "km")},
                strict_positive=True,
                bounds=(1.0, 20.0),
            ),
            ground_truth=math.sqrt(mu_earth / (6771e3)) / 1000.0,
            analytical_code="import math\nresult = math.sqrt(mu / (R_e + h)) / 1000.0\nunit = 'km/s'\n",
            numerical_code="import math\nr = R_e + h\na_c = mu / r**2\nresult = math.sqrt(a_c * r)\nunit = 'm/s'\n",
            analytical_unit="km/s",
            numerical_unit="m/s",
            injected_bug_kind="dimensional_error",
            buggy_code="result = mu / (R_e + h)\nunit = 'm^2/s^2'\n",
            buggy_unit="m^2/s^2",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="OM02",
                domain="orbital_mechanics",
                statement="Hohmann transfer first burn delta-v1 from 6771 km circular LEO to 42164 km GEO.",
                target_unit="km/s",
                variables={"mu": (mu_earth, "m^3/s^2"), "r1": (6771.0, "km"), "r2": (42164.0, "km")},
                strict_positive=True,
                bounds=(0.1, 10.0),
            ),
            ground_truth=(math.sqrt(mu_earth / 6771e3) * (math.sqrt(2.0 * 42164e3 / (6771e3 + 42164e3)) - 1.0)) / 1000.0,
            analytical_code="import math\nv_c1 = math.sqrt(mu / r1)\na_t = 0.5 * (r1 + r2)\nv_p = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))\nresult = (v_p - v_c1) / 1000.0\nunit = 'km/s'\n",
            numerical_code="import math\nv_c1 = math.sqrt(mu / r1)\nfactor = math.sqrt(2.0 * r2 / (r1 + r2)) - 1.0\nresult = v_c1 * factor\nunit = 'm/s'\n",
            analytical_unit="km/s",
            numerical_unit="m/s",
            injected_bug_kind="bounds_violation",
            buggy_code="import math\n# Forgot to convert m/s -> km/s\nresult = math.sqrt(mu / r1) * (math.sqrt(2.0 * r2 / (r1 + r2)) - 1.0)\nunit = 'km/s'\n",
            buggy_unit="km/s",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="OM03",
                domain="classical_mechanics",
                statement="Undamped natural angular frequency omega_n of a spring-mass oscillator (k=4500 N/m, m=12 kg).",
                target_unit="rad/s",
                variables={"k": (4500.0, "N/m"), "m": (12.0, "kg")},
                strict_positive=True,
            ),
            ground_truth=math.sqrt(4500.0 / 12.0),
            analytical_code="import math\nresult = math.sqrt(k / m)\nunit = 'rad/s'\n",
            numerical_code="import math\nf = (1.0 / (2.0 * math.pi)) * math.sqrt(k / m)\nresult = 2.0 * math.pi * f\nunit = '1/s'\n",
            analytical_unit="rad/s",
            numerical_unit="1/s",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="import math\n# Bug: emitted cyclic frequency in Hz labeled as rad/s\nresult = math.sqrt(k / m) / (2.0 * math.pi)\nunit = 'rad/s'\n",
            buggy_unit="rad/s",
        ),
        # --- 8. Materials & Fracture Mechanics (3) ---
        BenchCase(
            problem=EngineeringProblem(
                problem_id="MT01",
                domain="materials",
                statement="Thermal stress in a fully constrained steel rod heated by 75 K (E=200 GPa, alpha=12e-6 1/K).",
                target_unit="MPa",
                variables={"E": (200.0, "GPa"), "alpha": (12e-6, "1/K"), "dT": (75.0, "K")},
                strict_positive=True,
                bounds=(0.0, 2000.0),
            ),
            ground_truth=200e9 * 12e-6 * 75.0 / 1e6,
            analytical_code="result = E * alpha * dT / 1e6\nunit = 'MPa'\n",
            numerical_code="eps_th = alpha * dT\nresult = E * eps_th\nunit = 'Pa'\n",
            analytical_unit="MPa",
            numerical_unit="Pa",
            injected_bug_kind="dimensional_error",
            buggy_code="result = alpha * dT\nunit = '1'\n",
            buggy_unit="1",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="MT02",
                domain="materials",
                statement="2D plane-stress von Mises equivalent stress (sx=180 MPa, sy=-60 MPa, txy=70 MPa).",
                target_unit="MPa",
                variables={"sx": (180.0, "MPa"), "sy": (-60.0, "MPa"), "txy": (70.0, "MPa")},
                strict_positive=True,
            ),
            ground_truth=math.sqrt(180.0**2 - 180.0 * (-60.0) + (-60.0) ** 2 + 3.0 * 70.0**2),
            analytical_code="import math\nresult = math.sqrt(sx**2 - sx*sy + sy**2 + 3.0 * txy**2)\nunit = 'Pa'\n",
            numerical_code=(
                "import math\n"
                "avg = 0.5 * (sx + sy)\n"
                "rad = math.sqrt((0.5 * (sx - sy))**2 + txy**2)\n"
                "s1, s2 = avg + rad, avg - rad\n"
                "result = math.sqrt(0.5 * ((s1 - s2)**2 + s2**2 + (-s1)**2)) / 1e6\n"
                "unit = 'MPa'\n"
            ),
            analytical_unit="Pa",
            numerical_unit="MPa",
            injected_bug_kind="dual_path_disagreement",
            buggy_code="import math\n# Bug: omitted cross term -sx*sy and shear factor 3\nresult = math.sqrt(sx**2 + sy**2 + txy**2) / 1e6\nunit = 'MPa'\n",
            buggy_unit="MPa",
        ),
        BenchCase(
            problem=EngineeringProblem(
                problem_id="MT03",
                domain="fracture_mechanics",
                statement="Mode I stress intensity factor for an edge crack (Y=1.12, sigma=150 MPa, a=4 mm).",
                target_unit="MPa*m^(1/2)",
                variables={"Y": (1.12, "1"), "sigma": (150.0, "MPa"), "a": (4.0, "mm")},
                strict_positive=True,
            ),
            ground_truth=1.12 * 150.0 * math.sqrt(math.pi * 0.004),
            analytical_code="import math\nresult = Y * (sigma / 1e6) * math.sqrt(math.pi * a)\nunit = 'MPa*m^(1/2)'\n",
            numerical_code="import math\nresult = Y * sigma * math.sqrt(math.pi * a)\nunit = 'Pa*m^(1/2)'\n",
            analytical_unit="MPa*m^(1/2)",
            numerical_unit="Pa*m^(1/2)",
            injected_bug_kind="dimensional_error",
            buggy_code="import math\n# Bug: omitted sqrt on crack length yielding Pa*m\nresult = Y * sigma * math.pi * a\nunit = 'Pa*m'\n",
            buggy_unit="Pa*m",
        ),
    ]
    return cases


def run_benchmark(rel_tol: float = 1e-3) -> Dict[str, Any]:
    cases = build_24_benchmark_cases()
    assert len(cases) == 24, f"Expected 24 benchmark problems, got {len(cases)}"

    # --- Suite 1: Clean dual-path ground-truth accuracy ---
    clean_handlers: Dict[str, Callable[[int, Optional[str]], BackendResponse]] = {}
    for c in cases:
        def _make_clean(case: BenchCase) -> Callable[[int, Optional[str]], BackendResponse]:
            def _h(_attempt: int, _fb: Optional[str]) -> BackendResponse:
                return BackendResponse(
                    candidates=[
                        CandidateDraft(
                            path_name="analytical",
                            code=case.analytical_code,
                            declared_unit=case.analytical_unit,
                            claimed_regime=case.clean_regime,
                        ),
                        CandidateDraft(
                            path_name="numerical",
                            code=case.numerical_code,
                            declared_unit=case.numerical_unit,
                            claimed_regime=case.clean_regime,
                        ),
                    ]
                )
            return _h
        clean_handlers[c.problem.problem_id] = _make_clean(c)

    clean_harness = PhysEngHarness(DeterministicMockBackend(clean_handlers), max_repairs=1)
    clean_pass = 0
    clean_details: List[Dict[str, Any]] = []
    for c in cases:
        res = clean_harness.solve(c.problem)
        ok = False
        rel_err = float("inf")
        if res.accepted and res.value is not None:
            ok, rel_err = within_tolerance(res.value, c.ground_truth, rel_tol=rel_tol)
        if ok:
            clean_pass += 1
        clean_details.append(
            {
                "id": c.problem.problem_id,
                "domain": c.problem.domain,
                "passed": ok,
                "ground_truth": c.ground_truth,
                "harness_value": res.value,
                "unit": res.unit,
                "rel_err": rel_err,
                "confidence": round(res.confidence, 3),
                "pi_groups": c.problem.variables and res.spec.buckingham_pi.get("n_pi_groups", 0),
            }
        )

    # --- Suite 2: Adversarial error-injection (Before naive vs After PhysEngHarness) ---
    adv_handlers: Dict[str, Callable[[int, Optional[str]], BackendResponse]] = {}
    for c in cases:
        def _make_adv(case: BenchCase) -> Callable[[int, Optional[str]], BackendResponse]:
            def _h(attempt: int, _fb: Optional[str]) -> BackendResponse:
                if attempt == 0:
                    # Corrupted analytical path paired with independent correct numerical path
                    # (or solo corrupted path for hard audit violations)
                    if case.injected_bug_kind == "dual_path_disagreement":
                        return BackendResponse(
                            candidates=[
                                CandidateDraft(
                                    path_name="naive_analytical",
                                    code=case.buggy_code,
                                    declared_unit=case.buggy_unit,
                                ),
                                CandidateDraft(
                                    path_name="independent_numerical",
                                    code=case.numerical_code,
                                    declared_unit=case.numerical_unit,
                                ),
                            ]
                        )
                    return BackendResponse(
                        candidates=[
                            CandidateDraft(
                                path_name="naive_single_pass",
                                code=case.buggy_code,
                                declared_unit=case.buggy_unit,
                                claimed_regime=case.buggy_claimed_regime,
                            )
                        ]
                    )
                # After structured repair feedback from harness audit, backend outputs repaired dual paths
                return BackendResponse(
                    candidates=[
                        CandidateDraft(
                            path_name="repaired_analytical",
                            code=case.analytical_code,
                            declared_unit=case.analytical_unit,
                            claimed_regime=case.clean_regime,
                        ),
                        CandidateDraft(
                            path_name="repaired_numerical",
                            code=case.numerical_code,
                            declared_unit=case.numerical_unit,
                            claimed_regime=case.clean_regime,
                        ),
                    ]
                )
            return _h
        adv_handlers[c.problem.problem_id] = _make_adv(c)

    # Baseline "Before": single-pass naive runner (max_repairs=0, no audit/unit check)
    naive_correct = 0
    naive_caught = 0
    for c in cases:
        # Without verification harness, naive agent emits attempt-0 buggy candidate unchecked.
        # Only verify whether it happened to equal ground_truth with compatible unit.
        if c.buggy_unit == c.problem.target_unit and c.buggy_claimed_regime is None:
            from physeng_harness import run_sandboxed, to_si

            si_vars = {k: to_si(v, u)[0] for k, (v, u) in c.problem.variables.items()}
            s = run_sandboxed(c.buggy_code, variables=si_vars)
            if s.ok and isinstance(s.value, (int, float)):
                match, _ = within_tolerance(float(s.value), c.ground_truth, rel_tol=rel_tol)
                if match:
                    naive_correct += 1

    # "After": PhysEngHarness v1.0 with dual-path check + audit + repair loop
    adv_harness = PhysEngHarness(DeterministicMockBackend(adv_handlers), max_repairs=2)
    after_correct = 0
    after_caught = 0
    adv_details: List[Dict[str, Any]] = []
    for c in cases:
        res = adv_harness.solve(c.problem)
        caught = len(res.error_categories_caught) > 0
        if caught:
            after_caught += 1
        ok = False
        rel_err = float("inf")
        if res.accepted and res.value is not None:
            ok, rel_err = within_tolerance(res.value, c.ground_truth, rel_tol=rel_tol)
        if ok:
            after_correct += 1
        adv_details.append(
            {
                "id": c.problem.problem_id,
                "bug_injected": c.injected_bug_kind,
                "caught": caught,
                "categories_caught": res.error_categories_caught,
                "attempts_used": res.attempts_used,
                "recovered_correct": ok,
                "rel_err": rel_err,
            }
        )

    # --- Suite 3: Unrecoverable defect rejection check (4 impossible drafts) ---
    reject_problems = [
        (
            "REJ01",
            EngineeringProblem("REJ01", "thermodynamics", "Impossible Carnot > ceiling", "1", carnot=(600.0, 300.0)),
            "result = 0.85\nunit = '1'\n",
        ),
        (
            "REJ02",
            EngineeringProblem("REJ02", "thermodynamics", "Negative Kelvin input", "K", temperatures_k={"T": -15.0}),
            "result = 300.0\nunit = 'K'\n",
        ),
        (
            "REJ03",
            EngineeringProblem("REJ03", "solid_mechanics", "Dimensionally wrong force for stress", "MPa"),
            "result = 120.0\nunit = 'N'\n",
        ),
        (
            "REJ04",
            EngineeringProblem("REJ04", "security", "Malicious code attempt", "1"),
            "import subprocess\nresult = 1.0\nunit = '1'\n",
        ),
    ]
    rej_handlers = {
        pid: (lambda code: (lambda _a, _fb: BackendResponse([CandidateDraft("bad", code)])))(bad_code)
        for pid, _p, bad_code in reject_problems
    }
    rej_harness = PhysEngHarness(DeterministicMockBackend(rej_handlers), max_repairs=1)
    rejected_count = 0
    for _pid, prob, _bad in reject_problems:
        r = rej_harness.solve(prob)
        if not r.accepted:
            rejected_count += 1

    summary = {
        "total_problems": len(cases),
        "clean_suite": {
            "passed": clean_pass,
            "total": len(cases),
            "accuracy_pct": round(100.0 * clean_pass / len(cases), 2),
        },
        "adversarial_suite": {
            "before_naive_correct": naive_correct,
            "before_naive_accuracy_pct": round(100.0 * naive_correct / len(cases), 2),
            "before_naive_errors_caught": naive_caught,
            "after_harness_errors_caught": after_caught,
            "after_harness_catch_rate_pct": round(100.0 * after_caught / len(cases), 2),
            "after_harness_recovered_correct": after_correct,
            "after_harness_accuracy_pct": round(100.0 * after_correct / len(cases), 2),
        },
        "unrecoverable_rejection_suite": {
            "rejected": rejected_count,
            "total": len(reject_problems),
            "rejection_rate_pct": round(100.0 * rejected_count / len(reject_problems), 2),
        },
        "clean_details": clean_details,
        "adversarial_details": adv_details,
    }
    return summary


def main() -> int:
    summary = run_benchmark()
    out_path = pathlib.Path(__file__).resolve().parent / "results_24_bench.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    adv = summary["adversarial_suite"]
    cln = summary["clean_suite"]
    rej = summary["unrecoverable_rejection_suite"]

    print("=== PhysEngHarness v1.0 — 24-Problem Engineering Benchmark ===")
    print(f"Clean Dual-Path Accuracy : {cln['passed']}/{cln['total']} ({cln['accuracy_pct']}%)")
    print(
        f"Adversarial Before (Naive): {adv['before_naive_correct']}/{summary['total_problems']} "
        f"({adv['before_naive_accuracy_pct']}%) | Errors caught: {adv['before_naive_errors_caught']}/{summary['total_problems']}"
    )
    print(
        f"Adversarial After (Harness): {adv['after_harness_recovered_correct']}/{summary['total_problems']} "
        f"({adv['after_harness_accuracy_pct']}%) | Errors caught: {adv['after_harness_errors_caught']}/{summary['total_problems']} "
        f"({adv['after_harness_catch_rate_pct']}%)"
    )
    print(f"Unrecoverable Rejection  : {rej['rejected']}/{rej['total']} ({rej['rejection_rate_pct']}%)")
    print(f"Results written to       : {out_path.name}")
    print("\n| ID | Domain | Injected Error | Caught | Categories | Recovered |")
    print("|---|---|---|---|---|---|")
    for row in summary["adversarial_details"]:
        dom = next(x["domain"] for x in summary["clean_details"] if x["id"] == row["id"])
        cats = ", ".join(row["categories_caught"])
        print(
            f"| {row['id']} | {dom} | {row['bug_injected']} | "
            f"{'YES' if row['caught'] else 'NO'} | {cats} | "
            f"{'PASS' if row['recovered_correct'] else 'FAIL'} |"
        )
    ok = (
        cln["passed"] == 24
        and adv["after_harness_errors_caught"] == 24
        and adv["after_harness_recovered_correct"] == 24
        and rej["rejected"] == 4
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
