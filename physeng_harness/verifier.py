"""Multi-layer physical sanity, conservation, dimensionless, and stability verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .units import Dimension, DimensionalMismatchError, UnknownUnitError, parse_unit


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single physical verification rule."""

    name: str
    passed: bool
    severity: str  # "info" | "warning" | "error"
    message: str
    value: Optional[float] = None


@dataclass
class VerificationReport:
    """Aggregated physical-audit report for a candidate engineering solution."""

    passed: bool
    score: float  # [0.0, 1.0]
    checks: List[CheckResult] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 4),
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity,
                    "message": c.message,
                    "value": c.value,
                }
                for c in self.checks
            ],
        }


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def canonicalize_sigfigs(value: float, sigfigs: int = 4) -> float:
    """Round a finite float to `sigfigs` significant figures."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot canonicalize non-finite value: {value}")
    if sigfigs < 1:
        raise ValueError("sigfigs must be >= 1")
    if value == 0.0:
        return 0.0
    magnitude = math.floor(math.log10(abs(value)))
    factor = 10.0 ** (sigfigs - 1 - magnitude)
    return round(value * factor) / factor


def within_tolerance(
    actual: float,
    expected: float,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-9,
) -> Tuple[bool, float]:
    """Compare two numbers returning (is_within_tol, relative_error)."""
    if not (math.isfinite(actual) and math.isfinite(expected)):
        return False, float("inf")
    diff = abs(actual - expected)
    denom = max(abs(expected), abs_tol)
    rel_err = diff / denom if abs(expected) > abs_tol else diff
    ok = diff <= max(abs_tol, rel_tol * abs(expected))
    return ok, rel_err


def carnot_efficiency(t_hot_k: float, t_cold_k: float) -> float:
    """Maximum theoretical Carnot thermal efficiency 1 - T_c / T_h."""
    if t_hot_k <= 0.0 or t_cold_k <= 0.0:
        raise ValueError("Absolute temperatures must be strictly > 0 K")
    if t_cold_k >= t_hot_k:
        raise ValueError("T_cold must be strictly less than T_hot")
    return 1.0 - (t_cold_k / t_hot_k)


def check_absolute_temperature(temp_k: float, label: str = "T") -> CheckResult:
    if not is_finite_number(temp_k):
        return CheckResult(
            name=f"abs_temp_{label}",
            passed=False,
            severity="error",
            message=f"{label} is not a finite number ({temp_k})",
        )
    if temp_k <= 0.0:
        return CheckResult(
            name=f"abs_temp_{label}",
            passed=False,
            severity="error",
            message=f"Absolute temperature {label}={temp_k:.4g} K violates Third Law (must be > 0 K)",
            value=float(temp_k),
        )
    return CheckResult(
        name=f"abs_temp_{label}",
        passed=True,
        severity="info",
        message=f"Absolute temperature {label}={temp_k:.4g} K > 0 K",
        value=float(temp_k),
    )


def check_carnot_bound(
    efficiency: float,
    t_hot_k: float,
    t_cold_k: float,
    tol: float = 1e-6,
) -> CheckResult:
    if not (is_finite_number(efficiency) and is_finite_number(t_hot_k) and is_finite_number(t_cold_k)):
        return CheckResult(
            name="carnot_bound",
            passed=False,
            severity="error",
            message="Non-finite efficiency or reservoir temperatures in Carnot check",
        )
    if t_hot_k <= 0.0 or t_cold_k <= 0.0 or t_cold_k >= t_hot_k:
        return CheckResult(
            name="carnot_bound",
            passed=False,
            severity="error",
            message=f"Invalid reservoir temperatures: T_hot={t_hot_k} K, T_cold={t_cold_k} K",
        )
    eta_max = carnot_efficiency(t_hot_k, t_cold_k)
    if efficiency < -tol:
        return CheckResult(
            name="carnot_bound",
            passed=False,
            severity="error",
            message=f"Efficiency {efficiency:.6g} is negative",
            value=float(efficiency),
        )
    if efficiency > eta_max + tol:
        return CheckResult(
            name="carnot_bound",
            passed=False,
            severity="error",
            message=(
                f"Efficiency {efficiency:.6g} exceeds Carnot ceiling "
                f"{eta_max:.6g} (T_h={t_hot_k} K, T_c={t_cold_k} K)"
            ),
            value=float(efficiency),
        )
    return CheckResult(
        name="carnot_bound",
        passed=True,
        severity="info",
        message=f"Efficiency {efficiency:.6g} respects Carnot ceiling {eta_max:.6g}",
        value=float(efficiency),
    )


def check_conservation(
    kind: str,
    total_in: float,
    total_out: float,
    accumulation: float = 0.0,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-9,
) -> CheckResult:
    """Verify balance law: in - out == accumulation."""
    if not all(is_finite_number(x) for x in (total_in, total_out, accumulation)):
        return CheckResult(
            name=f"conservation_{kind}",
            passed=False,
            severity="error",
            message=f"Non-finite terms in {kind} conservation balance",
        )
    residual = (total_in - total_out) - accumulation
    scale = max(abs(total_in), abs(total_out), abs(accumulation), abs_tol)
    rel_res = abs(residual) / scale
    ok = abs(residual) <= max(abs_tol, rel_tol * scale)
    return CheckResult(
        name=f"conservation_{kind}",
        passed=ok,
        severity="info" if ok else "error",
        message=(
            f"{kind.capitalize()} balance OK (residual={residual:.4g}, rel={rel_res:.4g})"
            if ok
            else f"{kind.capitalize()} balance violated (in={total_in}, out={total_out}, "
            f"accum={accumulation}, residual={residual:.4g}, rel={rel_res:.4g})"
        ),
        value=float(rel_res),
    )


# Dimensionless number calculators
def reynolds_number(rho: float, velocity: float, length: float, mu: float) -> float:
    if mu <= 0 or rho <= 0 or length <= 0:
        raise ValueError("rho, length, and dynamic viscosity mu must be > 0")
    return rho * abs(velocity) * length / mu


def mach_number(velocity: float, speed_of_sound: float) -> float:
    if speed_of_sound <= 0:
        raise ValueError("speed_of_sound must be > 0")
    return abs(velocity) / speed_of_sound


def biot_number(h: float, char_length: float, k_solid: float) -> float:
    if k_solid <= 0 or char_length < 0 or h < 0:
        raise ValueError("k_solid must be > 0; h and char_length must be >= 0")
    return h * char_length / k_solid


def fourier_number(alpha: float, time_s: float, char_length: float) -> float:
    if char_length <= 0 or alpha < 0 or time_s < 0:
        raise ValueError("char_length must be > 0; alpha and time_s must be >= 0")
    return alpha * time_s / (char_length**2)


def check_dimensionless_regime(
    number_name: str,
    value: float,
    claimed_regime: Optional[str] = None,
) -> CheckResult:
    """Validate physical bounds and optional flow/thermal regime claims for Re, Ma, Bi, Fo."""
    key = number_name.strip().lower()
    if not is_finite_number(value):
        return CheckResult(
            name=f"dimless_{key}",
            passed=False,
            severity="error",
            message=f"{number_name} is non-finite ({value})",
        )
    if value < 0:
        return CheckResult(
            name=f"dimless_{key}",
            passed=False,
            severity="error",
            message=f"{number_name}={value:.4g} cannot be negative",
            value=float(value),
        )

    detected = ""
    if key in ("re", "reynolds"):
        if value < 2300:
            detected = "laminar"
        elif value <= 4000:
            detected = "transitional"
        else:
            detected = "turbulent"
    elif key in ("ma", "mach"):
        if value < 0.3:
            detected = "incompressible"
        elif value < 1.0:
            detected = "subsonic"
        elif value <= 1.05:
            detected = "sonic"
        elif value < 5.0:
            detected = "supersonic"
        else:
            detected = "hypersonic"
    elif key in ("bi", "biot"):
        detected = "lumped_valid" if value < 0.1 else "spatial_gradient_required"
    elif key in ("fo", "fourier"):
        detected = "early_transient" if value < 0.2 else "diffused"
    else:
        return CheckResult(
            name=f"dimless_{key}",
            passed=True,
            severity="info",
            message=f"{number_name}={value:.4g} is finite and non-negative",
            value=float(value),
        )

    if claimed_regime is not None:
        c_norm = claimed_regime.strip().lower()
        compatible = (
            c_norm == detected
            or (key in ("ma", "mach") and c_norm == "subsonic" and detected == "incompressible")
            or (key in ("bi", "biot") and c_norm == "lumped" and detected == "lumped_valid")
        )
        if not compatible:
            return CheckResult(
                name=f"dimless_{key}",
                passed=False,
                severity="error",
                message=(
                    f"{number_name}={value:.4g} indicates '{detected}', "
                    f"conflicting with claimed regime '{claimed_regime}'"
                ),
                value=float(value),
            )
    return CheckResult(
        name=f"dimless_{key}",
        passed=True,
        severity="info",
        message=f"{number_name}={value:.4g} consistent with regime '{detected}'",
        value=float(value),
    )


def check_routh_hurwitz(coeffs: Sequence[float], label: str = "system") -> CheckResult:
    """Evaluate Routh-Hurwitz asymptotic stability for characteristic polynomial coefficients.

    ``coeffs`` are ordered from highest degree to constant term:
        a_n * s^n + a_{n-1} * s^{n-1} + ... + a_0
    """
    if len(coeffs) < 2:
        return CheckResult(
            name=f"routh_{label}",
            passed=False,
            severity="error",
            message="Characteristic polynomial must have degree >= 1",
        )
    if any(not is_finite_number(c) for c in coeffs):
        return CheckResult(
            name=f"routh_{label}",
            passed=False,
            severity="error",
            message="Non-finite polynomial coefficient in Routh-Hurwitz check",
        )
    # Normalize sign of leading coefficient
    c = [float(x) for x in coeffs]
    if c[0] == 0.0:
        return CheckResult(
            name=f"routh_{label}",
            passed=False,
            severity="error",
            message="Leading polynomial coefficient is zero",
        )
    if c[0] < 0.0:
        c = [-x for x in c]

    # Necessary condition: all coefficients strictly positive
    if any(x <= 0.0 for x in c):
        return CheckResult(
            name=f"routh_{label}",
            passed=False,
            severity="error",
            message=f"Unstable {label}: non-positive polynomial coefficient detected in {c}",
        )

    n = len(c) - 1
    cols = (n + 2) // 2
    table: List[List[float]] = []
    row0 = [c[i] for i in range(0, len(c), 2)]
    row1 = [c[i] for i in range(1, len(c), 2)]
    row0.extend([0.0] * (cols - len(row0)))
    row1.extend([0.0] * (cols - len(row1)))
    table.append(row0)
    table.append(row1)

    for r in range(2, n + 1):
        prev2 = table[r - 2]
        prev1 = table[r - 1]
        if abs(prev1[0]) < 1e-12:
            return CheckResult(
                name=f"routh_{label}",
                passed=False,
                severity="error",
                message=f"Marginal/unstable {label}: zero pivot in Routh row {r - 1}",
            )
        new_row = [0.0] * cols
        for k in range(cols - 1):
            new_row[k] = (prev1[0] * prev2[k + 1] - prev2[0] * prev1[k + 1]) / prev1[0]
        table.append(new_row)

    first_col = [row[0] for row in table]
    if any(v <= 0.0 for v in first_col):
        return CheckResult(
            name=f"routh_{label}",
            passed=False,
            severity="error",
            message=f"Unstable {label}: sign change in Routh first column {[round(v, 4) for v in first_col]}",
        )
    return CheckResult(
        name=f"routh_{label}",
        passed=True,
        severity="info",
        message=f"Stable {label}: all Routh first-column entries > 0",
        value=min(first_col),
    )


def sensitivity_check(
    fn: Callable[[Mapping[str, float]], float],
    params: Mapping[str, float],
    delta_frac: float = 0.01,
    max_elasticity: float = 1e4,
) -> CheckResult:
    """Finite-difference sensitivity perturbation audit around nominal parameters."""
    try:
        base = float(fn(params))
    except Exception as exc:
        return CheckResult(
            name="sensitivity_perturbation",
            passed=False,
            severity="error",
            message=f"Baseline evaluation failed during sensitivity check: {exc}",
        )
    if not math.isfinite(base):
        return CheckResult(
            name="sensitivity_perturbation",
            passed=False,
            severity="error",
            message=f"Non-finite baseline value ({base}) in sensitivity check",
        )

    max_seen = 0.0
    worst_param = ""
    for name, val in params.items():
        if not is_finite_number(val) or val == 0.0:
            continue
        step = abs(val) * delta_frac
        p_plus = dict(params)
        p_minus = dict(params)
        p_plus[name] = val + step
        p_minus[name] = val - step
        try:
            y_plus = float(fn(p_plus))
            y_minus = float(fn(p_minus))
        except Exception as exc:
            return CheckResult(
                name="sensitivity_perturbation",
                passed=False,
                severity="error",
                message=f"Perturbation of '{name}' caused singularity/error: {exc}",
            )
        if not (math.isfinite(y_plus) and math.isfinite(y_minus)):
            return CheckResult(
                name="sensitivity_perturbation",
                passed=False,
                severity="error",
                message=f"Perturbation of '{name}' yielded non-finite output",
            )
        denom = max(abs(base), 1e-12)
        elasticity = abs(y_plus - y_minus) / (2.0 * delta_frac * denom)
        if elasticity > max_seen:
            max_seen = elasticity
            worst_param = name

    if max_seen > max_elasticity:
        return CheckResult(
            name="sensitivity_perturbation",
            passed=False,
            severity="warning",
            message=(
                f"Extreme sensitivity detected for '{worst_param}': "
                f"elasticity={max_seen:.3g} > {max_elasticity:.3g}"
            ),
            value=max_seen,
        )
    return CheckResult(
        name="sensitivity_perturbation",
        passed=True,
        severity="info",
        message=f"Sensitivity well-conditioned (max elasticity={max_seen:.3g} via '{worst_param or 'n/a'}')",
        value=max_seen,
    )


def verify_solution(
    value: Any,
    unit: Optional[str],
    expected_dimension: Optional[Dimension] = None,
    expected_unit: Optional[str] = None,
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    require_positive: bool = False,
    strict_positive: bool = False,
    temperatures_k: Optional[Mapping[str, float]] = None,
    carnot: Optional[Tuple[float, float]] = None,
    conservations: Optional[Sequence[Dict[str, float]]] = None,
    dimensionless_checks: Optional[Sequence[Dict[str, Any]]] = None,
    routh_coeffs: Optional[Sequence[float]] = None,
    sensitivity_fn: Optional[Tuple[Callable[[Mapping[str, float]], float], Mapping[str, float]]] = None,
) -> VerificationReport:
    """Run all configured physical, dimensional, conservation, and numerical checks."""
    checks: List[CheckResult] = []

    # 1. Numeric finiteness
    if not is_finite_number(value):
        checks.append(
            CheckResult(
                name="finite_numeric",
                passed=False,
                severity="error",
                message=f"Candidate answer is not a finite real number: {value!r}",
            )
        )
        return VerificationReport(
            passed=False,
            score=0.0,
            checks=checks,
            violations=[checks[0].message],
        )

    num_val = float(value)
    checks.append(
        CheckResult(
            name="finite_numeric",
            passed=True,
            severity="info",
            message=f"Finite scalar value: {num_val:.6g}",
            value=num_val,
        )
    )

    # 2. Dimensional compatibility check
    target_dim = expected_dimension
    if target_dim is None and expected_unit is not None:
        target_dim = parse_unit(expected_unit).dimension

    si_value = num_val
    if target_dim is not None:
        if unit is None or not str(unit).strip():
            checks.append(
                CheckResult(
                    name="dimensional_check",
                    passed=False,
                    severity="error",
                    message=f"Missing unit; expected dimension [{target_dim}]",
                )
            )
        else:
            try:
                spec = parse_unit(unit)
                if spec.dimension != target_dim:
                    checks.append(
                        CheckResult(
                            name="dimensional_check",
                            passed=False,
                            severity="error",
                            message=(
                                f"Dimensional mismatch: got '{unit}' [{spec.dimension}], "
                                f"expected [{target_dim}] ({target_dim.si_unit_string()})"
                            ),
                        )
                    )
                else:
                    si_value = spec.to_si(num_val)
                    checks.append(
                        CheckResult(
                            name="dimensional_check",
                            passed=True,
                            severity="info",
                            message=f"Dimensions match [{target_dim}] (SI={si_value:.6g})",
                            value=si_value,
                        )
                    )
            except (UnknownUnitError, DimensionalMismatchError) as exc:
                checks.append(
                    CheckResult(
                        name="dimensional_check",
                        passed=False,
                        severity="error",
                        message=f"Invalid unit '{unit}': {exc}",
                    )
                )

    # 3. Sign and explicit bounds (evaluated in expected_unit if supplied, else raw value)
    bound_val = num_val
    if expected_unit is not None and unit is not None:
        try:
            src = parse_unit(unit)
            dst = parse_unit(expected_unit)
            if src.dimension == dst.dimension:
                bound_val = dst.from_si(src.to_si(num_val))
        except Exception:
            pass

    if strict_positive and bound_val <= 0.0:
        checks.append(
            CheckResult(
                name="strict_positive",
                passed=False,
                severity="error",
                message=f"Physical quantity must be strictly > 0, got {bound_val:.6g}",
                value=bound_val,
            )
        )
    elif require_positive and bound_val < 0.0:
        checks.append(
            CheckResult(
                name="non_negative",
                passed=False,
                severity="error",
                message=f"Physical quantity must be >= 0, got {bound_val:.6g}",
                value=bound_val,
            )
        )

    if bounds is not None:
        lo, hi = bounds
        ok_lo = lo is None or bound_val >= lo
        ok_hi = hi is None or bound_val <= hi
        if not (ok_lo and ok_hi):
            checks.append(
                CheckResult(
                    name="physical_bounds",
                    passed=False,
                    severity="error",
                    message=f"Value {bound_val:.6g} outside physical bounds [{lo}, {hi}]",
                    value=bound_val,
                )
            )
        else:
            checks.append(
                CheckResult(
                    name="physical_bounds",
                    passed=True,
                    severity="info",
                    message=f"Value {bound_val:.6g} within bounds [{lo}, {hi}]",
                    value=bound_val,
                )
            )

    # 4. Absolute temperature checks (T > 0 K)
    if temperatures_k:
        for label, tk in temperatures_k.items():
            checks.append(check_absolute_temperature(tk, label=label))

    # 5. Carnot efficiency ceiling
    if carnot is not None:
        t_hot_k, t_cold_k = carnot
        checks.append(check_carnot_bound(bound_val, t_hot_k=t_hot_k, t_cold_k=t_cold_k))

    # 6. Conservation checks
    if conservations:
        for item in conservations:
            checks.append(
                check_conservation(
                    kind=str(item.get("kind", "quantity")),
                    total_in=float(item["in"]),
                    total_out=float(item["out"]),
                    accumulation=float(item.get("accum", 0.0)),
                    rel_tol=float(item.get("rel_tol", 1e-3)),
                )
            )

    # 7. Dimensionless numbers & regimes
    if dimensionless_checks:
        for item in dimensionless_checks:
            checks.append(
                check_dimensionless_regime(
                    number_name=str(item["name"]),
                    value=float(item["value"]),
                    claimed_regime=item.get("regime"),
                )
            )

    # 8. Routh-Hurwitz stability
    if routh_coeffs is not None:
        checks.append(check_routh_hurwitz(routh_coeffs))

    # 9. Sensitivity perturbation audit
    if sensitivity_fn is not None:
        fn, params = sensitivity_fn
        checks.append(sensitivity_check(fn, params))

    violations = [c.message for c in checks if not c.passed and c.severity == "error"]
    warnings = [c.message for c in checks if not c.passed and c.severity == "warning"]
    passed = len(violations) == 0

    if not checks:
        score = 1.0
    else:
        error_pen = len(violations)
        warn_pen = 0.25 * len(warnings)
        raw_score = max(0.0, (len(checks) - error_pen - warn_pen) / len(checks))
        score = raw_score if passed else min(raw_score, 0.49)

    return VerificationReport(
        passed=passed,
        score=score,
        checks=checks,
        violations=violations,
        warnings=warnings,
    )
