"""Exact 7-base-dimension SI algebra, unit conversions, and Buckingham-Pi analysis.

Base dimensions follow the SI 7-tuple convention:
    [M, L, T, I, Theta, N, J]
corresponding to mass (kg), length (m), time (s), electric current (A),
thermodynamic temperature (K), amount of substance (mol), and luminous intensity (cd).

Exponents are stored as exact ``fractions.Fraction`` values so fractional
dimensions (e.g., sqrt(L), fracture toughness Pa*m^(1/2)) remain exact without
floating-point drift.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

BASE_SYMBOLS: Tuple[str, ...] = ("M", "L", "T", "I", "Θ", "N", "J")
BASE_SI_UNITS: Tuple[str, ...] = ("kg", "m", "s", "A", "K", "mol", "cd")

ExponentLike = Union[int, Fraction, str]
NumberLike = Union[int, float]


class DimensionalMismatchError(ValueError):
    """Raised when an operation combines incompatible physical dimensions."""


class UnknownUnitError(ValueError):
    """Raised when a unit token or expression cannot be parsed."""


def _to_frac(value: ExponentLike) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        return Fraction(value).limit_denominator(120)
    return Fraction(str(value))


@dataclass(frozen=True)
class Dimension:
    """Immutable SI 7-base-dimension vector [M, L, T, I, Θ, N, J]."""

    M: Fraction = Fraction(0)
    L: Fraction = Fraction(0)
    T: Fraction = Fraction(0)
    I: Fraction = Fraction(0)
    Theta: Fraction = Fraction(0)
    N: Fraction = Fraction(0)
    J: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "M", _to_frac(self.M))
        object.__setattr__(self, "L", _to_frac(self.L))
        object.__setattr__(self, "T", _to_frac(self.T))
        object.__setattr__(self, "I", _to_frac(self.I))
        object.__setattr__(self, "Theta", _to_frac(self.Theta))
        object.__setattr__(self, "N", _to_frac(self.N))
        object.__setattr__(self, "J", _to_frac(self.J))

    @classmethod
    def from_vector(cls, vec: Sequence[ExponentLike]) -> "Dimension":
        if len(vec) != 7:
            raise ValueError(f"Expected 7 base-dimension exponents, got {len(vec)}")
        return cls(*(_to_frac(x) for x in vec))

    def as_vector(self) -> Tuple[Fraction, ...]:
        return (self.M, self.L, self.T, self.I, self.Theta, self.N, self.J)

    def is_dimensionless(self) -> bool:
        return all(v == 0 for v in self.as_vector())

    def __mul__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension.from_vector([a + b for a, b in zip(self.as_vector(), other.as_vector())])

    def __truediv__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension.from_vector([a - b for a, b in zip(self.as_vector(), other.as_vector())])

    def __pow__(self, exponent: ExponentLike) -> "Dimension":
        exp = _to_frac(exponent)
        return Dimension.from_vector([a * exp for a in self.as_vector()])

    def sqrt(self) -> "Dimension":
        return self ** Fraction(1, 2)

    def format(self) -> str:
        parts: List[str] = []
        for sym, exp in zip(BASE_SYMBOLS, self.as_vector()):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(sym)
            elif exp.denominator == 1:
                parts.append(f"{sym}^{exp.numerator}")
            else:
                parts.append(f"{sym}^({exp.numerator}/{exp.denominator})")
        return "·".join(parts) if parts else "1"

    def si_unit_string(self) -> str:
        parts: List[str] = []
        for unit, exp in zip(BASE_SI_UNITS, self.as_vector()):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(unit)
            elif exp.denominator == 1:
                parts.append(f"{unit}^{exp.numerator}")
            else:
                parts.append(f"{unit}^({exp.numerator}/{exp.denominator})")
        return "·".join(parts) if parts else "1"

    def __str__(self) -> str:
        return self.format()


# Canonical dimensions
DIMENSIONLESS = Dimension()
MASS = Dimension(M=1)
LENGTH = Dimension(L=1)
TIME = Dimension(T=1)
CURRENT = Dimension(I=1)
TEMPERATURE = Dimension(Theta=1)
AMOUNT = Dimension(N=1)
LUMINOUS = Dimension(J=1)

AREA = LENGTH**2
VOLUME = LENGTH**3
VELOCITY = LENGTH / TIME
ACCELERATION = LENGTH / TIME**2
FORCE = MASS * ACCELERATION
PRESSURE = FORCE / AREA
ENERGY = FORCE * LENGTH
POWER = ENERGY / TIME
FREQUENCY = DIMENSIONLESS / TIME
CHARGE = CURRENT * TIME
VOLTAGE = POWER / CURRENT
RESISTANCE = VOLTAGE / CURRENT
CAPACITANCE = CHARGE / VOLTAGE
INDUCTANCE = VOLTAGE * TIME / CURRENT
MAGNETIC_FLUX = VOLTAGE * TIME
MAGNETIC_FIELD = MAGNETIC_FLUX / AREA
CONDUCTANCE = DIMENSIONLESS / RESISTANCE
ENTROPY = ENERGY / TEMPERATURE
SPECIFIC_HEAT = ENERGY / (MASS * TEMPERATURE)
THERMAL_CONDUCTIVITY = POWER / (LENGTH * TEMPERATURE)
HEAT_TRANSFER_COEFF = POWER / (AREA * TEMPERATURE)
DYNAMIC_VISCOSITY = PRESSURE * TIME
KINEMATIC_VISCOSITY = AREA / TIME
DENSITY = MASS / VOLUME
TORQUE = FORCE * LENGTH
MASS_FLOW = MASS / TIME
VOL_FLOW = VOLUME / TIME
STRESS_INTENSITY = PRESSURE * LENGTH.sqrt()


@dataclass(frozen=True)
class UnitSpec:
    """Linear scale to SI plus optional affine offset (used for degC / degF)."""

    dimension: Dimension
    scale: float
    offset: float = 0.0  # si_value = value * scale + offset

    def to_si(self, value: float) -> float:
        return value * self.scale + self.offset

    def from_si(self, si_value: float) -> float:
        return (si_value - self.offset) / self.scale


def _build_unit_registry() -> Dict[str, UnitSpec]:
    u: Dict[str, UnitSpec] = {
        # Dimensionless & angle
        "1": UnitSpec(DIMENSIONLESS, 1.0),
        "dimensionless": UnitSpec(DIMENSIONLESS, 1.0),
        "unitless": UnitSpec(DIMENSIONLESS, 1.0),
        "pct": UnitSpec(DIMENSIONLESS, 0.01),
        "%": UnitSpec(DIMENSIONLESS, 0.01),
        "rad": UnitSpec(DIMENSIONLESS, 1.0),
        "sr": UnitSpec(DIMENSIONLESS, 1.0),
        "deg": UnitSpec(DIMENSIONLESS, math.pi / 180.0),
        "degree": UnitSpec(DIMENSIONLESS, math.pi / 180.0),
        "degrees": UnitSpec(DIMENSIONLESS, math.pi / 180.0),
        "°": UnitSpec(DIMENSIONLESS, math.pi / 180.0),
        "rev": UnitSpec(DIMENSIONLESS, 2.0 * math.pi),
        "cycle": UnitSpec(DIMENSIONLESS, 2.0 * math.pi),
        "strain": UnitSpec(DIMENSIONLESS, 1.0),
        # Base & prefixed SI length
        "m": UnitSpec(LENGTH, 1.0),
        "pm": UnitSpec(LENGTH, 1e-12),
        "nm": UnitSpec(LENGTH, 1e-9),
        "um": UnitSpec(LENGTH, 1e-6),
        "µm": UnitSpec(LENGTH, 1e-6),
        "mm": UnitSpec(LENGTH, 1e-3),
        "cm": UnitSpec(LENGTH, 1e-2),
        "dm": UnitSpec(LENGTH, 1e-1),
        "km": UnitSpec(LENGTH, 1e3),
        "in": UnitSpec(LENGTH, 0.0254),
        "inch": UnitSpec(LENGTH, 0.0254),
        "ft": UnitSpec(LENGTH, 0.3048),
        "yd": UnitSpec(LENGTH, 0.9144),
        "mi": UnitSpec(LENGTH, 1609.344),
        # Mass
        "kg": UnitSpec(MASS, 1.0),
        "g": UnitSpec(MASS, 1e-3),
        "mg": UnitSpec(MASS, 1e-6),
        "ug": UnitSpec(MASS, 1e-9),
        "µg": UnitSpec(MASS, 1e-9),
        "t": UnitSpec(MASS, 1e3),
        "tonne": UnitSpec(MASS, 1e3),
        "Mg": UnitSpec(MASS, 1e3),
        "lbm": UnitSpec(MASS, 0.45359237),
        "lb": UnitSpec(MASS, 0.45359237),
        "oz": UnitSpec(MASS, 0.028349523125),
        "slug": UnitSpec(MASS, 14.5939029372),
        # Time
        "s": UnitSpec(TIME, 1.0),
        "sec": UnitSpec(TIME, 1.0),
        "ps": UnitSpec(TIME, 1e-12),
        "ns": UnitSpec(TIME, 1e-9),
        "us": UnitSpec(TIME, 1e-6),
        "µs": UnitSpec(TIME, 1e-6),
        "ms": UnitSpec(TIME, 1e-3),
        "min": UnitSpec(TIME, 60.0),
        "h": UnitSpec(TIME, 3600.0),
        "hr": UnitSpec(TIME, 3600.0),
        "day": UnitSpec(TIME, 86400.0),
        "d": UnitSpec(TIME, 86400.0),
        "yr": UnitSpec(TIME, 365.25 * 86400.0),
        # Current
        "A": UnitSpec(CURRENT, 1.0),
        "nA": UnitSpec(CURRENT, 1e-9),
        "uA": UnitSpec(CURRENT, 1e-6),
        "µA": UnitSpec(CURRENT, 1e-6),
        "mA": UnitSpec(CURRENT, 1e-3),
        "kA": UnitSpec(CURRENT, 1e3),
        "MA": UnitSpec(CURRENT, 1e6),
        # Temperature (affine offsets supported for single-token conversion)
        "K": UnitSpec(TEMPERATURE, 1.0, 0.0),
        "mK": UnitSpec(TEMPERATURE, 1e-3, 0.0),
        "degC": UnitSpec(TEMPERATURE, 1.0, 273.15),
        "°C": UnitSpec(TEMPERATURE, 1.0, 273.15),
        "C_temp": UnitSpec(TEMPERATURE, 1.0, 273.15),
        "degF": UnitSpec(TEMPERATURE, 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
        "°F": UnitSpec(TEMPERATURE, 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
        "degR": UnitSpec(TEMPERATURE, 5.0 / 9.0, 0.0),
        "deltaK": UnitSpec(TEMPERATURE, 1.0, 0.0),
        "deltaC": UnitSpec(TEMPERATURE, 1.0, 0.0),
        # Amount & luminous intensity
        "mol": UnitSpec(AMOUNT, 1.0),
        "mmol": UnitSpec(AMOUNT, 1e-3),
        "kmol": UnitSpec(AMOUNT, 1e3),
        "cd": UnitSpec(LUMINOUS, 1.0),
        # Volume convenience
        "L": UnitSpec(VOLUME, 1e-3),
        "l": UnitSpec(VOLUME, 1e-3),
        "mL": UnitSpec(VOLUME, 1e-6),
        "ml": UnitSpec(VOLUME, 1e-6),
        "gal": UnitSpec(VOLUME, 3.785411784e-3),
        # Force
        "N": UnitSpec(FORCE, 1.0),
        "mN": UnitSpec(FORCE, 1e-3),
        "kN": UnitSpec(FORCE, 1e3),
        "MN": UnitSpec(FORCE, 1e6),
        "GN": UnitSpec(FORCE, 1e9),
        "dyn": UnitSpec(FORCE, 1e-5),
        "lbf": UnitSpec(FORCE, 4.4482216152605),
        "kip": UnitSpec(FORCE, 4448.2216152605),
        "kgf": UnitSpec(FORCE, 9.80665),
        # Pressure / stress
        "Pa": UnitSpec(PRESSURE, 1.0),
        "uPa": UnitSpec(PRESSURE, 1e-6),
        "mPa": UnitSpec(PRESSURE, 1e-3),
        "hPa": UnitSpec(PRESSURE, 100.0),
        "kPa": UnitSpec(PRESSURE, 1e3),
        "MPa": UnitSpec(PRESSURE, 1e6),
        "GPa": UnitSpec(PRESSURE, 1e9),
        "TPa": UnitSpec(PRESSURE, 1e12),
        "bar": UnitSpec(PRESSURE, 1e5),
        "mbar": UnitSpec(PRESSURE, 1e2),
        "atm": UnitSpec(PRESSURE, 101325.0),
        "psi": UnitSpec(PRESSURE, 6894.757293168361),
        "ksi": UnitSpec(PRESSURE, 6894757.293168361),
        "psf": UnitSpec(PRESSURE, 47.88025898033584),
        "torr": UnitSpec(PRESSURE, 101325.0 / 760.0),
        "mmHg": UnitSpec(PRESSURE, 133.322387415),
        # Energy / work / heat
        "J": UnitSpec(ENERGY, 1.0),
        "mJ": UnitSpec(ENERGY, 1e-3),
        "kJ": UnitSpec(ENERGY, 1e3),
        "MJ": UnitSpec(ENERGY, 1e6),
        "GJ": UnitSpec(ENERGY, 1e9),
        "erg": UnitSpec(ENERGY, 1e-7),
        "cal": UnitSpec(ENERGY, 4.184),
        "kcal": UnitSpec(ENERGY, 4184.0),
        "BTU": UnitSpec(ENERGY, 1055.05585262),
        "Btu": UnitSpec(ENERGY, 1055.05585262),
        "Wh": UnitSpec(ENERGY, 3600.0),
        "kWh": UnitSpec(ENERGY, 3.6e6),
        "MWh": UnitSpec(ENERGY, 3.6e9),
        "eV": UnitSpec(ENERGY, 1.602176634e-19),
        "keV": UnitSpec(ENERGY, 1.602176634e-16),
        "MeV": UnitSpec(ENERGY, 1.602176634e-13),
        "GeV": UnitSpec(ENERGY, 1.602176634e-10),
        # Power
        "W": UnitSpec(POWER, 1.0),
        "uW": UnitSpec(POWER, 1e-6),
        "µW": UnitSpec(POWER, 1e-6),
        "mW": UnitSpec(POWER, 1e-3),
        "kW": UnitSpec(POWER, 1e3),
        "MW": UnitSpec(POWER, 1e6),
        "GW": UnitSpec(POWER, 1e9),
        "hp": UnitSpec(POWER, 745.6998715822702),
        "PS": UnitSpec(POWER, 735.49875),
        # Frequency & angular velocity
        "Hz": UnitSpec(FREQUENCY, 1.0),
        "kHz": UnitSpec(FREQUENCY, 1e3),
        "MHz": UnitSpec(FREQUENCY, 1e6),
        "GHz": UnitSpec(FREQUENCY, 1e9),
        "rpm": UnitSpec(FREQUENCY, 2.0 * math.pi / 60.0),
        "RPM": UnitSpec(FREQUENCY, 2.0 * math.pi / 60.0),
        "rps": UnitSpec(FREQUENCY, 2.0 * math.pi),
        # Speed convenience
        "kph": UnitSpec(VELOCITY, 1.0 / 3.6),
        "mph": UnitSpec(VELOCITY, 0.44704),
        "knot": UnitSpec(VELOCITY, 1852.0 / 3600.0),
        # Viscosity
        "P": UnitSpec(DYNAMIC_VISCOSITY, 0.1),
        "cP": UnitSpec(DYNAMIC_VISCOSITY, 1e-3),
        "St": UnitSpec(KINEMATIC_VISCOSITY, 1e-4),
        "cSt": UnitSpec(KINEMATIC_VISCOSITY, 1e-6),
        # Electromagnetism
        "C": UnitSpec(CHARGE, 1.0),
        "uC": UnitSpec(CHARGE, 1e-6),
        "µC": UnitSpec(CHARGE, 1e-6),
        "mC": UnitSpec(CHARGE, 1e-3),
        "nC": UnitSpec(CHARGE, 1e-9),
        "pC": UnitSpec(CHARGE, 1e-12),
        "V": UnitSpec(VOLTAGE, 1.0),
        "uV": UnitSpec(VOLTAGE, 1e-6),
        "µV": UnitSpec(VOLTAGE, 1e-6),
        "mV": UnitSpec(VOLTAGE, 1e-3),
        "kV": UnitSpec(VOLTAGE, 1e3),
        "MV": UnitSpec(VOLTAGE, 1e6),
        "ohm": UnitSpec(RESISTANCE, 1.0),
        "Ohm": UnitSpec(RESISTANCE, 1.0),
        "Ω": UnitSpec(RESISTANCE, 1.0),
        "mohm": UnitSpec(RESISTANCE, 1e-3),
        "kohm": UnitSpec(RESISTANCE, 1e3),
        "kOhm": UnitSpec(RESISTANCE, 1e3),
        "kΩ": UnitSpec(RESISTANCE, 1e3),
        "Mohm": UnitSpec(RESISTANCE, 1e6),
        "MOhm": UnitSpec(RESISTANCE, 1e6),
        "MΩ": UnitSpec(RESISTANCE, 1e6),
        "S": UnitSpec(CONDUCTANCE, 1.0),
        "mS": UnitSpec(CONDUCTANCE, 1e-3),
        "uS": UnitSpec(CONDUCTANCE, 1e-6),
        "F": UnitSpec(CAPACITANCE, 1.0),
        "mF": UnitSpec(CAPACITANCE, 1e-3),
        "uF": UnitSpec(CAPACITANCE, 1e-6),
        "µF": UnitSpec(CAPACITANCE, 1e-6),
        "nF": UnitSpec(CAPACITANCE, 1e-9),
        "pF": UnitSpec(CAPACITANCE, 1e-12),
        "H": UnitSpec(INDUCTANCE, 1.0),
        "mH": UnitSpec(INDUCTANCE, 1e-3),
        "uH": UnitSpec(INDUCTANCE, 1e-6),
        "µH": UnitSpec(INDUCTANCE, 1e-6),
        "nH": UnitSpec(INDUCTANCE, 1e-9),
        "Wb": UnitSpec(MAGNETIC_FLUX, 1.0),
        "mWb": UnitSpec(MAGNETIC_FLUX, 1e-3),
        "T": UnitSpec(MAGNETIC_FIELD, 1.0),
        "mT": UnitSpec(MAGNETIC_FIELD, 1e-3),
        "uT": UnitSpec(MAGNETIC_FIELD, 1e-6),
        "G": UnitSpec(MAGNETIC_FIELD, 1e-4),
    }
    return u


UNIT_REGISTRY: Dict[str, UnitSpec] = _build_unit_registry()


def _normalize_unit_expr(expr: str) -> str:
    s = expr.strip()
    if not s:
        return "1"
    # Common unicode/typography aliases
    replacements = (
        ("·", "*"),
        ("⋅", "*"),
        ("×", "*"),
        ("−", "-"),
        ("–", "-"),
        ("²", "**2"),
        ("³", "**3"),
        ("⁻¹", "**(-1)"),
        ("⁻²", "**(-2)"),
        ("⁻³", "**(-3)"),
        ("°C", "degC"),
        ("°F", "degF"),
        ("°R", "degR"),
        ("°", "deg"),
        ("ΔK", "deltaK"),
        ("ΔC", "deltaC"),
        ("Ω", "ohm"),
        ("µ", "u"),
        ("μ", "u"),
        ("^", "**"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Safe handling of standalone percent token
    if s == "%":
        return "pct"
    # Insert '*' for simple whitespace-separated unit products outside operators, e.g., "N m" -> "N*m"
    # Wait: keep expressions like "kg * m / s**2" intact.
    import re
    s = re.sub(r"(?<=[A-Za-z0-9\)])\s+(?=[A-Za-z\(])", "*", s)
    # Disallow bare "C" ambiguity only when explicitly written "degC"; bare "C" stays Coulomb.
    return s


def _eval_exponent_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _to_frac(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_exponent_node(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_exponent_node(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _eval_exponent_node(node.left) / _eval_exponent_node(node.right)
    raise UnknownUnitError(f"Unsupported unit exponent expression: {ast.dump(node)}")


def _eval_unit_node(node: ast.AST) -> UnitSpec:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return UnitSpec(DIMENSIONLESS, float(node.value), 0.0)
    if isinstance(node, ast.Name):
        spec = UNIT_REGISTRY.get(node.id)
        if spec is None:
            raise UnknownUnitError(f"Unknown unit token: '{node.id}'")
        return spec
    if isinstance(node, ast.BinOp):
        left = _eval_unit_node(node.left)
        if isinstance(node.op, ast.Mult):
            right = _eval_unit_node(node.right)
            if left.offset != 0.0 or right.offset != 0.0:
                raise UnknownUnitError(
                    "Offset temperature units (degC/degF) cannot be multiplied; use K or deltaK."
                )
            return UnitSpec(left.dimension * right.dimension, left.scale * right.scale, 0.0)
        if isinstance(node.op, ast.Div):
            right = _eval_unit_node(node.right)
            if left.offset != 0.0 or right.offset != 0.0:
                raise UnknownUnitError(
                    "Offset temperature units (degC/degF) cannot be divided; use K or deltaK."
                )
            return UnitSpec(left.dimension / right.dimension, left.scale / right.scale, 0.0)
        if isinstance(node.op, ast.Pow):
            if left.offset != 0.0:
                raise UnknownUnitError(
                    "Offset temperature units (degC/degF) cannot be raised to powers; use K or deltaK."
                )
            exp = _eval_exponent_node(node.right)
            return UnitSpec(left.dimension ** exp, left.scale ** float(exp), 0.0)
    raise UnknownUnitError(f"Unsupported unit syntax: {ast.dump(node)}")


def parse_unit(unit_expr: str) -> UnitSpec:
    """Parse a unit expression (e.g., 'MPa', 'kN*m', 'W/(m^2*K)', 'degC', 'rpm') into a UnitSpec."""
    raw = unit_expr.strip()
    if raw in UNIT_REGISTRY:
        return UNIT_REGISTRY[raw]
    normalized = _normalize_unit_expr(raw)
    if normalized in UNIT_REGISTRY:
        return UNIT_REGISTRY[normalized]
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise UnknownUnitError(f"Invalid unit expression '{unit_expr}': {exc}") from exc
    return _eval_unit_node(tree.body)


def to_si(value: float, unit: str) -> Tuple[float, Dimension]:
    """Convert a scalar value in `unit` to SI units and return (si_value, dimension)."""
    spec = parse_unit(unit)
    return spec.to_si(float(value)), spec.dimension


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert `value` from `from_unit` to `to_unit`, enforcing dimensional equivalence."""
    src = parse_unit(from_unit)
    dst = parse_unit(to_unit)
    if src.dimension != dst.dimension:
        raise DimensionalMismatchError(
            f"Cannot convert '{from_unit}' [{src.dimension}] to '{to_unit}' [{dst.dimension}]"
        )
    si_val = src.to_si(float(value))
    return dst.from_si(si_val)


@dataclass(frozen=True)
class Quantity:
    """Physical quantity stored internally in canonical SI units."""

    si_value: float
    dimension: Dimension
    label: str = ""

    @classmethod
    def from_unit(cls, value: NumberLike, unit: str, label: str = "") -> "Quantity":
        si_val, dim = to_si(float(value), unit)
        return cls(si_val, dim, label=label)

    def to(self, unit: str) -> float:
        spec = parse_unit(unit)
        if spec.dimension != self.dimension:
            raise DimensionalMismatchError(
                f"Cannot convert quantity [{self.dimension}] to '{unit}' [{spec.dimension}]"
            )
        return spec.from_si(self.si_value)

    def is_compatible_with(self, other: Union["Quantity", Dimension, str]) -> bool:
        if isinstance(other, Quantity):
            return self.dimension == other.dimension
        if isinstance(other, Dimension):
            return self.dimension == other
        return self.dimension == parse_unit(other).dimension

    def __add__(self, other: "Quantity") -> "Quantity":
        if not isinstance(other, Quantity):
            if self.dimension.is_dimensionless() and isinstance(other, (int, float)):
                return Quantity(self.si_value + float(other), DIMENSIONLESS)
            return NotImplemented
        if self.dimension != other.dimension:
            raise DimensionalMismatchError(
                f"Cannot add [{self.dimension}] and [{other.dimension}]"
            )
        return Quantity(self.si_value + other.si_value, self.dimension)

    def __sub__(self, other: "Quantity") -> "Quantity":
        if not isinstance(other, Quantity):
            if self.dimension.is_dimensionless() and isinstance(other, (int, float)):
                return Quantity(self.si_value - float(other), DIMENSIONLESS)
            return NotImplemented
        if self.dimension != other.dimension:
            raise DimensionalMismatchError(
                f"Cannot subtract [{other.dimension}] from [{self.dimension}]"
            )
        return Quantity(self.si_value - other.si_value, self.dimension)

    def __neg__(self) -> "Quantity":
        return Quantity(-self.si_value, self.dimension, label=self.label)

    def __mul__(self, other: Union["Quantity", NumberLike]) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self.si_value * other.si_value, self.dimension * other.dimension)
        if isinstance(other, (int, float)):
            return Quantity(self.si_value * float(other), self.dimension)
        return NotImplemented

    def __rmul__(self, other: NumberLike) -> "Quantity":
        if isinstance(other, (int, float)):
            return Quantity(float(other) * self.si_value, self.dimension)
        return NotImplemented

    def __truediv__(self, other: Union["Quantity", NumberLike]) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self.si_value / other.si_value, self.dimension / other.dimension)
        if isinstance(other, (int, float)):
            return Quantity(self.si_value / float(other), self.dimension)
        return NotImplemented

    def __rtruediv__(self, other: NumberLike) -> "Quantity":
        if isinstance(other, (int, float)):
            return Quantity(float(other) / self.si_value, DIMENSIONLESS / self.dimension)
        return NotImplemented

    def __pow__(self, exponent: ExponentLike) -> "Quantity":
        exp = _to_frac(exponent)
        return Quantity(self.si_value ** float(exp), self.dimension ** exp)

    def sqrt(self) -> "Quantity":
        return Quantity(math.sqrt(self.si_value), self.dimension.sqrt())

    def __repr__(self) -> str:
        return f"Quantity({self.si_value:.6g} [{self.dimension.si_unit_string()}])"


def check_homogeneity(
    lhs_unit_or_dim: Union[str, Dimension, Quantity],
    rhs_unit_or_dim: Union[str, Dimension, Quantity],
) -> Tuple[bool, str]:
    """Check whether two sides of a physical equation share identical SI dimensions."""

    def _extract(obj: Union[str, Dimension, Quantity]) -> Dimension:
        if isinstance(obj, Dimension):
            return obj
        if isinstance(obj, Quantity):
            return obj.dimension
        return parse_unit(obj).dimension

    d_lhs = _extract(lhs_unit_or_dim)
    d_rhs = _extract(rhs_unit_or_dim)
    if d_lhs == d_rhs:
        return True, f"Homogeneous: LHS [{d_lhs}] == RHS [{d_rhs}]"
    return (
        False,
        f"Dimensional mismatch: LHS [{d_lhs}] ({d_lhs.si_unit_string()}) "
        f"!= RHS [{d_rhs}] ({d_rhs.si_unit_string()})",
    )


def _rref_fraction(matrix: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    """Compute exact Reduced Row Echelon Form over Q using Fractions."""
    rows = len(matrix)
    if rows == 0:
        return [], []
    cols = len(matrix[0])
    mat = [row[:] for row in matrix]
    pivot_cols: List[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = None
        for i in range(r, rows):
            if mat[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(rows):
            if i != r and mat[i][c] != 0:
                factor = mat[i][c]
                mat[i] = [mat[i][j] - factor * mat[r][j] for j in range(cols)]
        pivot_cols.append(c)
        r += 1
    return mat, pivot_cols


def _integerize_vector(vec: List[Fraction]) -> List[int]:
    """Clear denominators and reduce by GCD for clean Pi-group exponents."""
    den = 1
    for x in vec:
        den = math.lcm(den, x.denominator)
    ints = [int(x * den) for x in vec]
    g = 0
    for x in ints:
        g = math.gcd(g, abs(x))
    if g > 1:
        ints = [x // g for x in ints]
    # Canonical sign: first non-zero element positive
    for x in ints:
        if x != 0:
            if x < 0:
                ints = [-v for v in ints]
            break
    return ints


def buckingham_pi_analysis(
    variables: Mapping[str, Union[str, Dimension, Quantity]]
) -> Dict[str, object]:
    """Perform exact Buckingham-Pi dimensional analysis over Q.

    Args:
        variables: Mapping of variable name -> unit string, Dimension, or Quantity.

    Returns:
        Dictionary containing:
          - ``n_variables``: total variable count (n)
          - ``rank``: rank of the 7 x n dimensional matrix (k)
          - ``n_pi_groups``: number of independent dimensionless groups (n - k)
          - ``pi_groups``: list of dicts mapping variable name -> integer exponent
          - ``pi_expressions``: human-readable product formulas for each Pi group
          - ``active_dimensions``: base dimensions appearing with non-zero exponents
    """
    names = list(variables.keys())
    dims: List[Dimension] = []
    for name in names:
        val = variables[name]
        if isinstance(val, Dimension):
            dims.append(val)
        elif isinstance(val, Quantity):
            dims.append(val.dimension)
        else:
            dims.append(parse_unit(val).dimension)

    n = len(names)
    if n == 0:
        return {
            "n_variables": 0,
            "rank": 0,
            "n_pi_groups": 0,
            "pi_groups": [],
            "pi_expressions": [],
            "active_dimensions": [],
        }

    # Build 7 x n dimensional matrix
    matrix: List[List[Fraction]] = [
        [d.as_vector()[row_idx] for d in dims] for row_idx in range(7)
    ]
    active_dims = [
        BASE_SYMBOLS[i] for i in range(7) if any(x != 0 for x in matrix[i])
    ]
    rref, pivot_cols = _rref_fraction(matrix)
    rank = len(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_cols]

    pi_groups: List[Dict[str, int]] = []
    pi_expressions: List[str] = []

    for free in free_cols:
        vec = [Fraction(0)] * n
        vec[free] = Fraction(1)
        for row_idx, pcol in enumerate(pivot_cols):
            vec[pcol] = -rref[row_idx][free]
        ints = _integerize_vector(vec)
        group = {name: exp for name, exp in zip(names, ints) if exp != 0}
        pi_groups.append(group)
        num = [f"{k}^{v}" if v != 1 else k for k, v in group.items() if v > 0]
        den = [f"{k}^{-v}" if -v != 1 else k for k, v in group.items() if v < 0]
        if num and den:
            pi_expressions.append(f"({' * '.join(num)}) / ({' * '.join(den)})")
        elif num:
            pi_expressions.append(" * ".join(num))
        else:
            pi_expressions.append(f"1 / ({' * '.join(den)})")

    return {
        "n_variables": n,
        "rank": rank,
        "n_pi_groups": len(free_cols),
        "pi_groups": pi_groups,
        "pi_expressions": pi_expressions,
        "active_dimensions": active_dims,
    }
