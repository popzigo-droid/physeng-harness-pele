"""Isolated subprocess numerical sandbox with strict AST allowlist.

Agents never perform mental arithmetic: every numerical formula, equation solve,
or independent verification script is AST-checked against a strict mathematical
module allowlist and executed in an isolated ``python -I -B`` subprocess with a
stripped environment (no secrets/API keys), temporary working directory, output
cap, and hard wall-clock timeout.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

CORE_ALLOWED_MODULES: FrozenSet[str] = frozenset(
    {"math", "cmath", "fractions", "decimal", "statistics"}
)

OPTIONAL_ALLOWED_MODULES: FrozenSet[str] = frozenset(
    {"numpy", "scipy", "sympy"}
)

FORBIDDEN_CALL_NAMES: FrozenSet[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "help",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "super",
        "memoryview",
        "exit",
        "quit",
        "classmethod",
        "staticmethod",
        "property",
    }
)

MAX_OUTPUT_BYTES = 131_072  # 128 KiB stdout/stderr cap


class SandboxSecurityError(ValueError):
    """Raised when candidate code violates the AST allowlist."""


class SandboxExecutionError(RuntimeError):
    """Raised when sandboxed execution fails and caller requires strict success."""


def available_optional_modules() -> Dict[str, bool]:
    """Detect optional numeric libraries available in the current interpreter."""
    return {
        name: importlib.util.find_spec(name) is not None
        for name in sorted(OPTIONAL_ALLOWED_MODULES)
    }


def _root_module(module_name: str) -> str:
    return module_name.split(".", 1)[0]


def validate_ast(
    code: str,
    allow_optional_numeric: bool = True,
    extra_allowed_modules: Optional[FrozenSet[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """Statically inspect Python code against the sandbox allowlist.

    Returns:
        (is_safe, reason_if_blocked)
    """
    if not code or not code.strip():
        return False, "Empty code payload"

    allowed = set(CORE_ALLOWED_MODULES)
    if allow_optional_numeric:
        allowed.update(OPTIONAL_ALLOWED_MODULES)
    if extra_allowed_modules:
        allowed.update(extra_allowed_modules)

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root not in allowed:
                    return False, f"Disallowed import module: '{alias.name}'"
                if alias.asname and alias.asname.startswith("__"):
                    return False, f"Disallowed dunder alias: '{alias.asname}'"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "Relative imports are disallowed"
            if not node.module:
                return False, "Anonymous import-from is disallowed"
            root = _root_module(node.module)
            if root not in allowed:
                return False, f"Disallowed import-from module: '{node.module}'"
            for alias in node.names:
                if alias.name == "*":
                    return False, "Star imports are disallowed"
                if alias.name.startswith("__") or (
                    alias.asname and alias.asname.startswith("__")
                ):
                    return False, f"Disallowed dunder import: '{alias.name}'"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return False, f"Disallowed dunder attribute access: '{node.attr}'"
            if node.attr in {
                "gi_frame",
                "cr_frame",
                "ag_frame",
                "f_globals",
                "f_locals",
                "f_builtins",
            }:
                return False, f"Disallowed frame attribute access: '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, f"Disallowed dunder name: '{node.id}'"
            if node.id in FORBIDDEN_CALL_NAMES and isinstance(node.ctx, ast.Load):
                return False, f"Disallowed builtin reference: '{node.id}'"
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await)):
            return False, f"Disallowed syntax node: '{type(node).__name__}'"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return False, f"Disallowed scope statement: '{type(node).__name__}'"

    return True, None


@dataclass
class SandboxResult:
    """Structured outcome from an isolated numerical calculation."""

    ok: bool
    value: Any = None
    values: Dict[str, Any] = field(default_factory=dict)
    unit: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    elapsed_ms: float = 0.0
    timed_out: bool = False
    blocked_reason: Optional[str] = None
    returncode: Optional[int] = None


def _build_minimal_env() -> Dict[str, str]:
    """Build a stripped subprocess environment without API keys or user secrets."""
    keep_keys = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL")
    env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    for key in keep_keys:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if os.name == "nt" and "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    return env


def _build_runner_script(code: str, variables: Mapping[str, Any], allow_optional_numeric: bool) -> str:
    vars_json = json.dumps(dict(variables), ensure_ascii=True)
    allowed_set = set(CORE_ALLOWED_MODULES)
    if allow_optional_numeric:
        allowed_set.update(OPTIONAL_ALLOWED_MODULES)

    return textwrap.dedent(
        f"""
        import builtins as _builtins
        import cmath as _cmath
        import decimal as _decimal
        import fractions as _fractions
        import json as _json
        import math as _math
        import statistics as _statistics

        _ALLOWED_IMPORTS = frozenset({sorted(allowed_set)!r})
        _ORIG_IMPORT = _builtins.__import__

        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level != 0:
                raise ImportError("Relative imports are blocked")
            root = name.split(".", 1)[0]
            if root not in _ALLOWED_IMPORTS:
                raise ImportError(f"Module '{{name}}' is blocked in sandbox")
            return _ORIG_IMPORT(name, globals, locals, fromlist, level)

        _SAFE_BUILTINS = {{
            "abs": abs, "all": all, "any": any, "bool": bool, "complex": complex,
            "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
            "float": float, "int": int, "isinstance": isinstance, "len": len,
            "list": list, "map": map, "max": max, "min": min, "pow": pow,
            "print": print, "range": range, "reversed": reversed, "round": round,
            "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
            "zip": zip, "True": True, "False": False, "None": None,
            "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
            "ArithmeticError": ArithmeticError, "TypeError": TypeError,
            "__import__": _safe_import,
        }}

        def _json_safe(_obj):
            if _obj is None or isinstance(_obj, (bool, int, str)):
                return _obj
            if isinstance(_obj, float):
                if _math.isnan(_obj) or _math.isinf(_obj):
                    return {{"__nonfinite__": str(_obj)}}
                return _obj
            if isinstance(_obj, (_fractions.Fraction, _decimal.Decimal)):
                return float(_obj)
            if isinstance(_obj, complex):
                return {{"__complex__": [_obj.real, _obj.imag]}}
            if isinstance(_obj, (list, tuple)):
                return [_json_safe(x) for x in _obj]
            if isinstance(_obj, dict):
                return {{str(k): _json_safe(v) for k, v in _obj.items()}}
            try:
                if hasattr(_obj, "item") and callable(_obj.item):
                    return _json_safe(_obj.item())
                if hasattr(_obj, "tolist") and callable(_obj.tolist):
                    return _json_safe(_obj.tolist())
            except Exception:
                pass
            return str(_obj)

        _ns = {{
            "__builtins__": _SAFE_BUILTINS,
            "math": _math,
            "cmath": _cmath,
            "Fraction": _fractions.Fraction,
            "Decimal": _decimal.Decimal,
            "statistics": _statistics,
        }}
        for _k, _v in _json.loads({vars_json!r}).items():
            _ns[_k] = _v

        _code_obj = compile({code!r}, "<physeng_sandbox>", "exec")
        exec(_code_obj, _ns, _ns)

        _outputs = _ns.get("outputs")
        if not isinstance(_outputs, dict):
            _outputs = {{}}
        _unit = _ns.get("unit")
        _payload = {{
            "value": _json_safe(_ns.get("result")),
            "unit": str(_unit) if _unit is not None else None,
            "values": _json_safe(_outputs),
        }}
        print("__PHYSENG_RESULT__:" + _json.dumps(_payload, ensure_ascii=True))
        """
    )


def _decode_nonfinite(obj: Any) -> Any:
    if isinstance(obj, dict):
        if set(obj.keys()) == {"__nonfinite__"}:
            return float(obj["__nonfinite__"])
        if set(obj.keys()) == {"__complex__"} and isinstance(obj["__complex__"], list):
            re, im = obj["__complex__"]
            return complex(float(re), float(im))
        return {k: _decode_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_nonfinite(x) for x in obj]
    return obj


def run_sandboxed(
    code: str,
    variables: Optional[Mapping[str, Any]] = None,
    timeout_s: float = 5.0,
    allow_optional_numeric: bool = True,
) -> SandboxResult:
    """Validate and execute Python numerical code inside an isolated ``python -I -B`` process.

    User code should assign its final scalar/structure to ``result`` (and optionally
    ``unit`` string and ``outputs`` dict).
    """
    is_safe, reason = validate_ast(code, allow_optional_numeric=allow_optional_numeric)
    if not is_safe:
        return SandboxResult(
            ok=False,
            blocked_reason=reason,
            stderr=f"AST security rejection: {reason}",
        )

    runner = _build_runner_script(code, variables or {}, allow_optional_numeric=allow_optional_numeric)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="physeng_sbx_") as tmpdir:
        script_path = os.path.join(tmpdir, "run_calc.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(runner)

        cmd = [sys.executable, "-I", "-B", script_path]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                env=_build_minimal_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                ok=False,
                elapsed_ms=elapsed,
                timed_out=True,
                stderr=f"Sandbox execution timed out after {timeout_s:.2f}s",
            )

    elapsed = (time.perf_counter() - t0) * 1000.0
    stdout = (proc.stdout or "")[:MAX_OUTPUT_BYTES]
    stderr = (proc.stderr or "")[:MAX_OUTPUT_BYTES]

    if proc.returncode != 0:
        return SandboxResult(
            ok=False,
            stdout=stdout,
            stderr=stderr.strip(),
            elapsed_ms=elapsed,
            returncode=proc.returncode,
        )

    marker = "__PHYSENG_RESULT__:"
    payload_line: Optional[str] = None
    user_lines: List[str] = []
    for line in stdout.splitlines():
        if line.startswith(marker):
            payload_line = line[len(marker) :]
        else:
            user_lines.append(line)

    if payload_line is None:
        return SandboxResult(
            ok=False,
            stdout="\n".join(user_lines),
            stderr="Sandbox completed without emitting result payload",
            elapsed_ms=elapsed,
            returncode=proc.returncode,
        )

    try:
        parsed = json.loads(payload_line)
    except json.JSONDecodeError as exc:
        return SandboxResult(
            ok=False,
            stdout="\n".join(user_lines),
            stderr=f"Invalid JSON payload from sandbox: {exc}",
            elapsed_ms=elapsed,
            returncode=proc.returncode,
        )

    return SandboxResult(
        ok=True,
        value=_decode_nonfinite(parsed.get("value")),
        values=_decode_nonfinite(parsed.get("values") or {}),
        unit=parsed.get("unit"),
        stdout="\n".join(user_lines),
        stderr=stderr.strip(),
        elapsed_ms=elapsed,
        returncode=0,
    )


def evaluate_expression(
    expr: str,
    variables: Optional[Mapping[str, Any]] = None,
    timeout_s: float = 5.0,
) -> float:
    """Safely evaluate a single mathematical expression in the isolated sandbox."""
    code = f"import math\nresult = ({expr})\n"
    res = run_sandboxed(code, variables=variables, timeout_s=timeout_s)
    if not res.ok:
        if res.blocked_reason:
            raise SandboxSecurityError(res.blocked_reason)
        raise SandboxExecutionError(res.stderr or "Expression evaluation failed")
    if isinstance(res.value, (int, float)):
        return float(res.value)
    raise SandboxExecutionError(f"Expected numeric result, got {type(res.value).__name__}")
