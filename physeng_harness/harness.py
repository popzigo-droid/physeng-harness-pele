"""Multi-stage physical-engineering agent harness with pluggable LLM backends.

Pipeline stages:
    1. Problem Decomposer       -> structured SI variables, target unit, constraints
    2. Dimensional Spec         -> exact SI 7-base target dimension + Buckingham-Pi groups
    3. Dual Solution Paths      -> independent analytical & numerical Python scripts
    4. Isolated Sandbox Exec    -> ``python -I -B`` subprocess execution (zero mental math)
    5. Conservation & Dim Audit -> dimensional match, conversion, physics laws, sensitivity
    6. Repair Feedback Loop     -> structured error diagnostics fed back to backend on failure
    7. Calibrated Voting/Format -> weighted consensus across verified paths + sig-fig output
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .sandbox import SandboxResult, run_sandboxed
from .units import (
    Dimension,
    DimensionalMismatchError,
    UnknownUnitError,
    buckingham_pi_analysis,
    convert,
    parse_unit,
    to_si,
)
from .verifier import (
    VerificationReport,
    canonicalize_sigfigs,
    is_finite_number,
    verify_solution,
    within_tolerance,
)


@dataclass
class EngineeringProblem:
    """Input problem specification passed to PhysEngHarness."""

    problem_id: str
    domain: str
    statement: str
    target_unit: str
    variables: Dict[str, Tuple[float, str]] = field(default_factory=dict)  # name -> (value, unit)
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None
    require_positive: bool = False
    strict_positive: bool = False
    temperatures_k: Optional[Dict[str, float]] = None
    carnot: Optional[Tuple[float, float]] = None
    conservations: Optional[List[Dict[str, float]]] = None
    dimensionless_checks: Optional[List[Dict[str, Any]]] = None
    routh_coeffs: Optional[List[float]] = None
    sigfigs: int = 4
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProblemSpec:
    """Stage 1 + Stage 2 decomposed dimensional specification."""

    problem_id: str
    domain: str
    target_unit: str
    target_dimension: Dimension
    si_variables: Dict[str, float]
    buckingham_pi: Dict[str, Any]
    constraints_summary: List[str]


@dataclass
class CandidateDraft:
    """A single solution path proposed by an LLM backend."""

    path_name: str  # e.g., "analytical", "numerical", "check"
    code: str
    declared_unit: Optional[str] = None
    claimed_regime: Optional[str] = None
    reasoning_note: str = ""
    prior_confidence: float = 0.8


@dataclass
class BackendResponse:
    """Set of dual/multi-path candidate scripts emitted by a backend."""

    candidates: List[CandidateDraft]
    model_id: str = "unknown"
    notes: str = ""


class LLMBackend(Protocol):
    """Pluggable LLM adapter interface for PhysEngHarness."""

    def propose(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int = 0,
        repair_feedback: Optional[str] = None,
    ) -> BackendResponse:
        ...


class DeterministicMockBackend:
    """Zero-cost deterministic backend for local unit tests and empirical benchmarks."""

    def __init__(
        self,
        script_map: Mapping[str, Callable[[int, Optional[str]], BackendResponse]],
        model_id: str = "deterministic-mock-v1",
    ) -> None:
        self._script_map = dict(script_map)
        self.model_id = model_id

    def propose(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int = 0,
        repair_feedback: Optional[str] = None,
    ) -> BackendResponse:
        handler = self._script_map.get(problem.problem_id)
        if handler is None:
            raise KeyError(f"No mock handler registered for problem '{problem.problem_id}'")
        resp = handler(attempt, repair_feedback)
        if not resp.model_id or resp.model_id == "unknown":
            resp.model_id = self.model_id
        return resp


class GeminiAPIBackend:
    """Adapter for the official ``google-genai`` SDK (lazy import, env-var auth only).

    Reads credentials strictly from the ``api_key_env`` environment variable
    (default: ``GEMINI_API_KEY``). No API key is ever stored in source code.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature

    def _build_prompt(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int,
        repair_feedback: Optional[str],
    ) -> str:
        payload = {
            "problem_id": problem.problem_id,
            "domain": problem.domain,
            "statement": problem.statement,
            "target_unit": spec.target_unit,
            "target_dimension": spec.target_dimension.format(),
            "si_variables": spec.si_variables,
            "buckingham_pi_groups": spec.buckingham_pi.get("pi_expressions", []),
            "constraints": spec.constraints_summary,
            "attempt": attempt,
            "repair_feedback": repair_feedback,
            "instructions": (
                "Return strict JSON with key 'candidates': list of 2 independent Python scripts "
                "('analytical' and 'numerical'). Each candidate must assign numeric `result` and "
                "unit string `unit`. Use only math/cmath/fractions/decimal/statistics/numpy/scipy/sympy."
            ),
        }
        return json.dumps(payload, indent=2)

    def propose(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int = 0,
        repair_feedback: Optional[str] = None,
    ) -> BackendResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Environment variable '{self.api_key_env}' is not set. "
                "Configure it locally before invoking GeminiAPIBackend."
            )
        from google import genai  # type: ignore[import-not-found]

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=self._build_prompt(problem, spec, attempt, repair_feedback),
            config={"temperature": self.temperature, "response_mime_type": "application/json"},
        )
        raw_text = getattr(response, "text", "") or "{}"
        parsed = json.loads(raw_text)
        candidates = [
            CandidateDraft(
                path_name=str(item.get("path_name", f"path_{idx}")),
                code=str(item["code"]),
                declared_unit=item.get("unit"),
                reasoning_note=str(item.get("reasoning_note", "")),
                prior_confidence=float(item.get("confidence", 0.8)),
            )
            for idx, item in enumerate(parsed.get("candidates", []))
        ]
        return BackendResponse(candidates=candidates, model_id=self.model)


class PLEProxyBackend:
    """OpenAI-compatible HTTP proxy backend for PLE-Bench ``kit/model_proxy`` setups."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: str = "google-cloud/REPLACE_WITH_APPROVED_MODEL_ID",
        api_key_env: str = "PLE_PROXY_TOKEN",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("PLE_MODEL_PROXY_URL", "")).rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    def propose(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int = 0,
        repair_feedback: Optional[str] = None,
    ) -> BackendResponse:
        if not self.base_url:
            raise EnvironmentError(
                "PLE_MODEL_PROXY_URL (or base_url) is required for PLEProxyBackend."
            )
        prompt = json.dumps(
            {
                "problem_id": problem.problem_id,
                "statement": problem.statement,
                "target_unit": spec.target_unit,
                "target_dimension": spec.target_dimension.format(),
                "si_variables": spec.si_variables,
                "repair_feedback": repair_feedback,
                "output_schema": {"candidates": [{"path_name": "analytical", "code": "...", "unit": "..."}]},
            }
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a physical-engineering solver. Reply strictly with JSON containing "
                            "two independent Python scripts assigning `result` and `unit`."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.api_key_env)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions", data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"PLE proxy request failed: {exc}") from exc

        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        candidates = [
            CandidateDraft(
                path_name=str(item.get("path_name", f"path_{idx}")),
                code=str(item["code"]),
                declared_unit=item.get("unit"),
                prior_confidence=float(item.get("confidence", 0.8)),
            )
            for idx, item in enumerate(parsed.get("candidates", []))
        ]
        return BackendResponse(candidates=candidates, model_id=self.model)


@dataclass
class EvaluatedCandidate:
    """Sandbox output + audit report for a single candidate path."""

    attempt: int
    draft: CandidateDraft
    sandbox: SandboxResult
    converted_value: Optional[float]
    report: VerificationReport
    vote_weight: float


@dataclass
class HarnessResult:
    """Final canonical output emitted by PhysEngHarness."""

    problem_id: str
    accepted: bool
    value: Optional[float]
    formatted_answer: str
    unit: str
    si_value: Optional[float]
    si_unit: str
    confidence: float
    attempts_used: int
    selected_path: Optional[str]
    consensus_agreement: bool
    error_categories_caught: List[str]
    spec: ProblemSpec
    candidates: List[EvaluatedCandidate] = field(default_factory=list)
    audit_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "accepted": self.accepted,
            "value": self.value,
            "formatted_answer": self.formatted_answer,
            "unit": self.unit,
            "si_value": self.si_value,
            "si_unit": self.si_unit,
            "confidence": round(self.confidence, 4),
            "attempts_used": self.attempts_used,
            "selected_path": self.selected_path,
            "consensus_agreement": self.consensus_agreement,
            "error_categories_caught": list(self.error_categories_caught),
            "target_dimension": self.spec.target_dimension.format(),
            "buckingham_pi": self.spec.buckingham_pi,
            "audit_summary": self.audit_summary,
        }


def _classify_failure(sandbox: SandboxResult, report: VerificationReport) -> List[str]:
    cats: List[str] = []
    if sandbox.blocked_reason:
        cats.append("security_ast_blocked")
    elif sandbox.timed_out:
        cats.append("sandbox_timeout")
    elif not sandbox.ok:
        cats.append("sandbox_runtime_error")

    for msg in report.violations:
        low = msg.lower()
        if sandbox.blocked_reason and msg == sandbox.blocked_reason:
            continue
        if sandbox.timed_out and "timed out" in low:
            continue
        if "dimensional mismatch" in low or "missing unit" in low or "invalid unit" in low:
            cats.append("dimensional_error")
        elif "carnot" in low:
            cats.append("carnot_violation")
        elif "absolute temperature" in low or "third law" in low:
            cats.append("temperature_kelvin_violation")
        elif "balance violated" in low:
            cats.append("conservation_violation")
        elif "routh" in low or "unstable" in low:
            cats.append("stability_violation")
        elif "outside physical bounds" in low or "must be strictly > 0" in low or "must be >= 0" in low:
            cats.append("bounds_violation")
        elif "regime" in low:
            cats.append("regime_mismatch")
        elif "finite" in low:
            cats.append("non_finite_output")
        else:
            cats.append("audit_violation")
    return sorted(set(cats))


class PhysEngHarness:
    """7-stage physical-engineering reasoning, execution, and verification harness."""

    def __init__(
        self,
        backend: LLMBackend,
        max_repairs: int = 2,
        sandbox_timeout_s: float = 5.0,
        agreement_rel_tol: float = 1e-3,
        allow_optional_numeric: bool = True,
    ) -> None:
        self.backend = backend
        self.max_repairs = max_repairs
        self.sandbox_timeout_s = sandbox_timeout_s
        self.agreement_rel_tol = agreement_rel_tol
        self.allow_optional_numeric = allow_optional_numeric

    # Stage 1 & 2: Decompose & Dimensional Spec
    def decompose(self, problem: EngineeringProblem) -> ProblemSpec:
        target_spec = parse_unit(problem.target_unit)
        si_vars: Dict[str, float] = {}
        pi_input: Dict[str, str] = {}
        for name, (val, unit) in problem.variables.items():
            si_val, _dim = to_si(val, unit)
            si_vars[name] = si_val
            pi_input[name] = unit

        pi_analysis = buckingham_pi_analysis(pi_input) if pi_input else {
            "n_variables": 0,
            "rank": 0,
            "n_pi_groups": 0,
            "pi_groups": [],
            "pi_expressions": [],
            "active_dimensions": [],
        }

        constraints: List[str] = [f"Target dimension: [{target_spec.dimension}] ({problem.target_unit})"]
        if problem.strict_positive:
            constraints.append("Strictly positive (> 0)")
        elif problem.require_positive:
            constraints.append("Non-negative (>= 0)")
        if problem.bounds is not None:
            constraints.append(f"Bounds: {problem.bounds}")
        if problem.carnot is not None:
            constraints.append(f"Carnot ceiling for T_h={problem.carnot[0]} K, T_c={problem.carnot[1]} K")
        if problem.temperatures_k:
            constraints.append("All absolute temperatures must satisfy T > 0 K")
        if problem.conservations:
            constraints.append(f"{len(problem.conservations)} conservation balance check(s)")
        if problem.routh_coeffs is not None:
            constraints.append("Routh-Hurwitz stability required")

        return ProblemSpec(
            problem_id=problem.problem_id,
            domain=problem.domain,
            target_unit=problem.target_unit,
            target_dimension=target_spec.dimension,
            si_variables=si_vars,
            buckingham_pi=pi_analysis,
            constraints_summary=constraints,
        )

    def _evaluate_candidate(
        self,
        problem: EngineeringProblem,
        spec: ProblemSpec,
        attempt: int,
        draft: CandidateDraft,
    ) -> EvaluatedCandidate:
        # Stage 4: Isolated subprocess execution
        sbx = run_sandboxed(
            draft.code,
            variables=spec.si_variables,
            timeout_s=self.sandbox_timeout_s,
            allow_optional_numeric=self.allow_optional_numeric,
        )
        if not sbx.ok:
            msg = sbx.blocked_reason or sbx.stderr or "Sandbox execution failed"
            report = VerificationReport(
                passed=False,
                score=0.0,
                violations=[msg],
            )
            return EvaluatedCandidate(
                attempt=attempt,
                draft=draft,
                sandbox=sbx,
                converted_value=None,
                report=report,
                vote_weight=0.0,
            )

        cand_unit = sbx.unit or draft.declared_unit
        dim_checks = list(problem.dimensionless_checks or [])
        if draft.claimed_regime and isinstance(sbx.value, (int, float)):
            dim_name = str(problem.metadata.get("dimensionless_name", ""))
            if dim_name:
                dim_checks.append(
                    {"name": dim_name, "value": float(sbx.value), "regime": draft.claimed_regime}
                )

        # Stage 5: Conservation, Dimensional & Sanity Audit
        report = verify_solution(
            value=sbx.value,
            unit=cand_unit,
            expected_dimension=spec.target_dimension,
            expected_unit=spec.target_unit,
            bounds=problem.bounds,
            require_positive=problem.require_positive,
            strict_positive=problem.strict_positive,
            temperatures_k=problem.temperatures_k,
            carnot=problem.carnot,
            conservations=problem.conservations,
            dimensionless_checks=dim_checks if dim_checks else None,
            routh_coeffs=problem.routh_coeffs,
        )

        converted: Optional[float] = None
        if cand_unit and is_finite_number(sbx.value):
            try:
                converted = convert(float(sbx.value), cand_unit, spec.target_unit)
            except (UnknownUnitError, DimensionalMismatchError):
                converted = None

        weight = max(0.0, draft.prior_confidence) * report.score if report.passed else 0.0
        return EvaluatedCandidate(
            attempt=attempt,
            draft=draft,
            sandbox=sbx,
            converted_value=converted,
            report=report,
            vote_weight=weight,
        )

    def _select_consensus(
        self,
        evaluated: Sequence[EvaluatedCandidate],
    ) -> Tuple[Optional[EvaluatedCandidate], float, bool]:
        """Stage 6: Calibrated weighted consensus voting among verified candidates."""
        valid = [c for c in evaluated if c.report.passed and c.converted_value is not None]
        if not valid:
            return None, 0.0, False

        # Cluster candidates within agreement_rel_tol
        clusters: List[List[EvaluatedCandidate]] = []
        for cand in valid:
            assert cand.converted_value is not None
            placed = False
            for cluster in clusters:
                anchor = cluster[0].converted_value
                assert anchor is not None
                ok, _err = within_tolerance(
                    cand.converted_value, anchor, rel_tol=self.agreement_rel_tol
                )
                if ok:
                    cluster.append(cand)
                    placed = True
                    break
            if not placed:
                clusters.append([cand])

        best_cluster = max(
            clusters,
            key=lambda cl: (sum(c.vote_weight for c in cl), len(cl)),
        )
        total_weight = sum(c.vote_weight for c in valid)
        cluster_weight = sum(c.vote_weight for c in best_cluster)
        agreement = len(best_cluster) >= 2
        best_cand = max(best_cluster, key=lambda c: c.vote_weight)

        # Calibrated confidence penalizes single-path answers or disagreement between paths
        base_share = (cluster_weight / total_weight) if total_weight > 0 else 0.0
        dual_bonus = 1.0 if agreement else 0.72
        confidence = max(0.0, min(1.0, base_share * best_cand.report.score * dual_bonus))
        return best_cand, confidence, agreement

    def solve(self, problem: EngineeringProblem) -> HarnessResult:
        spec = self.decompose(problem)
        all_candidates: List[EvaluatedCandidate] = []
        error_categories: List[str] = []
        repair_feedback: Optional[str] = None
        attempts_used = 0

        for attempt in range(self.max_repairs + 1):
            attempts_used = attempt + 1
            resp = self.backend.propose(
                problem=problem,
                spec=spec,
                attempt=attempt,
                repair_feedback=repair_feedback,
            )
            batch: List[EvaluatedCandidate] = []
            for draft in resp.candidates:
                ev = self._evaluate_candidate(problem, spec, attempt, draft)
                batch.append(ev)
                all_candidates.append(ev)
                if not ev.report.passed:
                    error_categories.extend(_classify_failure(ev.sandbox, ev.report))

            chosen, confidence, agreement = self._select_consensus(batch)
            if chosen is not None and (agreement or len(batch) == 1 or attempt == self.max_repairs):
                assert chosen.converted_value is not None
                canon_val = canonicalize_sigfigs(chosen.converted_value, sigfigs=problem.sigfigs)
                si_val, si_dim = to_si(chosen.converted_value, spec.target_unit)
                formatted = f"{canon_val:.{problem.sigfigs}g} {spec.target_unit}".strip()
                return HarnessResult(
                    problem_id=problem.problem_id,
                    accepted=True,
                    value=chosen.converted_value,
                    formatted_answer=formatted,
                    unit=spec.target_unit,
                    si_value=si_val,
                    si_unit=si_dim.si_unit_string(),
                    confidence=confidence,
                    attempts_used=attempts_used,
                    selected_path=chosen.draft.path_name,
                    consensus_agreement=agreement,
                    error_categories_caught=sorted(set(error_categories)),
                    spec=spec,
                    candidates=all_candidates,
                    audit_summary=chosen.report.to_dict(),
                )

            # Build structured repair feedback for next attempt
            diag_lines: List[str] = []
            for ev in batch:
                if not ev.report.passed:
                    diag_lines.append(
                        f"- Path '{ev.draft.path_name}' FAILED: {'; '.join(ev.report.violations)}"
                    )
                else:
                    diag_lines.append(
                        f"- Path '{ev.draft.path_name}' passed with {ev.converted_value} {spec.target_unit}"
                    )
            if chosen is not None and not agreement and len(batch) >= 2:
                vals = [
                    f"{ev.draft.path_name}={ev.converted_value:.6g} {spec.target_unit}"
                    for ev in batch
                    if ev.report.passed and ev.converted_value is not None
                ]
                diag_lines.append(
                    f"- Dual-path numerical disagreement (> {self.agreement_rel_tol*100:.2g}%): {', '.join(vals)}"
                )
                error_categories.append("dual_path_disagreement")
            repair_feedback = "\n".join(diag_lines) or "No valid candidates returned."

        # Final fallback: try consensus across all attempts if any single verified candidate exists
        chosen, confidence, agreement = self._select_consensus(all_candidates)
        if chosen is not None and chosen.converted_value is not None:
            canon_val = canonicalize_sigfigs(chosen.converted_value, sigfigs=problem.sigfigs)
            si_val, si_dim = to_si(chosen.converted_value, spec.target_unit)
            formatted = f"{canon_val:.{problem.sigfigs}g} {spec.target_unit}".strip()
            return HarnessResult(
                problem_id=problem.problem_id,
                accepted=True,
                value=chosen.converted_value,
                formatted_answer=formatted,
                unit=spec.target_unit,
                si_value=si_val,
                si_unit=si_dim.si_unit_string(),
                confidence=confidence,
                attempts_used=attempts_used,
                selected_path=chosen.draft.path_name,
                consensus_agreement=agreement,
                error_categories_caught=sorted(set(error_categories)),
                spec=spec,
                candidates=all_candidates,
                audit_summary=chosen.report.to_dict(),
            )

        return HarnessResult(
            problem_id=problem.problem_id,
            accepted=False,
            value=None,
            formatted_answer="REJECTED (verification audit failed)",
            unit=spec.target_unit,
            si_value=None,
            si_unit=spec.target_dimension.si_unit_string(),
            confidence=0.0,
            attempts_used=attempts_used,
            selected_path=None,
            consensus_agreement=False,
            error_categories_caught=sorted(set(error_categories)),
            spec=spec,
            candidates=all_candidates,
            audit_summary={
                "passed": False,
                "score": 0.0,
                "violations": ["No candidate passed physical & dimensional audit"],
            },
        )
