# PhysEngHarness v1.0

**Open-source MIT physical-engineering verification and reasoning harness** designed for autonomous LLM agents operating on university- and graduate-level engineering problems (including **Google — Agent Harness on Physical-Engineering's Last Exam / PLE**).

- **Zero mandatory runtime dependencies** (pure Python 3.10+ standard library).
- **Optional numeric hooks** gracefully support `numpy`, `scipy`, and `sympy`.
- **Zero mental arithmetic:** every calculation executes inside an isolated `python -I -B` subprocess protected by a strict AST allowlist, stripped environment, and hard timeout.
- **License:** MIT

---

## Architecture (7-Stage Pipeline)

```text
EngineeringProblem
  │
  ├─► 1. Problem Decomposer         (convert known variables to canonical SI)
  ├─► 2. Dimensional Spec           (exact 7-base SI vector [M,L,T,I,Θ,N,J] + Buckingham-Pi)
  ├─► 3. Dual Solution Paths        (independent analytical + numerical Python drafts)
  ├─► 4. Isolated Sandbox Execution (`python -I -B`, AST allowlist, timeout, stripped env)
  ├─► 5. Conservation & Dim Audit   (SI match, T > 0 K, Carnot, balance, Re/Ma/Bi/Fo, Routh-Hurwitz)
  ├─► 6. Structured Repair Loop     (diagnostic feedback returned to backend on audit failure)
  └─► 7. Calibrated Voting & Format (weighted dual-path consensus + significant-figure output)
```

---

## Core Modules

| Module | Purpose |
|---|---|
| `physeng_harness/units.py` | Exact rational (`Fraction`) 7-base-dimension SI algebra `[M, L, T, I, Θ, N, J]`, compound unit parser (including fractional powers like `MPa*m^(1/2)`), affine temperature conversions (`°C/°F/K`), mechanical/EM/fluid conversions (`GPa/MPa/bar/psi`, `rpm/rad·s⁻¹`, `deg/rad`, `kW/hp`, `eV/J`), homogeneity checks, and exact **Buckingham-Pi** null-space analysis. |
| `physeng_harness/sandbox.py` | Isolated `python -I -B` numerical execution engine with static + runtime import allowlist (`math`, `cmath`, `fractions`, `decimal`, `statistics`, optional `numpy`/`scipy`/`sympy`), dunder/frame escape blocking, stripped subprocess env, temp working dir, 128 KiB output cap, and hard wall-clock timeout. |
| `physeng_harness/verifier.py` | Multi-layer physical sanity checker: finiteness, dimensional compatibility, bounds/positivity, Third Law (`T > 0 K`), Second Law (`η ≤ 1 − T_c/T_h`), energy/mass/momentum conservation balances, dimensionless regime checks (`Re`, `Ma`, `Bi`, `Fo`), Routh-Hurwitz stability, significant-figure canonicalizer, and finite-difference sensitivity perturbation audit. |
| `physeng_harness/harness.py` | End-to-end `PhysEngHarness` orchestrator with pluggable `LLMBackend` protocol, `DeterministicMockBackend` (zero-cost testing), `GeminiAPIBackend` (lazy `google-genai` import, env-var auth only), and `PLEProxyBackend` (OpenAI-compatible `kit/model_proxy` client). |
| `serve.py` | PLE-Bench WebSocket Protocol 1 server wrapper (supports `--dry-run` self-check without external packages). |
| `submission.yaml` | Submission manifest template (`model_api` placeholder to be replaced with an approved Stage 2 ID after joining Kaggle). |

---

## Empirical Benchmark Results (24-Problem Engineering Suite)

`benchmarks/engineering_24_bench.py` evaluates **24 textbook-exact problems across 8 engineering domains** (solid mechanics, thermodynamics, fluid dynamics, heat transfer, electromagnetism, control theory, orbital/classical mechanics, materials & fracture mechanics).

> **Note on methodology:** These local benchmarks use deterministic scripted candidate drafts (zero API cost) to isolate and verify harness mechanics. They are **not** official scores on the 29-task PLE dev set or 56-task hidden test set.

| Suite | Metric | Measured Result |
|---|---|---|
| Clean Dual-Path Ground Truth (24 tasks) | Accuracy (`rel_tol = 1e-3`) | **24 / 24 (100.0%)** |
| Clean Dual-Path Precision | Maximum relative error | **`3.02e-16`** (IEEE-754 float64 precision) |
| Adversarial Error-Injection — **Before (Naive Single-Pass)** | Accuracy / Errors Caught | **0 / 24 (0.0%)** / **0 / 24 (0.0%)** |
| Adversarial Error-Injection — **After (`PhysEngHarness v1.0`)** | Errors Caught / Recovered Accuracy | **24 / 24 (100.0%)** / **24 / 24 (100.0%)** |
| Unrecoverable Defect Rejection (4 impossible drafts) | Safely Rejected (`accepted=False`) | **4 / 4 (100.0%)** |

Error categories injected and caught: `dimensional_error`, `dual_path_disagreement` (rad/deg, Hz/rad·s⁻¹, W/kW, missing von Mises cross-term), `carnot_violation` (°C plugged directly into Carnot formula), `bounds_violation` (sign error, η > 1, unit scaling error), `regime_mismatch` (`Re` laminar vs turbulent, `Bi` lumped vs gradient), and `security_ast_blocked` (`import os` rejected prior to execution).

---

## Quick Start

```bash
# 1. Run the 24-problem empirical benchmark (pure stdlib, $0 cost)
python -m benchmarks.engineering_24_bench

# 2. Run all 32 unit & integration tests
python -m unittest discover -s tests -v

# 3. Run offline Protocol 1 server dry-run
python serve.py --dry-run
```

### Minimal Python Example

```python
from physeng_harness import (
    BackendResponse,
    CandidateDraft,
    DeterministicMockBackend,
    EngineeringProblem,
    PhysEngHarness,
)

problem = EngineeringProblem(
    problem_id="beam-01",
    domain="solid_mechanics",
    statement="Tip deflection of a cantilever beam (F=5 kN, L=2 m, E=200 GPa, I=8.333e-6 m^4).",
    target_unit="mm",
    variables={"F": (5.0, "kN"), "L": (2.0, "m"), "E": (200.0, "GPa"), "I": (8.3333333333e-6, "m^4")},
    strict_positive=True,
)

backend = DeterministicMockBackend({
    "beam-01": lambda _attempt, _fb: BackendResponse([
        CandidateDraft("analytical", "result = (F * L**3) / (3.0 * E * I)\nunit = 'm'\n"),
        CandidateDraft("numerical", "result = ((F * L**3) / (3.0 * E * I)) * 1000.0\nunit = 'mm'\n"),
    ])
})

res = PhysEngHarness(backend).solve(problem)
print(res.formatted_answer, "| confidence:", round(res.confidence, 3))
```

### Optional Dependencies

```bash
pip install -e ".[numeric]"   # numpy, scipy, sympy inside sandbox
pip install -e ".[gemini]"    # google-genai SDK for GeminiAPIBackend
pip install -e ".[serve]"     # websockets for PLE-Bench Protocol 1 server
```

---

## Submission Guide

See [JUDGE_AND_SUBMISSION_GUIDE_20270105.md](JUDGE_AND_SUBMISSION_GUIDE_20270105.md) for verified Kaggle competition rules, items requiring post-login verification, and the step-by-step checklist through January 5, 2027 (23:59 UTC).
