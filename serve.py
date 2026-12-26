"""PLE-Bench WebSocket Protocol 1 server entrypoint for PhysEngHarness v1.0.

When invoked with ``--dry-run``, performs a local self-check without requiring
the optional ``websockets`` dependency or network access.

Exact wire schema and allowed ``google-cloud/<id>`` models should be verified
against the official competition kit after joining Kaggle.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict

from physeng_harness import (
    BackendResponse,
    CandidateDraft,
    DeterministicMockBackend,
    EngineeringProblem,
    PLEProxyBackend,
    PhysEngHarness,
    __version__,
)


def _handle_task_payload(payload: Dict[str, Any], use_proxy: bool = False) -> Dict[str, Any]:
    """Process one PLE-Bench Protocol 1 task frame."""
    task_id = str(payload.get("session") or payload.get("id") or "ple-task")
    instruction = str(payload.get("instruction") or "")
    target_unit = str(payload.get("target_unit") or "1")
    domain = str(payload.get("domain") or "general_engineering")

    if use_proxy or os.environ.get("PLE_MODEL_PROXY_URL"):
        backend = PLEProxyBackend()
        harness = PhysEngHarness(backend=backend, max_repairs=2)
    else:
        # Offline protocol smoke-test fallback
        def _echo_handler(_attempt: int, _fb: Any) -> BackendResponse:
            return BackendResponse(
                candidates=[
                    CandidateDraft(path_name="smoke", code="result = 0.0\nunit = '1'\n"),
                ],
                model_id="offline-smoke",
            )

        harness = PhysEngHarness(
            backend=DeterministicMockBackend({task_id: _echo_handler}),
            max_repairs=0,
        )

    problem = EngineeringProblem(
        problem_id=task_id,
        domain=domain,
        statement=instruction,
        target_unit=target_unit,
    )
    res = harness.solve(problem)
    return {
        "type": "result",
        "protocol": 1,
        "session": task_id,
        "harness_version": __version__,
        "payload": res.to_dict(),
    }


async def _run_ws_server(host: str, port: int) -> None:
    try:
        import websockets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependency 'websockets'. Install via: pip install '.[serve]'"
        ) from exc

    async def handler(websocket: Any) -> None:
        async for raw_msg in websocket:
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"type": "error", "error": "invalid_json"}))
                continue
            if msg.get("type") == "task":
                reply = _handle_task_payload(msg)
                await websocket.send(json.dumps(reply))
            else:
                await websocket.send(
                    json.dumps({"type": "ack", "protocol": 1, "received": msg.get("type")})
                )

    async with websockets.serve(handler, host, port, max_size=16 * 1024 * 1024):
        print(f"PhysEngHarness v{__version__} listening on ws://{host}:{port}", flush=True)
        await asyncio.Future()


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description="PhysEngHarness PLE-Bench server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    parser.add_argument("--dry-run", action="store_true", help="Run offline Protocol 1 self-check")
    args = parser.parse_args(argv)

    if args.dry_run:
        sample = {
            "type": "task",
            "protocol": 1,
            "session": "dry-run-001",
            "domain": "smoke_test",
            "instruction": "Verify Protocol 1 message framing.",
            "target_unit": "1",
        }
        out = _handle_task_payload(sample, use_proxy=False)
        print(json.dumps(out, indent=2))
        return 0 if out["payload"]["accepted"] else 1

    asyncio.run(_run_ws_server(args.host, args.port))
    return 0


if __name__ == "__main__":
    sys.exit(main())
