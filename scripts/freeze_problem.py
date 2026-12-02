#!/usr/bin/env python3
"""Freeze any registered environment into a reproducible problem snapshot JSON.

Example:
    python scripts/freeze_problem.py rai.dual_stick_upright snapshots/dual_stick.json
    python scripts/freeze_problem.py rai.random_2d snapshots/random_2d_s7.json --instance-seed 7 --backend comotion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multi_robot_multi_goal_planning.problems import (
    compute_scene_fingerprint,
    get_env_by_name,
    save_snapshot,
    validate_snapshot_feasibility,
)


def _parse_kwargs(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON for --env-kwargs: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("--env-kwargs must be a JSON object")
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("env", help="Registered environment name (e.g. rai.dual_stick_upright)")
    p.add_argument("output", type=Path, help="Output snapshot .json path")
    p.add_argument("--env-kwargs", type=_parse_kwargs, default={}, help="JSON dict of env kwargs")
    p.add_argument("--instance-seed", type=int, default=0, help="Isolated builder RNG seed")
    p.add_argument("--backend", choices=["rai", "comotion", "mujoco"], default=None,
                   help="Optional preferred backend to record / convert to")
    p.add_argument("--no-validate", action="store_true", help="Skip feasibility check before saving")
    args = p.parse_args()

    env = get_env_by_name(
        args.env,
        instance_seed=args.instance_seed,
        backend=args.backend,
        **args.env_kwargs,
    )
    if not args.no_validate:
        report = validate_snapshot_feasibility(env)
        if not report["ok"]:
            raise SystemExit(f"Feasibility validation failed: {report['errors']}")

    out = save_snapshot(env, args.output)
    fp = compute_scene_fingerprint(env)["sha256"]
    print(
        f"Saved snapshot: {out}\n"
        f"  env={args.env} instance_seed={args.instance_seed} tasks={len(env.tasks)} "
        f"global_constraints={len(getattr(env, 'constraints', None) or [])} scene_hash={fp[:12]}"
    )


if __name__ == "__main__":
    main()
