#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Formalizer"))
sys.path.insert(0, str(ROOT))

from llm_openrouter import OpenRouterError, extract_math_ir  # noqa: E402
from math_ir_solver import format_reference_yaml, solve_math_ir  # noqa: E402


def parse_config(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must be a JSON object: {path}")
    return data


def parse_args() -> argparse.Namespace:
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", type=Path, default=ROOT / "local_config.json")
    base_args, _ = base.parse_known_args()
    config = parse_config(base_args.config)

    parser = argparse.ArgumentParser(description="Generate Math IR from a problem and solve it deterministically.")
    parser.add_argument("--config", type=Path, default=base_args.config)
    parser.add_argument("--input", type=Path, default=ROOT / str(config.get("input", "Input/problem.txt")))
    parser.add_argument("--ir-out", type=Path, default=ROOT / "Formalizer" / "math_ir.json")
    parser.add_argument("--out", type=Path, default=ROOT / "ReferenceSolver" / "reference_steps.json")
    parser.add_argument("--yaml-out", type=Path, default=ROOT / "ReferenceSolver" / "reference_steps.yaml")
    parser.add_argument(
        "--openrouter-model",
        default=str(config.get("openrouter_model", os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"))),
    )
    parser.add_argument(
        "--openrouter-api-key",
        default=str(config.get("openrouter_api_key", os.getenv("OPENROUTER_API_KEY", ""))).strip() or None,
    )
    parser.add_argument(
        "--openrouter-timeout",
        type=int,
        default=int(config.get("openrouter_timeout", os.getenv("OPENROUTER_TIMEOUT", "90"))),
    )
    parser.add_argument(
        "--openrouter-site-url",
        default=str(config.get("openrouter_site_url", os.getenv("OPENROUTER_SITE_URL", ""))).strip() or None,
    )
    parser.add_argument(
        "--openrouter-app-name",
        default=str(config.get("openrouter_app_name", os.getenv("OPENROUTER_APP_NAME", "GSM8K-Solution-Verifier"))).strip()
        or None,
    )
    parser.add_argument("--reuse-ir", action="store_true", help="Skip OpenRouter and solve the existing --ir-out file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.reuse_ir:
        ir = json.loads(args.ir_out.read_text(encoding="utf-8"))
    else:
        if not args.input.exists():
            raise FileNotFoundError(f"Input problem not found: {args.input}")
        problem_text = args.input.read_text(encoding="utf-8")
        if not problem_text.strip():
            raise ValueError(f"Input problem is empty: {args.input}")
        try:
            ir = extract_math_ir(
                problem_text,
                api_key=args.openrouter_api_key or "",
                model=args.openrouter_model,
                timeout_sec=args.openrouter_timeout,
                site_url=args.openrouter_site_url,
                app_name=args.openrouter_app_name,
            )
        except OpenRouterError:
            raise
        args.ir_out.parent.mkdir(parents=True, exist_ok=True)
        args.ir_out.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[info] Math IR saved: {args.ir_out}")

    solution = solve_math_ir(ir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(solution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.yaml_out.write_text(format_reference_yaml(solution), encoding="utf-8")
    print(f"[info] Reference steps saved: {args.out}")
    print(f"[info] Reference steps YAML saved: {args.yaml_out}")


if __name__ == "__main__":
    main()
