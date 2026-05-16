#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Formalizer"))
sys.path.insert(0, str(ROOT / "ReferenceSolver"))
sys.path.insert(0, str(ROOT))

from llm_openrouter import extract_math_ir  # noqa: E402
from math_ir_solver import solve_math_ir  # noqa: E402


def parse_config(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must be a JSON object: {path}")
    return data


def parse_answer(raw: object) -> Optional[float]:
    text = str(raw or "").replace(",", "").replace("$", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def parse_expected_answer(row: Dict[str, object]) -> Optional[float]:
    response = str(row.get("offical response") or "")
    final_matches = re.findall(
        r"(?:final answer is|therefore[^.]*answer is|answer is)\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        response,
        flags=re.IGNORECASE,
    )
    if final_matches:
        return parse_answer(final_matches[-1])
    return parse_answer(row.get("offical answer"))


def parse_args() -> argparse.Namespace:
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", type=Path, default=ROOT / "local_config.json")
    base_args, _ = base.parse_known_args()
    config = parse_config(base_args.config)

    parser = argparse.ArgumentParser(description="Evaluate Math IR solver on question column of GSM8K Benchmark.csv.")
    parser.add_argument("--config", type=Path, default=base_args.config)
    parser.add_argument("--csv", type=Path, default=ROOT / "Benchmark" / "GSM8K Benchmark.csv")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "Benchmark" / "math_ir_cache")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of rows. 0 means all rows.")
    parser.add_argument("--start", type=int, default=1, help="1-based row index to start from.")
    parser.add_argument("--rows", default="", help="Comma-separated 1-based row indices. Overrides --start/--limit.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached Math IR and call the model again.")
    parser.add_argument("--offline-cache", action="store_true", help="Use only cached Math IR files; do not call OpenRouter.")
    parser.add_argument("--show-wrong", type=int, default=10)
    parser.add_argument("--show-failures", type=int, default=10)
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
    return parser.parse_args()


def cache_path(cache_dir: Path, row_index: int) -> Path:
    return cache_dir / f"{row_index:04d}.json"


def load_or_generate_ir(args: argparse.Namespace, row_index: int, question: str) -> Dict[str, object]:
    path = cache_path(args.cache_dir, row_index)
    if path.exists() and not args.refresh:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Cached IR must be a JSON object: {path}")
        return data
    if args.offline_cache:
        raise FileNotFoundError(f"No cached IR for row {row_index}: {path}")

    ir = extract_math_ir(
        question,
        api_key=args.openrouter_api_key or "",
        model=args.openrouter_model,
        timeout_sec=args.openrouter_timeout,
        site_url=args.openrouter_site_url,
        app_name=args.openrouter_app_name,
    )
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ir


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8-sig", newline="")))
    if args.rows:
        wanted = {int(item.strip()) for item in args.rows.split(",") if item.strip()}
        selected = [(index, row) for index, row in enumerate(rows, start=1) if index in wanted]
    else:
        selected = [(index, row) for index, row in enumerate(rows, start=1) if index >= args.start]
        if args.limit:
            selected = selected[: args.limit]

    correct = []
    wrong = []
    failed = []

    for row_index, row in selected:
        question = row.get("question", "")
        expected = parse_expected_answer(row)
        try:
            ir = load_or_generate_ir(args, row_index, question)
            solution = solve_math_ir(ir)
            actual = parse_answer(solution.get("answer", {}).get("value"))
            if expected is not None and actual is not None and abs(expected - actual) < 1e-6:
                correct.append(row_index)
            else:
                wrong.append((row_index, expected, actual, question))
        except Exception as exc:
            failed.append((row_index, question, str(exc)))

        done = len(correct) + len(wrong) + len(failed)
        if done % 10 == 0:
            print(f"[progress] done={done} correct={len(correct)} wrong={len(wrong)} failed={len(failed)}")

    total = len(selected)
    accuracy = (len(correct) / total * 100) if total else 0.0
    print(f"rows={total} correct={len(correct)} wrong={len(wrong)} failed={len(failed)} accuracy={accuracy:.2f}%")

    if wrong and args.show_wrong:
        print("\nwrong:")
        for row_index, expected, actual, question in wrong[: args.show_wrong]:
            print(f"{row_index}: expected={expected} actual={actual} question={question}")
    if failed and args.show_failures:
        print("\nfailed:")
        for row_index, question, error in failed[: args.show_failures]:
            print(f"{row_index}: {question}")
            print(f"  {error}")


if __name__ == "__main__":
    main()
