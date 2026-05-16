#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Formalizer"))
sys.path.insert(0, str(ROOT))

from graph_model import Node  # noqa: E402
from problem_spec import build_problem_spec  # noqa: E402
from ReferenceSolver.reference_solver import solve_reference  # noqa: E402


def parse_answer(raw: object) -> Optional[float]:
    text = str(raw or "").replace(",", "").replace("$", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate rule/spec/solver coverage on the local GSM8K benchmark CSV.")
    parser.add_argument("--csv", type=Path, default=ROOT / "Benchmark" / "GSM8K Benchmark.csv")
    parser.add_argument("--show-failures", type=int, default=10)
    parser.add_argument("--show-wrong", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8-sig", newline="")))
    solved = []
    correct = []
    wrong = []
    failed = []

    for index, row in enumerate(rows, start=1):
        question = row.get("question", "")
        problem_node = Node(
            key="problem:problem_txt",
            label="Problem",
            name="problem_txt",
            properties={"text": question},
        )
        spec = build_problem_spec({"problem:problem_txt": problem_node}, [])
        try:
            solution = solve_reference(spec)
        except Exception as exc:
            failed.append((index, question, str(exc)))
            continue

        solved.append(index)
        expected = parse_answer(row.get("offical answer"))
        actual = parse_answer(solution.get("answer", {}).get("value"))
        if expected is not None and actual is not None and abs(expected - actual) < 1e-6:
            correct.append(index)
        else:
            wrong.append((index, expected, actual, question))

    print(f"rows={len(rows)} solved={len(solved)} correct={len(correct)} wrong={len(wrong)} failed={len(failed)}")
    if wrong and args.show_wrong:
        print("\nwrong:")
        for index, expected, actual, question in wrong[: args.show_wrong]:
            print(f"{index}: expected={expected} actual={actual} question={question}")
    if failed and args.show_failures:
        print("\nfailed:")
        for index, question, error in failed[: args.show_failures]:
            print(f"{index}: {question}")
            print(f"  {error.split('Details:')[-1].strip()}")


if __name__ == "__main__":
    main()
