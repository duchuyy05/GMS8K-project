#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


ProblemSpec = Dict[str, Dict[str, object]]


def _number(raw: object) -> Optional[float]:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.replace(",", "").replace("$", ""))
        except ValueError:
            return None
    return None


def _format_number(value: float, *, money: bool = False) -> str:
    if money:
        return f"{value:.2f}"
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _format_yaml_scalar(value: object, *, money: bool = False) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _format_number(float(value), money=money)
    return str(value)


def _money_inputs(spec: ProblemSpec) -> List[Tuple[str, float]]:
    values: List[Tuple[str, float]] = []
    for name, attrs in spec.items():
        if name == "target" or attrs.get("location") != "input":
            continue
        if attrs.get("unit") != "dollars" or not name.endswith("_price"):
            continue
        value = _number(attrs.get("value"))
        if value is not None:
            values.append((name, value))
    return values


def _time_input(spec: ProblemSpec) -> Optional[Tuple[str, float]]:
    for name, attrs in spec.items():
        if attrs.get("location") != "input":
            continue
        if attrs.get("unit") not in {"day", "days", "week", "weeks", "month", "months", "year", "years"}:
            continue
        value = _number(attrs.get("value"))
        if value is not None:
            return name, value
    return None


def _same_unit(left: object, right: object) -> bool:
    left_text = str(left or "").lower().strip()
    right_text = str(right or "").lower().strip()
    if left_text == right_text:
        return True
    return left_text.rstrip("s") == right_text.rstrip("s")


def _solve_money_periodic_cost(spec: ProblemSpec) -> Dict[str, object]:
    prices = _money_inputs(spec)
    period = _time_input(spec)
    target = spec.get("target", {})
    target_name = str(target.get("value") or "answer")
    target_unit = str(target.get("unit") or "unknown")

    if len(prices) < 2 or period is None or target_unit != "dollars":
        raise ValueError(
            "ReferenceSolver currently supports repeated daily/periodic money-cost problems "
            "with at least two price inputs and one time input."
        )

    price_names = [name for name, _ in prices]
    daily_value = sum(value for _, value in prices)
    period_name, period_value = period
    total_value = daily_value * period_value

    steps = [
        {
            "expr": " + ".join(price_names),
            "result": "daily_cost",
            "value": daily_value,
            "unit": "dollars",
        },
        {
            "expr": f"daily_cost * {period_name}",
            "result": target_name,
            "value": total_value,
            "unit": target_unit,
        },
    ]
    return {
        "reference_steps": steps,
        "answer": {"value": total_value, "unit": target_unit},
    }


def _solve_operation_graph_problem(spec: ProblemSpec) -> Dict[str, object]:
    target = spec.get("target", {})
    target_operation = str(target.get("operation") or "").lower()
    supported_target_ops = {
        "sum",
        "product",
        "quotient",
        "subtract",
        "absolute_difference",
        "inventory_remaining",
        "backsolve_remaining_percent",
    }
    if target_operation not in supported_target_ops:
        raise ValueError("No generic operation target found.")

    resolved: Dict[str, float] = {}
    resolving: Set[str] = set()
    steps: List[Dict[str, object]] = []

    def add_step(expr: str, result: str, value: float, unit: str) -> None:
        steps.append(
            {
                "expr": expr,
                "result": result,
                "value": value,
                "unit": unit,
            }
        )

    def resolve_operand(raw: object) -> float:
        if isinstance(raw, (int, float)):
            return float(raw)
        parsed = _number(raw)
        if parsed is not None and str(raw) not in spec:
            return parsed
        return resolve(str(raw))

    def operand_label(raw: object) -> str:
        if isinstance(raw, (int, float)):
            return _format_number(float(raw))
        return str(raw)

    def eval_operation(name: str, attrs: Dict[str, object]) -> float:
        operation = str(attrs.get("operation") or "").lower()
        unit = str(attrs.get("unit") or "")
        value = _number(attrs.get("value"))

        if operation in {"", "amount", "state", "difference"} and value is not None:
            return value
        if operation == "sum":
            terms = attrs.get("terms")
            if not isinstance(terms, list) or not terms:
                raise ValueError(f"Sum operation needs terms: {name}")
            result = sum(resolve_operand(term) for term in terms)
            add_step(" + ".join(operand_label(term) for term in terms), name, result, unit)
            return result
        if operation == "product":
            factors = attrs.get("factors")
            if not isinstance(factors, list) or not factors:
                raise ValueError(f"Product operation needs factors: {name}")
            result = 1.0
            for factor in factors:
                result *= resolve_operand(factor)
            add_step(" * ".join(operand_label(factor) for factor in factors), name, result, unit)
            return result
        if operation == "quotient":
            numerator = attrs.get("numerator")
            denominator = attrs.get("denominator")
            denominator_value = resolve_operand(denominator)
            if denominator_value == 0:
                raise ValueError(f"Division by zero in {name}")
            result = resolve_operand(numerator) / denominator_value
            add_step(f"{operand_label(numerator)} / {operand_label(denominator)}", name, result, unit)
            return result
        if operation == "subtract":
            terms = attrs.get("terms")
            if not isinstance(terms, list) or len(terms) < 2:
                raise ValueError(f"Subtract operation needs at least two terms: {name}")
            first, rest = terms[0], terms[1:]
            result = resolve_operand(first) - sum(resolve_operand(term) for term in rest)
            add_step(
                f"{operand_label(first)} - " + " - ".join(operand_label(term) for term in rest),
                name,
                result,
                unit,
            )
            return result
        if operation == "inventory_remaining":
            initial_terms = attrs.get("initial_terms")
            subtract_terms = attrs.get("subtract_terms")
            if not isinstance(initial_terms, list) or not isinstance(subtract_terms, list):
                raise ValueError(f"Inventory operation needs initial_terms/subtract_terms: {name}")
            initial_total = sum(resolve_operand(term) for term in initial_terms)
            subtract_total = sum(resolve_operand(term) for term in subtract_terms)
            result = initial_total - subtract_total
            add_step(
                " + ".join(operand_label(term) for term in initial_terms)
                + " - "
                + " - ".join(operand_label(term) for term in subtract_terms),
                name,
                result,
                unit,
            )
            return result
        if operation == "absolute_difference":
            terms = attrs.get("terms")
            if not isinstance(terms, list) or len(terms) < 2:
                raise ValueError(f"Absolute difference needs two terms: {name}")
            left, right = terms[0], terms[1]
            result = abs(resolve_operand(left) - resolve_operand(right))
            add_step(f"abs({operand_label(left)} - {operand_label(right)})", name, result, unit)
            return result
        if operation in {"add_difference", "subtract_difference"}:
            source_name = str(attrs.get("source") or "")
            diff_name = str(attrs.get("difference") or "")
            if not source_name or not diff_name:
                raise ValueError(f"Missing comparison dependency for {name}.")
            source_value = resolve(source_name)
            diff_value = resolve(diff_name)
            if operation == "add_difference":
                result = source_value + diff_value
                expr = f"{source_name} + {diff_name}"
            else:
                result = source_value - diff_value
                expr = f"{source_name} - {diff_name}"
            add_step(expr, name, result, unit)
            return result
        if operation == "percent_of":
            source_name = str(attrs.get("source") or "")
            percent = _number(attrs.get("percent"))
            if not source_name or percent is None:
                raise ValueError(f"Missing percent dependency for {name}.")
            result = resolve(source_name) * percent / 100
            add_step(f"{source_name} * {percent:g} / 100", name, result, unit)
            return result
        if operation in {"add_percent", "subtract_percent"}:
            source_name = str(attrs.get("source") or "")
            percent = _number(attrs.get("percent"))
            if not source_name or percent is None:
                raise ValueError(f"Missing percent dependency for {name}.")
            source_value = resolve(source_name)
            delta = source_value * percent / 100
            result = source_value + delta if operation == "add_percent" else source_value - delta
            sign = "+" if operation == "add_percent" else "-"
            add_step(f"{source_name} {sign} ({source_name} * {percent:g} / 100)", name, result, unit)
            return result
        if operation == "backsolve_remaining_percent":
            final_name = str(attrs.get("final") or "")
            remaining_percents = attrs.get("remaining_percents")
            fixed_subtractions = attrs.get("fixed_subtractions")
            if not final_name or not isinstance(remaining_percents, list):
                raise ValueError(f"Missing backsolve dependencies for {name}.")
            result = resolve(final_name)
            expr_parts = [final_name]
            if isinstance(fixed_subtractions, list):
                for fixed_name in fixed_subtractions:
                    result += resolve_operand(fixed_name)
                    expr_parts.append(f"+ {operand_label(fixed_name)}")
                add_step(" ".join(expr_parts), "before_fixed_spending", result, unit)
            current_name = "before_fixed_spending" if len(expr_parts) > 1 else final_name
            for index, percent_raw in enumerate(reversed(remaining_percents), start=1):
                percent = _number(percent_raw)
                if percent in {None, 0}:
                    raise ValueError(f"Invalid remaining percent for {name}: {percent_raw}")
                previous = result / (float(percent) / 100)
                previous_name = name if index == len(remaining_percents) else f"before_percent_spending_{len(remaining_percents) - index}"
                add_step(f"{current_name} / ({_format_number(float(percent))} / 100)", previous_name, previous, unit)
                result = previous
                current_name = previous_name
            return result
        if operation == "unit_convert":
            source_name = str(attrs.get("source") or "")
            factor = _number(attrs.get("factor"))
            if not source_name or factor is None:
                raise ValueError(f"Missing unit conversion dependency for {name}.")
            result = resolve(source_name) * factor
            add_step(f"{source_name} * {_format_number(factor)}", name, result, unit)
            return result

        raise ValueError(f"Unsupported generic operation for {name}: {operation or '<none>'}")

    def resolve(name: str) -> float:
        if name in resolved:
            return resolved[name]
        if name in resolving:
            raise ValueError(f"Cyclic dependency while resolving {name}.")
        attrs = spec.get(name)
        if not isinstance(attrs, dict):
            raise ValueError(f"Unknown reference variable: {name}")
        resolving.add(name)
        result = eval_operation(name, attrs)
        resolving.remove(name)
        resolved[name] = result
        return result

    target_name = str(target.get("value") or "answer")
    target_unit = str(target.get("unit") or "units")
    target_attrs = dict(target)
    target_attrs["unit"] = target_unit
    answer_value = eval_operation(target_name, target_attrs)
    return {
        "reference_steps": steps,
        "answer": {"value": answer_value, "unit": target_unit},
    }


def _solve_total_comparison_problem(spec: ProblemSpec) -> Dict[str, object]:
    target = spec.get("target", {})
    raw_terms = target.get("terms")
    target_name = str(target.get("value") or "answer")
    target_unit = str(target.get("unit") or "items")
    if str(target.get("operation") or "").lower() != "sum":
        comparison_terms = [
            attrs
            for name, attrs in spec.items()
            if name != "target"
            and str(attrs.get("role") or "").lower() == "comparison"
            and attrs.get("source")
            and attrs.get("target")
        ]
        if len(comparison_terms) != 1:
            raise ValueError("No sum target found.")
        comparison = comparison_terms[0]
        raw_terms = [comparison["source"], comparison["target"]]
        target_name = "total_items"
        target_unit = "items"
    if not isinstance(raw_terms, list) or len(raw_terms) < 2:
        raise ValueError("Sum target must contain at least two terms.")
    resolved: Dict[str, float] = {}
    resolving: Set[str] = set()
    steps: List[Dict[str, object]] = []

    def add_step(expr: str, result: str, value: float, unit: str) -> None:
        steps.append(
            {
                "expr": expr,
                "result": result,
                "value": value,
                "unit": unit,
            }
        )

    def resolve(name: str) -> float:
        if name in resolved:
            return resolved[name]
        if name in resolving:
            raise ValueError(f"Cyclic dependency while resolving {name}.")
        attrs = spec.get(name)
        if not isinstance(attrs, dict):
            raise ValueError(f"Unknown reference variable: {name}")
        resolving.add(name)

        operation = str(attrs.get("operation") or "").lower()
        unit = str(attrs.get("unit") or target_unit)
        value = _number(attrs.get("value"))

        if operation in {"", "amount", "state", "difference"} and value is not None:
            result = value
        elif operation in {"add_difference", "subtract_difference"}:
            source_name = str(attrs.get("source") or "")
            diff_name = str(attrs.get("difference") or "")
            if not source_name or not diff_name:
                raise ValueError(f"Missing comparison dependency for {name}.")
            source_value = resolve(source_name)
            diff_value = resolve(diff_name)
            if operation == "add_difference":
                result = source_value + diff_value
                expr = f"{source_name} + {diff_name}"
            else:
                result = source_value - diff_value
                expr = f"{source_name} - {diff_name}"
            add_step(expr, name, result, unit)
        else:
            raise ValueError(f"Unsupported comparison operation for {name}: {operation or '<none>'}")

        resolving.remove(name)
        resolved[name] = result
        return result

    terms = [str(term) for term in raw_terms]
    values = [resolve(term) for term in terms]
    total_value = sum(values)
    add_step(" + ".join(terms), target_name, total_value, target_unit)
    return {
        "reference_steps": steps,
        "answer": {"value": total_value, "unit": target_unit},
    }


def _length_to_inches(value: float, unit: object) -> float:
    unit_text = str(unit or "").lower().strip()
    if unit_text in {"inch", "inches", "in"}:
        return value
    if unit_text in {"foot", "feet", "ft"}:
        return value * 12
    raise ValueError(f"Unsupported length unit for volume: {unit}")


def _solve_volume_difference_problem(spec: ProblemSpec) -> Dict[str, object]:
    target = spec.get("target", {})
    if str(target.get("operation") or "").lower() != "absolute_difference":
        raise ValueError("No volume-difference target found.")
    raw_terms = target.get("terms")
    if not isinstance(raw_terms, list) or len(raw_terms) < 2:
        raise ValueError("Volume difference target must contain at least two terms.")

    target_name = str(target.get("value") or "volume_difference")
    target_unit = str(target.get("unit") or "cubic_inches")
    resolved: Dict[str, float] = {}
    resolving: Set[str] = set()
    steps: List[Dict[str, object]] = []

    def add_step(expr: str, result: str, value: float, unit: str) -> None:
        steps.append(
            {
                "expr": expr,
                "result": result,
                "value": value,
                "unit": unit,
            }
        )

    def resolve(name: str) -> float:
        if name in resolved:
            return resolved[name]
        if name in resolving:
            raise ValueError(f"Cyclic dependency while resolving {name}.")
        attrs = spec.get(name)
        if not isinstance(attrs, dict):
            raise ValueError(f"Unknown reference variable: {name}")
        resolving.add(name)

        operation = str(attrs.get("operation") or "").lower()
        amount = _number(attrs.get("value"))
        unit = str(attrs.get("unit") or "")
        if str(attrs.get("role") or "").lower() == "dimension" and amount is not None:
            result = _length_to_inches(amount, unit)
            if unit.lower() in {"foot", "feet", "ft"}:
                add_step(f"{name} * 12", f"{name}_inches", result, "inches")
        elif operation == "rectangular_volume":
            dimensions = attrs.get("dimensions")
            if not isinstance(dimensions, list) or len(dimensions) != 3:
                raise ValueError(f"Volume {name} must contain exactly three dimensions.")
            dimension_names = [str(dimension) for dimension in dimensions]
            dimension_values = [resolve(dimension_name) for dimension_name in dimension_names]
            result = dimension_values[0] * dimension_values[1] * dimension_values[2]
            expr_terms = [
                f"{dimension_name}_inches"
                if str(spec[dimension_name].get("unit") or "").lower() in {"foot", "feet", "ft"}
                else dimension_name
                for dimension_name in dimension_names
            ]
            add_step(" * ".join(expr_terms), name, result, "cubic_inches")
        else:
            raise ValueError(f"Unsupported volume operation for {name}: {operation or '<none>'}")

        resolving.remove(name)
        resolved[name] = result
        return result

    terms = [str(term) for term in raw_terms[:2]]
    left_value = resolve(terms[0])
    right_value = resolve(terms[1])
    difference = abs(left_value - right_value)
    add_step(f"abs({terms[0]} - {terms[1]})", target_name, difference, target_unit)
    return {
        "reference_steps": steps,
        "answer": {"value": difference, "unit": target_unit},
    }


def _input_changes(spec: ProblemSpec, direction: str) -> List[str]:
    names = [
        name
        for name, attrs in spec.items()
        if name != "target"
        and attrs.get("location") == "input"
        and str(attrs.get("direction") or "").lower() == direction
    ]
    return sorted(names, key=lambda name: _number(spec[name].get("order")) or 0)


def _is_derived_remaining(spec: ProblemSpec, name: str) -> bool:
    attrs = spec.get(name)
    if not isinstance(attrs, dict):
        return False
    role = str(attrs.get("role") or "").lower()
    return attrs.get("location") == "derived" and (role == "intermediate" or "remaining" in name)


def _fraction_ratio(attrs: Dict[str, object]) -> Optional[float]:
    numerator = _number(attrs.get("numerator"))
    denominator = _number(attrs.get("denominator"))
    if numerator is not None and denominator not in {None, 0}:
        return numerator / float(denominator)
    return _number(attrs.get("fraction"))


def _solve_fractional_state_backsolve(spec: ProblemSpec) -> Dict[str, object]:
    target = spec.get("target", {})
    target_name = str(target.get("value") or "answer")
    target_unit = str(target.get("unit") or "unknown")
    if not target_name or target_name == "answer":
        raise ValueError("No fractional state target found.")

    target_attrs = spec.get(target_name)
    if not isinstance(target_attrs, dict) or target_attrs.get("location") != "derived":
        raise ValueError("No fractional state target found.")

    for change_name, attrs in spec.items():
        if change_name == "target" or not isinstance(attrs, dict):
            continue
        if attrs.get("location") != "input":
            continue
        if str(attrs.get("operation") or "").lower() != "fraction_of":
            continue

        amount = _number(attrs.get("value"))
        source_name = str(attrs.get("source") or "")
        ratio = _fraction_ratio(attrs)
        source_attrs = spec.get(source_name)
        if (
            amount is None
            or ratio in {None, 0}
            or not source_name
            or not isinstance(source_attrs, dict)
            or source_attrs.get("location") != "derived"
        ):
            continue

        source_unit = str(source_attrs.get("unit") or target_unit if target_unit != "unknown" else attrs.get("unit") or "units")
        source_value = amount / float(ratio)
        steps = [
            {
                "expr": f"{change_name} / {_format_number(float(ratio))}",
                "result": source_name,
                "value": source_value,
                "unit": source_unit,
            }
        ]

        if target_name == source_name:
            answer_value = source_value
        else:
            answer_value = source_value - amount
            steps.append(
                {
                    "expr": f"{source_name} - {change_name}",
                    "result": target_name,
                    "value": answer_value,
                    "unit": target_unit if target_unit != "unknown" else source_unit,
                }
            )

        return {
            "reference_steps": steps,
            "answer": {
                "value": answer_value,
                "unit": target_unit if target_unit != "unknown" else source_unit,
            },
        }

    raise ValueError("No fractional state backsolve found.")


def _solve_quantity_change_problem(spec: ProblemSpec) -> Dict[str, object]:
    target = spec.get("target", {})
    target_name = str(target.get("value") or "answer")
    target_unit = str(target.get("unit") or "unknown")

    initial_name: Optional[str] = None
    initial_value: Optional[float] = None
    initial_unit: Optional[str] = None
    for name, attrs in spec.items():
        if name == "target" or attrs.get("location") != "input":
            continue
        if str(attrs.get("role") or "").lower() != "initial":
            continue
        value = _number(attrs.get("value"))
        if value is None:
            continue
        initial_name = name
        initial_value = value
        initial_unit = str(attrs.get("unit") or target_unit)
        break

    if initial_name is None or initial_value is None:
        raise ValueError("No initial quantity input found.")
    if target_unit != "unknown" and not _same_unit(initial_unit, target_unit):
        raise ValueError("Initial quantity unit does not match target unit.")

    change_names = _input_changes(spec, "decrease") + _input_changes(spec, "increase")
    if not change_names:
        raise ValueError("No quantity changes found.")

    resolved: Dict[str, float] = {initial_name: initial_value}
    resolving: Set[str] = set()
    steps: List[Dict[str, object]] = []
    decreases = _input_changes(spec, "decrease")
    increases = _input_changes(spec, "increase")

    def add_step(expr: str, result: str, value: float, unit: str) -> None:
        steps.append(
            {
                "expr": expr,
                "result": result,
                "value": value,
                "unit": unit,
            }
        )

    def resolve(name: str) -> float:
        if name in resolved:
            return resolved[name]
        if name in resolving:
            raise ValueError(f"Cyclic dependency while resolving {name}.")
        attrs = spec.get(name)
        if not isinstance(attrs, dict):
            raise ValueError(f"Unknown reference variable: {name}")

        resolving.add(name)
        operation = str(attrs.get("operation") or "").lower()
        unit = str(attrs.get("unit") or target_unit)

        amount = _number(attrs.get("value"))
        if operation in {"", "amount", "state"} and amount is not None:
            value = amount
        elif operation == "fraction_of":
            source_name = str(attrs.get("source") or initial_name)
            source_value = resolve(source_name)
            numerator = _number(attrs.get("numerator"))
            denominator = _number(attrs.get("denominator"))
            fraction = _number(attrs.get("fraction"))
            if numerator is not None and denominator not in {None, 0}:
                value = source_value * numerator / float(denominator)
                expr = f"{source_name} * {_format_number(numerator)} / {_format_number(float(denominator))}"
            elif fraction is not None:
                value = source_value * fraction
                expr = f"{source_name} * {_format_number(fraction)}"
            else:
                raise ValueError(f"Missing fraction values for {name}.")
            add_step(expr, name, value, unit)
        elif operation == "multiple_of":
            source_name = str(attrs.get("source") or "")
            multiplier = _number(attrs.get("multiplier"))
            if not source_name or multiplier is None:
                raise ValueError(f"Missing multiple dependency for {name}.")
            source_value = resolve(source_name)
            value = source_value * multiplier
            add_step(f"{source_name} * {_format_number(multiplier)}", name, value, unit)
        else:
            raise ValueError(f"Unsupported quantity operation for {name}: {operation or '<none>'}")

        resolving.remove(name)
        resolved[name] = value
        return value

    has_sequential_remaining = any(
        _is_derived_remaining(spec, str(spec[name].get("source") or ""))
        for name in decreases
    )

    if has_sequential_remaining and not increases:
        current_value = initial_value
        current_name = initial_name
        for index, name in enumerate(decreases):
            attrs = spec[name]
            operation = str(attrs.get("operation") or "").lower()
            unit = str(attrs.get("unit") or target_unit)
            source_name = str(attrs.get("source") or current_name)
            if _is_derived_remaining(spec, source_name):
                resolved[source_name] = current_value
                current_name = source_name
            source_value = current_value if _is_derived_remaining(spec, source_name) else resolve(source_name)

            amount = _number(attrs.get("value"))
            if operation in {"", "amount"} and amount is not None:
                value = amount
                add_step(_format_number(value), name, value, unit)
            elif operation == "fraction_of":
                numerator = _number(attrs.get("numerator"))
                denominator = _number(attrs.get("denominator"))
                fraction = _number(attrs.get("fraction"))
                if numerator is not None and denominator not in {None, 0}:
                    value = source_value * numerator / float(denominator)
                    expr = f"{source_name} * {_format_number(numerator)} / {_format_number(float(denominator))}"
                elif fraction is not None:
                    value = source_value * fraction
                    expr = f"{source_name} * {_format_number(fraction)}"
                else:
                    raise ValueError(f"Missing fraction values for {name}.")
                add_step(expr, name, value, unit)
            else:
                raise ValueError(f"Unsupported sequential decrease operation for {name}: {operation or '<none>'}")

            resolved[name] = value
            current_value -= value
            next_remaining_name: Optional[str] = None
            if index + 1 < len(decreases):
                next_attrs = spec[decreases[index + 1]]
                next_source = str(next_attrs.get("source") or "")
                if _is_derived_remaining(spec, next_source):
                    next_remaining_name = next_source
            if next_remaining_name:
                add_step(f"{current_name} - {name}", next_remaining_name, current_value, unit)
                current_name = next_remaining_name
                resolved[current_name] = current_value
    else:
        for name in decreases + increases:
            resolve(name)

    total_value = initial_value
    expr_parts = [initial_name]
    for name in decreases:
        total_value -= resolved[name]
        expr_parts.append(f"- {name}")
    for name in increases:
        total_value += resolved[name]
        expr_parts.append(f"+ {name}")

    steps.append(
        {
            "expr": " ".join(expr_parts),
            "result": target_name,
            "value": total_value,
            "unit": target_unit if target_unit != "unknown" else initial_unit,
        }
    )
    return {
        "reference_steps": steps,
        "answer": {"value": total_value, "unit": target_unit if target_unit != "unknown" else initial_unit},
    }


def solve_reference(spec: ProblemSpec) -> Dict[str, object]:
    errors: List[str] = []
    for solver in (
        _solve_money_periodic_cost,
        _solve_operation_graph_problem,
        _solve_total_comparison_problem,
        _solve_volume_difference_problem,
        _solve_fractional_state_backsolve,
        _solve_quantity_change_problem,
    ):
        try:
            return solver(spec)
        except ValueError as exc:
            errors.append(str(exc))

    raise ValueError(
        "ReferenceSolver currently supports repeated daily/periodic money-cost problems "
        "comparison total problems, rectangular volume differences, and initial-quantity change problems with fractions/multiples. "
        f"Details: {' | '.join(errors)}"
    )


def format_reference_yaml(solution: Dict[str, object]) -> str:
    steps = solution.get("reference_steps", [])
    answer = solution.get("answer", {})
    lines = ["reference_steps:"]
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            lines.append(f"  - expr: {_format_yaml_scalar(step.get('expr', ''))}")
            lines.append(f"    result: {_format_yaml_scalar(step.get('result', ''))}")
            if "value" in step:
                lines.append(f"    value: {_format_yaml_scalar(step['value'], money=step.get('unit') == 'dollars')}")
            if "unit" in step:
                lines.append(f"    unit: {_format_yaml_scalar(step['unit'])}")
            lines.append("")
    lines.append("answer:")
    if isinstance(answer, dict):
        unit = answer.get("unit")
        if "value" in answer:
            lines.append(f"  value: {_format_yaml_scalar(answer['value'], money=unit == 'dollars')}")
        if unit is not None:
            lines.append(f"  unit: {_format_yaml_scalar(unit)}")
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve a canonical problem spec into reference steps.")
    parser.add_argument("--spec", type=Path, default=Path("Formalizer/problem_spec.json"))
    parser.add_argument("--out", type=Path, default=Path("ReferenceSolver/reference_steps.json"))
    parser.add_argument("--yaml-out", type=Path, default=Path("ReferenceSolver/reference_steps.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"Problem spec must be a JSON object: {args.spec}")

    solution = solve_reference(spec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(solution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.yaml_out.write_text(format_reference_yaml(solution), encoding="utf-8")
    print(f"[info] Reference steps saved: {args.out}")
    print(f"[info] Reference steps YAML saved: {args.yaml_out}")


if __name__ == "__main__":
    main()
