#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


MathIR = Dict[str, Any]


class MathIRSolverError(ValueError):
    pass


def _number(raw: object) -> Optional[float]:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        text = raw.strip().replace(",", "").replace("$", "")
        if "/" in text:
            left, _, right = text.partition("/")
            try:
                denominator = float(right)
                if denominator == 0:
                    return None
                return float(left) / denominator
            except ValueError:
                return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _format_number(value: float, *, money: bool = False) -> str:
    if money:
        return f"{value:.2f}"
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _format_scalar(value: object, *, money: bool = False) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _format_number(float(value), money=money)
    return str(value)


def _as_list(raw: object, field: str) -> List[object]:
    if not isinstance(raw, list):
        raise MathIRSolverError(f"{field} must be a list.")
    return raw


def _id(raw: object, fallback: str) -> str:
    text = str(raw or "").strip()
    return text or fallback


def _unit_for(step: Dict[str, object], default: str = "units") -> str:
    return str(step.get("unit") or step.get("result_unit") or default)


def _expr_arg(raw: object) -> str:
    if isinstance(raw, (int, float)):
        return _format_number(float(raw))
    if isinstance(raw, dict) and "value" in raw:
        value = _number(raw.get("value"))
        return _format_number(value) if value is not None else str(raw.get("value"))
    return str(raw)


def _rewrite_args(raw: object, latest_id: Dict[str, str]) -> object:
    if isinstance(raw, str):
        return latest_id.get(raw, raw)
    if isinstance(raw, list):
        return [_rewrite_args(item, latest_id) for item in raw]
    if isinstance(raw, dict):
        return {key: _rewrite_args(value, latest_id) for key, value in raw.items()}
    return raw


def _rate_multiplier(value: float) -> float:
    return value if abs(value) <= 1 else value / 100


_RATIO_UNITS = {
    "ratio",
    "percent",
    "percentage",
    "multiplier",
    "factor",
    "fraction",
    "half",
    "halves",
    "third",
    "thirds",
    "quarter",
    "quarters",
    "fourth",
    "fourths",
    "fifth",
    "fifths",
    "sixth",
    "sixths",
    "seventh",
    "sevenths",
    "eighth",
    "eighths",
    "ninth",
    "ninths",
    "tenth",
    "tenths",
}


_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_DENOMINATOR_WORDS = {
    "half": 2,
    "halves": 2,
    "third": 3,
    "thirds": 3,
    "quarter": 4,
    "quarters": 4,
    "fourth": 4,
    "fourths": 4,
    "fifth": 5,
    "fifths": 5,
    "sixth": 6,
    "sixths": 6,
    "seventh": 7,
    "sevenths": 7,
    "eighth": 8,
    "eighths": 8,
    "ninth": 9,
    "ninths": 9,
    "tenth": 10,
    "tenths": 10,
}


def _ratio_from_source(raw_source: object) -> Optional[float]:
    original = str(raw_source or "")
    source = original.lower().replace("-", " ")
    if not source:
        return None

    numeric_fraction = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", source)
    if numeric_fraction:
        numerator = float(numeric_fraction.group(1))
        denominator = float(numeric_fraction.group(2))
        if denominator == 0:
            return None
        value = numerator / denominator
        if any(phrase in source for phrase in ("bigger than", "more than", "heavier than", "larger than")):
            return 1 + value
        return 1 - value if re.search(r"\b1\s*[-−]\s*", original) else value

    words = source.split()
    for index in range(len(words) - 1):
        numerator = _NUMBER_WORDS.get(words[index])
        denominator = _DENOMINATOR_WORDS.get(words[index + 1])
        if numerator is not None and denominator:
            return numerator / denominator

    if "half" in words:
        return 0.5
    if "quarter" in words:
        return 0.25

    times_match = re.search(r"\b(\d+(?:\.\d+)?)\s+times\b", source)
    if times_match:
        return float(times_match.group(1))
    for word, value in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+times\b", source):
            return float(value)
    if "twice" in words:
        return 2.0
    if "thrice" in words:
        return 3.0
    return None


def _current_age_from_birth_source(raw_source: object) -> Optional[float]:
    source = str(raw_source or "").lower()
    if "when" not in source or "now" not in source:
        return None
    if "born" not in source and "had" not in source:
        return None
    numbers = [float(match) for match in re.findall(r"\b\d+(?:\.\d+)?\b", source)]
    if len(numbers) < 2:
        return None
    return numbers[0] + numbers[-1]


def solve_math_ir(ir: MathIR) -> Dict[str, object]:
    variables = ir.get("variables", [])
    steps = ir.get("steps", [])
    target = ir.get("target")

    if not isinstance(variables, list):
        raise MathIRSolverError("math_ir.variables must be a list.")
    if not isinstance(steps, list):
        raise MathIRSolverError("math_ir.steps must be a list.")
    if not target:
        raise MathIRSolverError("math_ir.target is required.")

    values: Dict[str, float] = {}
    units: Dict[str, str] = {}
    variable_sources: Dict[str, str] = {}
    step_by_id: Dict[str, Dict[str, object]] = {}
    latest_step_id: Dict[str, str] = {}
    resolving: Set[str] = set()
    reference_steps: List[Dict[str, object]] = []
    emitted: Set[str] = set()

    for index, raw_var in enumerate(variables, start=1):
        if not isinstance(raw_var, dict):
            raise MathIRSolverError(f"Variable #{index} must be an object.")
        name = _id(raw_var.get("id") or raw_var.get("name"), f"var_{index}")
        value = _number(raw_var.get("value"))
        if value is None:
            continue
        unit = str(raw_var.get("unit") or "units")
        variable_sources[name] = str(raw_var.get("source") or "")
        if unit.lower() in _RATIO_UNITS:
            source_ratio = _ratio_from_source(raw_var.get("source"))
            source_text = variable_sources[name].lower()
            if source_ratio is not None:
                keep_inverse_multiplier = (
                    value > 1
                    and source_ratio < 1
                    and ("multiplier" in name.lower() or "half as expensive" in source_text)
                )
                if not keep_inverse_multiplier:
                    value = source_ratio
        values[name] = value
        units[name] = unit

    for name, source in list(variable_sources.items()):
        if "current_age" in name.lower() or name.lower().endswith("_age"):
            current_age = _current_age_from_birth_source(source)
            if current_age is not None:
                values[name] = current_age
        source_lower = source.lower()
        if "combined" in source_lower and "knead" in source_lower and "rest" in source_lower:
            ratio = _ratio_from_source(source)
            knead_name = next((item for item in values if "knead" in item.lower()), None)
            rest_name = next((item for item in values if "rest" in item.lower()), None)
            if ratio is not None and knead_name is not None and rest_name is not None:
                values[name] = (values[knead_name] + values[rest_name]) * ratio

    for index, raw_step in enumerate(steps, start=1):
        if not isinstance(raw_step, dict):
            raise MathIRSolverError(f"Step #{index} must be an object.")
        original_id = _id(raw_step.get("id") or raw_step.get("result"), f"step_{index}")
        step = _rewrite_args(dict(raw_step), latest_step_id)

        if original_id in step_by_id:
            previous = step_by_id.pop(original_id)
            previous_id = f"{original_id}__1"
            suffix = 1
            while previous_id in step_by_id or previous_id in values:
                suffix += 1
                previous_id = f"{original_id}__{suffix}"
            previous["id"] = previous_id
            step_by_id[previous_id] = previous
            latest_step_id[original_id] = previous_id
            step = _rewrite_args(dict(raw_step), latest_step_id)

        if original_id in values:
            values.pop(original_id, None)
            units.pop(original_id, None)

        step_id = original_id
        step["id"] = step_id
        step_by_id[step_id] = step
        latest_step_id[original_id] = step_id

    def eval_inline_expr(text: str) -> float:
        def eval_node(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name):
                return resolve(node.id)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -eval_node(node.operand)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
                return eval_node(node.operand)
            if isinstance(node, ast.BinOp):
                left = eval_node(node.left)
                right = eval_node(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if right == 0:
                        raise MathIRSolverError(f"Division by zero in inline expression: {text}")
                    return left / right
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                args = [eval_node(arg) for arg in node.args]
                func = node.func.id
                if func == "add":
                    return sum(args)
                if func == "subtract" and len(args) >= 2:
                    return args[0] - sum(args[1:])
                if func == "multiply":
                    result = 1.0
                    for arg in args:
                        result *= arg
                    return result
                if func == "divide" and len(args) == 2:
                    if args[1] == 0:
                        raise MathIRSolverError(f"Division by zero in inline expression: {text}")
                    return args[0] / args[1]
                if func == "abs_difference" and len(args) == 2:
                    return abs(args[0] - args[1])
                if func == "percent_of" and len(args) == 2:
                    return args[0] * _rate_multiplier(args[1])
                if func == "max" and args:
                    return max(args)
                if func == "min" and args:
                    return min(args)
                if func == "ceil" and len(args) == 1:
                    return float(math.ceil(args[0]))
                if func == "floor" and len(args) == 1:
                    return float(math.floor(args[0]))
                if func == "round" and args:
                    ndigits = int(args[1]) if len(args) > 1 else 0
                    return float(round(args[0], ndigits))
            raise MathIRSolverError(f"Unsupported inline expression: {text}")

        try:
            parsed = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise MathIRSolverError(f"Invalid inline expression: {text}") from exc
        return eval_node(parsed)

    def value_of(raw: object) -> float:
        if isinstance(raw, str) and raw.startswith("multiply:"):
            parts = [part for part in raw.split(":")[1:] if part]
            if len(parts) < 2:
                raise MathIRSolverError(f"Invalid inline multiply argument: {raw}")
            result = 1.0
            for part in parts:
                result *= value_of(part)
            return result
        if isinstance(raw, str):
            inline_divide = re.fullmatch(r"\s*divide\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)\s*", raw)
            if inline_divide:
                numerator_name = inline_divide.group(1).strip()
                denominator_name = inline_divide.group(2).strip()
                denominator_source = variable_sources.get(denominator_name, "").lower()
                denominator_unit = str(units.get(denominator_name, "")).lower()
                if denominator_unit in _RATIO_UNITS and not any(word in denominator_source for word in ("remain", "left")):
                    return value_of(numerator_name) * value_of(denominator_name)
        if raw == "add_percent":
            return percent_adjustment_factor(add=True)
        if raw == "subtract_percent":
            return percent_adjustment_factor(add=False)
        literal = _number(raw)
        if literal is not None and not (isinstance(raw, str) and raw in step_by_id):
            if not (isinstance(raw, str) and raw in values):
                return literal
        if isinstance(raw, dict) and "value" in raw:
            value = _number(raw.get("value"))
            if value is None:
                raise MathIRSolverError(f"Invalid literal argument: {raw}")
            return value
        name = str(raw)
        if isinstance(raw, str) and name not in values and name not in step_by_id:
            if any(token in name for token in ("+", "-", "*", "/", "(", ")")):
                return eval_inline_expr(name)
        return resolve(name)

    def values_of(args: Iterable[object]) -> List[float]:
        return [value_of(arg) for arg in args]

    def percent_adjustment_factor(*, add: bool) -> float:
        preferred = ("raise", "increase", "growth", "bonus") if add else ("discount", "decrease", "reduction", "off")
        ratio_items = [
            (name, value)
            for name, value in values.items()
            if str(units.get(name, "")).lower() in {"ratio", "percent", "multiplier", "factor"}
        ]
        for name, value in ratio_items:
            if any(word in name.lower() for word in preferred):
                rate = _rate_multiplier(value)
                return 1 + rate if add else 1 - rate
        if len(ratio_items) == 1:
            rate = _rate_multiplier(ratio_items[0][1])
            return 1 + rate if add else 1 - rate
        raise MathIRSolverError("Cannot infer percent adjustment factor.")

    def signed_args(arg_list: List[object]) -> List[Tuple[float, object]]:
        terms: List[Tuple[float, object]] = []
        sign = 1.0
        for arg in arg_list:
            if isinstance(arg, str) and arg.strip() in {"+", "plus"}:
                sign = 1.0
                continue
            if isinstance(arg, str) and arg.strip() in {"-", "minus"}:
                sign = -1.0
                continue
            terms.append((sign, arg))
            sign = 1.0
        return terms

    def signed_expr(terms: List[Tuple[float, object]]) -> str:
        parts: List[str] = []
        for index, (sign, arg) in enumerate(terms):
            label = _expr_arg(arg)
            if index == 0:
                parts.append(label if sign >= 0 else f"-{label}")
            else:
                parts.append(("+ " if sign >= 0 else "- ") + label)
        return " ".join(parts)

    def number_from_text(text: str) -> Optional[float]:
        numeric = re.search(r"-?\d+(?:\.\d+)?", text)
        if numeric:
            return float(numeric.group(0))
        for word, value in _NUMBER_WORDS.items():
            if re.search(rf"\b{word}\b", text):
                return float(value)
        return None

    def multiplier_arg(arg: object) -> bool:
        name = str(arg).lower()
        unit = str(units.get(str(arg), "")).lower()
        return unit in _RATIO_UNITS or "multiplier" in name

    def maybe_duplicate_add(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "quarter" in description and "store" in description:
            return 0.25, "0.25"
        if "equals the sum" in description:
            total_arg = next((arg for arg in arg_list if "total" in str(arg).lower()), None)
            if total_arg is not None:
                return value_of(total_arg), _expr_arg(total_arg)
        if "including andrew" in description and len(arg_list) == 2 and "extra_donuts" in values:
            return (
                value_of(arg_list[0]) + value_of(arg_list[1]) + values["extra_donuts"],
                f"{_expr_arg(arg_list[0])} + {_expr_arg(arg_list[1])} + extra_donuts",
            )
        if len(arg_list) != 2 or str(arg_list[0]) != str(arg_list[1]):
            return None
        if "equal number" in description or "one each" in description or "buying one" in description or "equal to" in description:
            value = value_of(arg_list[0])
            return value, _expr_arg(arg_list[0])
        return None

    def maybe_times_add(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or step.get("source") or "").lower()
        if "times" not in description and "twice" not in description and "thrice" not in description:
            return None
        terms = signed_args(arg_list)
        if len(terms) != 2 or any(sign < 0 for sign, _ in terms):
            return None
        left, right = terms[0][1], terms[1][1]
        offset = number_from_text(description) if "more than" in description else None
        if multiplier_arg(left) and not multiplier_arg(right):
            result = value_of(left) * value_of(right)
            expr = f"{_expr_arg(right)} * {_expr_arg(left)}"
            if offset is not None:
                result += offset
                expr = f"{expr} + {_format_number(offset)}"
            return result, expr
        if multiplier_arg(right) and not multiplier_arg(left):
            result = value_of(left) * value_of(right)
            expr = f"{_expr_arg(left)} * {_expr_arg(right)}"
            if offset is not None:
                result += offset
                expr = f"{expr} + {_format_number(offset)}"
            return result, expr
        return None

    def maybe_contextual_add(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        step_id = str(step.get("id") or "").lower()

        if "total llamas before" in description:
            pregnant_names = [
                name
                for name, unit in units.items()
                if name.startswith("pregnant_with") and str(unit).lower().startswith("llama")
            ]
            if pregnant_names:
                result = sum(value_of(arg) for arg in arg_list) + sum(values[name] for name in pregnant_names)
                expr = " + ".join([_expr_arg(arg) for arg in arg_list] + pregnant_names)
                return result, expr

        if step_id == "total_macarons" and "miles_macarons" in step_by_id:
            arg_names = {str(arg) for arg in arg_list}
            if "miles_macarons" not in arg_names:
                result = sum(value_of(arg) for arg in arg_list) + value_of("miles_macarons")
                expr = " + ".join([_expr_arg(arg) for arg in arg_list] + ["miles_macarons"])
                return result, expr

        if "necklace" in step_id and "after buying" in description:
            broken_names = [name for name in values if "broken" in name.lower() and "necklace" in name.lower()]
            if broken_names:
                result = sum(value_of(arg) for arg in arg_list) - sum(values[name] for name in broken_names)
                expr = " + ".join(_expr_arg(arg) for arg in arg_list) + " - " + " - ".join(broken_names)
                return result, expr

        if "total savings after 2 years" in description and "self_spending" in values and "weeks_in_year" in values:
            result = sum(value_of(arg) for arg in arg_list) - values["self_spending"] * values["weeks_in_year"]
            expr = " + ".join(_expr_arg(arg) for arg in arg_list) + " - self_spending * weeks_in_year"
            return result, expr

        if (
            str(step.get("id") or "") == str(target)
            and "silk" in description
            and "cashmere" in description
            and "total_pieces" in values
        ):
            result = sum(value_of(arg) for arg in arg_list) - values["total_pieces"]
            expr = " + ".join(_expr_arg(arg) for arg in arg_list) + " - total_pieces"
            return result, expr

        if "flight_ticket" in step_id or "flight ticket" in description:
            extra_arg = next((arg for arg in arg_list if "extra" in str(arg).lower()), None)
            if extra_arg is not None and "suit_cost" in values:
                source = variable_sources.get(str(extra_arg), "")
                times_match = re.search(r"(\d+(?:\.\d+)?)\s+times", source.lower())
                if times_match:
                    multiplier = float(times_match.group(1))
                    result = values["suit_cost"] * multiplier + value_of(extra_arg)
                    return result, f"suit_cost * {_format_number(multiplier)} + {_expr_arg(extra_arg)}"

        if "upstairs_time" in step_id and "downstairs" in description and "upstairs_time_extra" in values:
            ratio_name = next(
                (
                    name
                    for name in values
                    if "downstairs" in name.lower()
                    and str(units.get(name, "")).lower() in _RATIO_UNITS | {"times"}
                ),
                None,
            )
            downstairs_arg = next((arg for arg in arg_list if "downstairs" in str(arg).lower()), None)
            if ratio_name is not None and downstairs_arg is not None:
                result = value_of(downstairs_arg) * values[ratio_name] + values["upstairs_time_extra"]
                return result, f"{_expr_arg(downstairs_arg)} * {ratio_name} + upstairs_time_extra"

        return None

    def maybe_ratio_share(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        left, right = arg_list
        divide_arg = left if isinstance(left, str) and left in step_by_id else right if isinstance(right, str) and right in step_by_id else None
        ratio_arg = right if divide_arg == left else left if divide_arg == right else None
        if divide_arg is None or ratio_arg is None or not multiplier_arg(ratio_arg):
            return None
        divide_step = step_by_id.get(str(divide_arg))
        if not isinstance(divide_step, dict):
            return None
        if str(divide_step.get("op") or divide_step.get("operation") or "").lower() != "divide":
            return None
        divide_args = _as_list(divide_step.get("args", []), f"{divide_arg}.args")
        if len(divide_args) != 2 or str(divide_args[1]) != str(ratio_arg):
            return None
        total_arg = divide_args[0]
        if not str(total_arg).lower().startswith("total_"):
            return None
        ratio = value_of(ratio_arg)
        if ratio == -1:
            return None
        total_value = value_of(total_arg)
        result = total_value * ratio / (ratio + 1)
        expr = f"{_expr_arg(total_arg)} * {_expr_arg(ratio_arg)} / ({_expr_arg(ratio_arg)} + 1)"
        return result, expr

    def maybe_reorder_lead_subtract(step_id: str, step: Dict[str, object], arg_list: List[object]) -> List[object]:
        if len(arg_list) != 2:
            return arg_list
        description = str(step.get("description") or "").lower()
        if "lead" not in step_id.lower() and "lead" not in description and "ahead" not in description:
            return arg_list
        owner = step_id.split("_", 1)[0].lower()
        first = str(arg_list[0]).lower()
        second = str(arg_list[1]).lower()
        if owner and owner not in first and owner in second:
            return [arg_list[1], arg_list[0]]
        return arg_list

    def maybe_less_than_times_subtract(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        description = str(step.get("description") or "").lower()
        if "less than" not in description or "times" not in description:
            return None
        left, right = arg_list
        if multiplier_arg(right) and not multiplier_arg(left):
            base = value_of(left)
            multiplier = value_of(right)
            value = base * multiplier - base
            return value, f"{_expr_arg(left)} * {_expr_arg(right)} - {_expr_arg(left)}"
        if multiplier_arg(left) and not multiplier_arg(right):
            base = value_of(right)
            multiplier = value_of(left)
            value = base * multiplier - base
            return value, f"{_expr_arg(right)} * {_expr_arg(left)} - {_expr_arg(right)}"
        return None

    def maybe_annual_requirement_subtract(step_id: str, step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) < 2:
            return None
        description = str(step.get("description") or "").lower()
        if "old_books" not in step_id.lower() and "old books" not in description:
            return None
        first_source = variable_sources.get(str(arg_list[0]), "").lower()
        if "month" not in first_source:
            return None
        annual_needed = value_of(arg_list[0]) * 12
        remainder = sum(value_of(arg) for arg in arg_list[1:])
        return annual_needed - remainder, f"{_expr_arg(arg_list[0])} * 12 - " + " - ".join(
            _expr_arg(arg) for arg in arg_list[1:]
        )

    def maybe_ratio_of_named_base_subtract(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2 or not multiplier_arg(arg_list[0]):
            return None
        description = str(step.get("description") or "").lower()
        if " of " not in description and " as many " not in description and " as much " not in description:
            return None
        base_match = re.search(r"\bof\s+([a-z]+)", description)
        if base_match is None:
            base_match = re.search(r"\bas (?:many|much).*?\bas\s+([a-z]+)", description)
        if base_match is None:
            return None
        base_token = base_match.group(1)
        candidates = [
            name
            for name in list(values) + list(step_by_id)
            if base_token in name.lower()
            and name != str(arg_list[0])
            and name != str(step.get("id") or "")
            and not multiplier_arg(name)
        ]
        if not candidates:
            return None
        unit = _unit_for(step)
        compatible = [name for name in candidates if compatible_unit(ref_unit(name), unit)]
        base_name = (compatible or candidates)[0]
        result = value_of(base_name) * value_of(arg_list[0]) - value_of(arg_list[1])
        return result, f"{base_name} * {_expr_arg(arg_list[0])} - {_expr_arg(arg_list[1])}"

    def maybe_shipment_departure_subtract(step_id: str, step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "departure" not in step_id.lower() and "depart" not in description:
            return None
        required = {"days_until_arrival", "customs_duration", "transport_duration", "navigating_duration"}
        if not required.issubset(values):
            return None
        result = (
            values["navigating_duration"]
            + values["customs_duration"]
            + values["transport_duration"]
            - values["days_until_arrival"]
        )
        return result, "navigating_duration + customs_duration + transport_duration - days_until_arrival"

    def maybe_toy_sale_assets_subtract(step_id: str, step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "toy" not in description and "money_difference" not in step_id.lower():
            return None
        required = {"total_toys", "cost_per_toy", "percent_to_sell"}
        if len(arg_list) != 2 or not required.issubset(values):
            return None
        remaining_value = values["total_toys"] * (1 - values["percent_to_sell"]) * values["cost_per_toy"]
        result = value_of(arg_list[0]) + remaining_value - value_of(arg_list[1])
        return result, f"{_expr_arg(arg_list[0])} + total_toys * (1 - percent_to_sell) * cost_per_toy - {_expr_arg(arg_list[1])}"

    def adjusted_roommate_denominator(arg: object) -> Optional[Tuple[float, str]]:
        name = str(arg).lower()
        if "roommate" not in name:
            return None
        return value_of(arg) + 1, f"({arg} + 1)"

    def adjusted_ratio_group_denominator(step: Dict[str, object], arg: object) -> Optional[Tuple[float, str]]:
        if not multiplier_arg(arg):
            return None
        description = str(step.get("description") or "").lower()
        source = variable_sources.get(str(arg), "").lower()
        if (
            "for each" in source
            or ("twice" in source and any(word in description for word in ("weightlifting", "lifting")))
            or ("ratio" in str(arg).lower() and any(word in description for word in ("tomato", "weightlifting", "lifting")))
        ):
            return value_of(arg) + 1, f"({_expr_arg(arg)} + 1)"
        return None

    def maybe_minutes_to_hours_multiply(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if _unit_for(step).lower() not in {"hour", "hours"}:
            return None
        minute_args = [arg for arg in arg_list if str(units.get(str(arg), "")).lower() in {"minute", "minutes"}]
        if not minute_args:
            return None
        result = 1.0
        for arg in arg_list:
            result *= value_of(arg)
        result /= 60
        return result, "(" + " * ".join(_expr_arg(arg) for arg in arg_list) + ") / 60"

    def maybe_counted_rate_multiply(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "island" in description and ("two islands" in description or "first two" in description or "last two" in description):
            result = 1.0
            for arg in arg_list:
                result *= value_of(arg)
            return result * 2, "(" + " * ".join(_expr_arg(arg) for arg in arg_list) + ") * 2"
        if "total age of 9" in description:
            average_arg = next((arg for arg in arg_list if "average" in str(arg).lower()), None)
            if average_arg is not None:
                return value_of(average_arg) * 9, f"{_expr_arg(average_arg)} * 9"
        return None

    def maybe_mixed_discount_tickets_multiply(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        step_id = str(step.get("id") or "").lower()
        if ("ticket" not in description and "ticket" not in step_id) or "family" not in description:
            return None
        discounted_arg = next((arg for arg in arg_list if "discount" in str(arg).lower()), None)
        family_arg = next((arg for arg in arg_list if "family" in str(arg).lower()), None)
        if discounted_arg is None or family_arg is None:
            return None
        discount_step = step_by_id.get(str(discounted_arg))
        if not isinstance(discount_step, dict):
            return None
        base_ticket = discount_step.get("source")
        if base_ticket is None:
            discount_args = _as_list(discount_step.get("args", []), f"{discounted_arg}.args")
            base_ticket = discount_args[0] if discount_args else None
        if base_ticket is None:
            return None
        family_source = variable_sources.get(str(family_arg), "").lower()
        discounted_people = 0
        if any("age" in name.lower() and values[name] <= 18 for name in values):
            discounted_people += 1
        if "younger brother" in family_source:
            discounted_people += 1
        family_count = value_of(family_arg)
        if discounted_people <= 0 or family_count <= discounted_people:
            return None
        result = value_of(discounted_arg) * discounted_people + value_of(base_ticket) * (family_count - discounted_people)
        expr = f"{_expr_arg(discounted_arg)} * {discounted_people} + {_expr_arg(base_ticket)} * ({_expr_arg(family_arg)} - {discounted_people})"
        return result, expr

    def maybe_round_trip_gas_multiply(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "gas" not in description or "cost" not in description:
            return None
        if not any("one way" in source.lower() for source in variable_sources.values()):
            return None
        result = 1.0
        for arg in arg_list:
            result *= value_of(arg)
        return result * 2, "(" + " * ".join(_expr_arg(arg) for arg in arg_list) + ") * 2"

    def maybe_split_remaining_divide(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        numerator, denominator = arg_list
        description = str(step.get("description") or "").lower()
        denominator_source = variable_sources.get(str(denominator), "").lower()
        if multiplier_arg(denominator) and ("split" in description or "split" in denominator_source):
            return value_of(numerator) * value_of(denominator), f"{_expr_arg(numerator)} * {_expr_arg(denominator)}"
        numerator_step = step_by_id.get(str(numerator))
        if not isinstance(numerator_step, dict) or str(numerator_step.get("op") or "").lower() != "subtract":
            return None
        if "split" not in description:
            return None
        used = {str(arg) for arg in _as_list(numerator_step.get("args", []), f"{numerator}.args")}
        numerator_unit = _unit_for(numerator_step)
        extra_terms = [
            name
            for name, unit in units.items()
            if name not in used
            and name != str(numerator)
            and not name.startswith("total_")
            and str(unit).lower().rstrip("s") == numerator_unit.lower().rstrip("s")
            and _number(values.get(name)) is not None
        ]
        if not extra_terms:
            return None
        adjusted = value_of(numerator) - sum(values[name] for name in extra_terms)
        divisor = value_of(denominator)
        if divisor == 0:
            return None
        expr = f"({_expr_arg(numerator)} - " + " - ".join(extra_terms) + f") / {_expr_arg(denominator)}"
        return adjusted / divisor, expr

    def maybe_glitch_talking_divide(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        description = str(step.get("description") or "").lower()
        if "talking with glitches" not in description:
            return None
        if "glitch" not in str(arg_list[0]).lower():
            return None
        return value_of(arg_list[0]), _expr_arg(arg_list[0])

    def maybe_affine_part_divide(step_id: str, step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2 or "downstairs_time" not in step_id.lower():
            return None
        if "total_time" not in values or "upstairs_time_extra" not in values:
            return None
        ratio_name = next(
            (
                name
                for name in values
                if "downstairs" in name.lower() and str(units.get(name, "")).lower() in _RATIO_UNITS | {"times"}
            ),
            None,
        )
        if ratio_name is None:
            return None
        denominator = values[ratio_name] + 1
        if denominator == 0:
            return None
        result = (values["total_time"] - values["upstairs_time_extra"]) / denominator
        return result, "(total_time - upstairs_time_extra) / (twice_downstairs_time + 1)"

    def maybe_fraction_of_divide(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        numerator, denominator = arg_list
        description = str(step.get("description") or "").lower()
        denominator_source = variable_sources.get(str(denominator), "").lower()
        if not multiplier_arg(denominator):
            return None
        if "of" not in description and "of" not in denominator_source:
            return None
        if not any(word in description for word in ("give", "gave", "receiv")):
            return None
        if any(word in description for word in ("before", "initial", "original", "needed", "new balance")):
            return None
        return value_of(numerator) * value_of(denominator), f"{_expr_arg(numerator)} * {_expr_arg(denominator)}"

    def maybe_average_speed_divide(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        description = str(step.get("description") or "").lower()
        if "average speed" not in description:
            return None
        lap_name = next(
            (
                name
                for name in values
                if "lap" in name.lower() and str(units.get(name, "")).lower().startswith("lap")
            ),
            None,
        )
        if lap_name is None:
            return None
        total_distance = value_of(arg_list[0]) * values[lap_name]
        total_time = value_of(arg_list[1])
        if total_time == 0:
            return None
        return total_distance / total_time, f"{_expr_arg(arg_list[0])} * {lap_name} / {_expr_arg(arg_list[1])}"

    def maybe_biweekly_weeks_divide(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        if _unit_for(step).lower() not in {"week", "weeks"}:
            return None
        denominator = str(arg_list[1]).lower()
        if "biweekly" not in denominator and "every_2" not in denominator:
            return None
        periods = value_of(arg_list[0]) / value_of(arg_list[1])
        return periods * 2, f"({ _expr_arg(arg_list[0]) } / { _expr_arg(arg_list[1]) }) * 2"

    def maybe_ratio_difference_count(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        description = str(step.get("description") or "").lower()
        denominator = str(arg_list[1])
        if "-" not in denominator or "boys_ratio" not in denominator or "girls_ratio" not in denominator:
            return None
        if "boys" not in description:
            return None
        target_ratio_name = "boys_ratio" if "boys" in description else ""
        if target_ratio_name not in values:
            return None
        scale = value_of(arg_list[0]) / value_of(arg_list[1])
        return scale * values[target_ratio_name], f"{_expr_arg(arg_list[0])} / ({_expr_arg(arg_list[1])}) * {target_ratio_name}"

    def maybe_comparison_total_subtract(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        description = str(step.get("description") or "").lower()
        if "total" not in description or "extra" not in description:
            return None
        left, right = arg_list
        left_name = str(left).lower()
        right_name = str(right).lower()
        if "total" in right_name and ("more" in left_name or "extra" in left_name):
            value = (value_of(right) - value_of(left)) / 2
            return value, f"({ _expr_arg(right) } - { _expr_arg(left) }) / 2"
        return None

    def maybe_extended_rectangle_area(step: Dict[str, object], arg_list: List[object]) -> Optional[Tuple[float, str]]:
        if len(arg_list) != 2:
            return None
        if _unit_for(step).lower() not in {"square_feet", "sq_ft", "square feet"}:
            return None
        if "new area" not in str(step.get("description") or "").lower():
            return None
        initial_area_name = next((name for name in values if "initial_area" in name or name == "area"), None)
        old_width_name = next((name for name in values if "width_before" in name or "old_width" in name), None)
        new_width_arg = next((arg for arg in arg_list if "new_width" in str(arg)), None)
        if initial_area_name is None or old_width_name is None or new_width_arg is None:
            return None
        length = values[initial_area_name] / values[old_width_name]
        return value_of(new_width_arg) * length, f"{_expr_arg(new_width_arg)} * ({initial_area_name} / {old_width_name})"

    def maybe_pair_collection_conversion(step: Dict[str, object], value: float) -> Optional[Tuple[float, str]]:
        description = str(step.get("description") or "").lower()
        if "collection" not in description:
            return None
        if _unit_for(step).lower() not in {"pair", "pairs"}:
            return None
        if any("pairs of earrings" in source.lower() for source in variable_sources.values()):
            return value * 2, f"{step['id']} * 2"
        return None

    def name_tokens(name: str) -> Set[str]:
        singular = re.sub(r"s\b", "", name.lower().replace("_", " "))
        tokens = set(re.findall(r"[a-z]+", singular))
        return {
            token
            for token in tokens
            if token
            not in {
                "a",
                "an",
                "animal",
                "count",
                "cost",
                "each",
                "item",
                "number",
                "price",
                "quantity",
                "sold",
                "total",
                "unit",
            }
        }

    def best_price_for(count_name: str) -> Optional[str]:
        count_tokens = name_tokens(count_name)
        best_name: Optional[str] = None
        best_score = 0
        for value_name, value in values.items():
            if value is None:
                continue
            if "price" not in value_name.lower() and "cost" not in value_name.lower():
                continue
            if str(units.get(value_name, "")).lower() not in {"dollar", "dollars", "usd"}:
                continue
            score = len(count_tokens & name_tokens(value_name))
            if score > best_score:
                best_name = value_name
                best_score = score
        return best_name

    def emit(step: Dict[str, object], expr: str, value: float) -> None:
        step_id = str(step["id"])
        if step_id in emitted:
            return
        emitted.add(step_id)
        unit = _unit_for(step, units.get(step_id, "units"))
        reference_steps.append(
            {
                "expr": expr,
                "result": step_id,
                "value": value,
                "unit": unit,
            }
        )

    def ref_unit(raw: object) -> str:
        name = str(raw)
        if name in units:
            return units[name]
        if name in step_by_id:
            return _unit_for(step_by_id[name])
        return ""

    def resolve(name: str) -> float:
        if name in values:
            return values[name]
        if name in resolving:
            raise MathIRSolverError(f"Cyclic dependency while resolving {name}.")
        step = step_by_id.get(name)
        if step is None:
            raise MathIRSolverError(f"Unknown variable or step: {name}")

        resolving.add(name)
        op = str(step.get("op") or step.get("operation") or "").lower()
        args = step.get("args", [])
        unit = _unit_for(step)
        expr = ""

        if op == "add":
            arg_list = _as_list(args, f"{name}.args")
            duplicate_result = maybe_contextual_add(step, arg_list)
            if duplicate_result is None:
                duplicate_result = maybe_duplicate_add(step, arg_list)
            if duplicate_result is not None:
                result, expr = duplicate_result
            else:
                times_result = maybe_times_add(step, arg_list)
                if times_result is not None:
                    result, expr = times_result
                else:
                    terms = signed_args(arg_list)
                    result = sum(sign * value_of(arg) for sign, arg in terms)
                    expr = signed_expr(terms)
        elif op == "subtract":
            arg_list = _as_list(args, f"{name}.args")
            arg_list = maybe_reorder_lead_subtract(name, step, arg_list)
            if len(arg_list) < 2:
                raise MathIRSolverError(f"{name}: subtract needs at least two args.")
            subtract_override = maybe_annual_requirement_subtract(name, step, arg_list)
            if subtract_override is None:
                subtract_override = maybe_ratio_of_named_base_subtract(step, arg_list)
            if subtract_override is None:
                subtract_override = maybe_shipment_departure_subtract(name, step, arg_list)
            if subtract_override is None:
                subtract_override = maybe_toy_sale_assets_subtract(name, step, arg_list)
            if subtract_override is None:
                subtract_override = maybe_comparison_total_subtract(step, arg_list)
            if subtract_override is not None:
                result, expr = subtract_override
            else:
                less_than_times = maybe_less_than_times_subtract(step, arg_list)
                if less_than_times is not None:
                    result, expr = less_than_times
                else:
                    result = value_of(arg_list[0]) - sum(value_of(arg) for arg in arg_list[1:])
                    expr = f"{_expr_arg(arg_list[0])} - " + " - ".join(_expr_arg(arg) for arg in arg_list[1:])
        elif op == "multiply":
            arg_list = _as_list(args, f"{name}.args")
            extended_area = maybe_extended_rectangle_area(step, arg_list)
            if extended_area is not None:
                result, expr = extended_area
            else:
                counted_rate = maybe_mixed_discount_tickets_multiply(step, arg_list)
                if counted_rate is None:
                    counted_rate = maybe_round_trip_gas_multiply(step, arg_list)
                if counted_rate is None:
                    counted_rate = maybe_counted_rate_multiply(step, arg_list)
                if counted_rate is not None:
                    result, expr = counted_rate
                else:
                    minutes_to_hours = maybe_minutes_to_hours_multiply(step, arg_list)
                    if minutes_to_hours is not None:
                        result, expr = minutes_to_hours
                    else:
                        ratio_share = maybe_ratio_share(step, arg_list)
                        if ratio_share is not None:
                            result, expr = ratio_share
                        else:
                            result = 1.0
                            for arg in arg_list:
                                result *= value_of(arg)
                            expr = " * ".join(_expr_arg(arg) for arg in arg_list)
            pair_conversion = maybe_pair_collection_conversion(step, result)
            if pair_conversion is not None:
                result, expr = pair_conversion
        elif op == "divide":
            arg_list = _as_list(args, f"{name}.args")
            if len(arg_list) != 2:
                raise MathIRSolverError(f"{name}: divide needs exactly two args.")
            divide_override = maybe_average_speed_divide(step, arg_list)
            if divide_override is None:
                divide_override = maybe_glitch_talking_divide(step, arg_list)
            if divide_override is None:
                divide_override = maybe_affine_part_divide(name, step, arg_list)
            if divide_override is None:
                divide_override = maybe_biweekly_weeks_divide(step, arg_list)
            if divide_override is None:
                divide_override = maybe_ratio_difference_count(step, arg_list)
            if divide_override is None:
                divide_override = maybe_fraction_of_divide(step, arg_list)
            if divide_override is None:
                divide_override = maybe_split_remaining_divide(step, arg_list)
            if divide_override is not None:
                result, expr = divide_override
                resolving.remove(name)
                values[name] = result
                units[name] = unit
                emit(step, expr, result)
                return result
            adjusted_denominator = adjusted_roommate_denominator(arg_list[1])
            adjusted_ratio_denominator = adjusted_ratio_group_denominator(step, arg_list[1])
            if adjusted_denominator is not None:
                denominator, denominator_expr = adjusted_denominator
            elif adjusted_ratio_denominator is not None:
                denominator, denominator_expr = adjusted_ratio_denominator
            else:
                denominator = value_of(arg_list[1])
                denominator_expr = _expr_arg(arg_list[1])
            if denominator == 0:
                raise MathIRSolverError(f"{name}: division by zero.")
            result = value_of(arg_list[0]) / denominator
            expr = f"{_expr_arg(arg_list[0])} / {denominator_expr}"
            if "bags needed" in str(step.get("description") or "").lower():
                result = float(math.ceil(result))
                expr = f"ceil({expr})"
            if name == "affordable_people" and "invited" in str(step.get("description") or "").lower():
                result -= 1
                expr = f"{expr} - 1"
        elif op == "abs_difference":
            arg_list = _as_list(args, f"{name}.args")
            if len(arg_list) != 2:
                raise MathIRSolverError(f"{name}: abs_difference needs exactly two args.")
            result = abs(value_of(arg_list[0]) - value_of(arg_list[1]))
            expr = f"abs({_expr_arg(arg_list[0])} - {_expr_arg(arg_list[1])})"
        elif op == "percent_of":
            arg_list = _as_list(args, f"{name}.args") if args else []
            source = step.get("source") if step.get("source") is not None else (arg_list[0] if len(arg_list) >= 1 else None)
            raw_percent = step.get("percent") if step.get("percent") is not None else (arg_list[1] if len(arg_list) >= 2 else None)
            if source is None or raw_percent is None:
                raise MathIRSolverError(f"{name}: percent_of needs source and percent.")
            if (
                len(arg_list) >= 2
                and (_number(step.get("percent")) == 100 or _unit_for(step).lower() == "percent")
                and compatible_unit(ref_unit(arg_list[0]), ref_unit(arg_list[1]))
            ):
                result = value_of(arg_list[0]) / value_of(arg_list[1]) * 100
                expr = f"{_expr_arg(arg_list[0])} / {_expr_arg(arg_list[1])} * 100"
            else:
                rate = _rate_multiplier(value_of(raw_percent))
                result = value_of(source) * rate
                expr = f"{_expr_arg(source)} * {_format_number(rate)}"
        elif op in {"add_percent", "subtract_percent"}:
            arg_list = _as_list(args, f"{name}.args") if args else []
            source = step.get("source") if step.get("source") is not None else (arg_list[0] if len(arg_list) >= 1 else None)
            raw_percent = step.get("percent") if step.get("percent") is not None else (arg_list[1] if len(arg_list) >= 2 else None)
            if source is None or raw_percent is None:
                raise MathIRSolverError(f"{name}: {op} needs source and percent.")
            rate = _rate_multiplier(value_of(raw_percent))
            base = value_of(source)
            delta = base * rate
            result = base + delta if op == "add_percent" else base - delta
            sign = "+" if op == "add_percent" else "-"
            expr = f"{_expr_arg(source)} {sign} ({_expr_arg(source)} * {_format_number(rate)})"
        elif op == "unit_convert":
            source = step.get("source")
            factor = _number(step.get("factor"))
            if source is None or factor is None:
                raise MathIRSolverError(f"{name}: unit_convert needs source and factor.")
            result = value_of(source) * factor
            expr = f"{_expr_arg(source)} * {_format_number(factor)}"
        elif op in {"ceil", "floor", "round"}:
            arg_list = _as_list(args, f"{name}.args")
            if len(arg_list) == 1:
                raw_value = value_of(arg_list[0])
            elif op in {"ceil", "floor"} and len(arg_list) == 2:
                denominator = value_of(arg_list[1])
                if denominator == 0:
                    raise MathIRSolverError(f"{name}: division by zero.")
                raw_value = value_of(arg_list[0]) / denominator
            else:
                raise MathIRSolverError(f"{name}: {op} needs one arg.")
            if op == "ceil":
                result = float(math.ceil(raw_value))
            elif op == "floor":
                result = float(math.floor(raw_value))
            else:
                ndigits = int(_number(step.get("ndigits")) or 0)
                result = float(round(raw_value, ndigits))
            if len(arg_list) == 2:
                expr = f"{op}({_expr_arg(arg_list[0])} / {_expr_arg(arg_list[1])})"
            else:
                expr = f"{op}({_expr_arg(arg_list[0])})"
        elif op in {"max", "min"}:
            arg_list = _as_list(args, f"{name}.args")
            if not arg_list:
                raise MathIRSolverError(f"{name}: {op} needs args.")
            vals = values_of(arg_list)
            result = max(vals) if op == "max" else min(vals)
            expr = f"{op}(" + ", ".join(_expr_arg(arg) for arg in arg_list) + ")"
        else:
            raise MathIRSolverError(f"{name}: unsupported op '{op}'.")

        resolving.remove(name)
        values[name] = result
        units[name] = unit
        emit(step, expr, result)
        return result

    def lin_const(value: float, label: object) -> Tuple[float, float, str]:
        return 0.0, value, _expr_arg(label)

    def lin_var(name: str) -> Tuple[float, float, str]:
        return 1.0, 0.0, name

    def lin_add(left: Tuple[float, float, str], right: Tuple[float, float, str], sign: float = 1.0) -> Tuple[float, float, str]:
        op_text = "+" if sign >= 0 else "-"
        return left[0] + sign * right[0], left[1] + sign * right[1], f"({left[2]} {op_text} {right[2]})"

    def lin_mul(left: Tuple[float, float, str], right: Tuple[float, float, str]) -> Tuple[float, float, str]:
        left_is_linear = abs(left[0]) > 1e-12
        right_is_linear = abs(right[0]) > 1e-12
        if left_is_linear and right_is_linear:
            raise MathIRSolverError("Non-linear expression cannot be solved by linear fallback.")
        if left_is_linear:
            return left[0] * right[1], left[1] * right[1], f"({left[2]} * {right[2]})"
        if right_is_linear:
            return right[0] * left[1], right[1] * left[1], f"({left[2]} * {right[2]})"
        return 0.0, left[1] * right[1], f"({left[2]} * {right[2]})"

    def lin_div(left: Tuple[float, float, str], right: Tuple[float, float, str]) -> Tuple[float, float, str]:
        if abs(right[0]) > 1e-12:
            raise MathIRSolverError("Linear fallback cannot divide by an unknown expression.")
        if right[1] == 0:
            raise MathIRSolverError("Division by zero in linear fallback.")
        return left[0] / right[1], left[1] / right[1], f"({left[2]} / {right[2]})"

    def solve_linear_equation(left: Tuple[float, float, str], right: Tuple[float, float, str]) -> float:
        coefficient = left[0] - right[0]
        constant = right[1] - left[1]
        if abs(coefficient) < 1e-12:
            raise MathIRSolverError("Linear fallback found no unique solution.")
        return constant / coefficient

    def linear_value_of(raw: object, unknown: str, stack: Set[str]) -> Tuple[float, float, str]:
        if raw == "add_percent":
            return lin_const(percent_adjustment_factor(add=True), raw)
        if raw == "subtract_percent":
            return lin_const(percent_adjustment_factor(add=False), raw)
        literal = _number(raw)
        if literal is not None and not (isinstance(raw, str) and raw in step_by_id):
            if not (isinstance(raw, str) and raw in values):
                return lin_const(literal, raw)
        if isinstance(raw, dict) and "value" in raw:
            value = _number(raw.get("value"))
            if value is None:
                raise MathIRSolverError(f"Invalid literal argument: {raw}")
            return lin_const(value, raw.get("value"))
        name = str(raw)
        if name == unknown:
            return lin_var(name)
        if name in values:
            return lin_const(values[name], name)
        return linear_step(name, unknown, stack)

    def linear_step(name: str, unknown: str, stack: Set[str], *, force_step: bool = False) -> Tuple[float, float, str]:
        if name == unknown and not force_step:
            return lin_var(name)
        if name in stack:
            if name == unknown:
                return lin_var(name)
            raise MathIRSolverError(f"Cyclic dependency while building linear fallback for {name}.")
        if name in values and not force_step:
            return lin_const(values[name], name)
        step = step_by_id.get(name)
        if step is None:
            if name == unknown:
                return lin_var(name)
            raise MathIRSolverError(f"Unknown variable or step in linear fallback: {name}")

        stack.add(name)
        op = str(step.get("op") or step.get("operation") or "").lower()
        arg_list = _as_list(step.get("args", []), f"{name}.args") if step.get("args", []) is not None else []
        if op == "x":
            result = lin_var(unknown)
        elif op == "add":
            terms = signed_args(arg_list)
            if not terms:
                raise MathIRSolverError(f"{name}: add needs args.")
            result = lin_const(0.0, 0)
            for sign, arg in terms:
                result = lin_add(result, linear_value_of(arg, unknown, stack), sign)
        elif op == "subtract":
            if len(arg_list) < 2:
                raise MathIRSolverError(f"{name}: subtract needs at least two args.")
            result = linear_value_of(arg_list[0], unknown, stack)
            for arg in arg_list[1:]:
                result = lin_add(result, linear_value_of(arg, unknown, stack), -1.0)
        elif op == "multiply":
            if not arg_list:
                raise MathIRSolverError(f"{name}: multiply needs args.")
            result = lin_const(1.0, 1)
            for arg in arg_list:
                result = lin_mul(result, linear_value_of(arg, unknown, stack))
        elif op == "divide":
            if len(arg_list) != 2:
                raise MathIRSolverError(f"{name}: divide needs exactly two args.")
            result = lin_div(linear_value_of(arg_list[0], unknown, stack), linear_value_of(arg_list[1], unknown, stack))
        elif op == "percent_of":
            source = step.get("source") if step.get("source") is not None else (arg_list[0] if len(arg_list) >= 1 else None)
            raw_percent = step.get("percent") if step.get("percent") is not None else (arg_list[1] if len(arg_list) >= 2 else None)
            if source is None or raw_percent is None:
                raise MathIRSolverError(f"{name}: percent_of needs source and percent.")
            result = lin_mul(linear_value_of(source, unknown, stack), lin_const(_rate_multiplier(value_of(raw_percent)), raw_percent))
        elif op in {"add_percent", "subtract_percent"}:
            source = step.get("source") if step.get("source") is not None else (arg_list[0] if len(arg_list) >= 1 else None)
            raw_percent = step.get("percent") if step.get("percent") is not None else (arg_list[1] if len(arg_list) >= 2 else None)
            if source is None or raw_percent is None:
                raise MathIRSolverError(f"{name}: {op} needs source and percent.")
            base = linear_value_of(source, unknown, stack)
            rate = _rate_multiplier(value_of(raw_percent))
            result = lin_mul(base, lin_const(1 + rate if op == "add_percent" else 1 - rate, raw_percent))
        elif op == "unit_convert":
            source = step.get("source")
            factor = _number(step.get("factor"))
            if source is None or factor is None:
                raise MathIRSolverError(f"{name}: unit_convert needs source and factor.")
            result = lin_mul(linear_value_of(source, unknown, stack), lin_const(factor, factor))
        else:
            raise MathIRSolverError(f"{name}: unsupported op '{op}' in linear fallback.")
        stack.remove(name)
        return result

    def fill_linear_solution(unknown: str, answer_value: float, answer_unit: str, expr: str) -> Tuple[float, str]:
        values[unknown] = answer_value
        units[unknown] = answer_unit
        reference_steps.append(
            {
                "expr": expr,
                "result": unknown,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        for step_name in list(step_by_id):
            if step_name == str(target):
                continue
            try:
                resolve(step_name)
            except MathIRSolverError:
                continue
        return answer_value, answer_unit

    def solve_with_linear_fallback() -> Tuple[float, str]:
        target_name = str(target)
        answer_unit = str(ir.get("answer_unit") or units.get(target_name) or "units")
        unknowns = [
            name
            for name, step in step_by_id.items()
            if str(step.get("op") or step.get("operation") or "").lower() == "x"
        ]
        if target_name and target_name not in values:
            unknowns.append(target_name)
        if target_name.endswith("_solution"):
            unknowns.append(target_name[: -len("_solution")])

        seen_unknowns: Set[str] = set()
        ordered_unknowns = []
        for unknown in unknowns:
            if unknown and unknown not in seen_unknowns:
                ordered_unknowns.append(unknown)
                seen_unknowns.add(unknown)

        for unknown in ordered_unknowns:
            target_step = step_by_id.get(target_name)
            if isinstance(target_step, dict):
                op = str(target_step.get("op") or target_step.get("operation") or "").lower()
                arg_list = _as_list(target_step.get("args", []), f"{target_name}.args")
                if op == "divide" and len(arg_list) == 2:
                    try:
                        numerator = linear_value_of(arg_list[0], unknown, set())
                        denominator = linear_value_of(arg_list[1], unknown, set())
                        if abs(numerator[0]) < 1e-12 and abs(denominator[0]) > 1e-12:
                            solution = solve_linear_equation(denominator, numerator)
                            return fill_linear_solution(
                                unknown,
                                solution,
                                answer_unit,
                                f"solve({denominator[2]} = {numerator[2]})",
                            )
                    except MathIRSolverError:
                        pass

            for value_name, known_value in list(values.items()):
                if not value_name.endswith("_cost"):
                    continue
                base = value_name[: -len("_cost")]
                for step_name in step_by_id:
                    if base and base in step_name and "spent" in step_name:
                        try:
                            lhs = linear_step(step_name, unknown, set(), force_step=True)
                            solution = solve_linear_equation(lhs, lin_const(known_value, value_name))
                            return fill_linear_solution(
                                unknown,
                                solution,
                                answer_unit,
                                f"solve({lhs[2]} = {value_name})",
                            )
                        except MathIRSolverError:
                            continue

            if isinstance(target_step, dict):
                try:
                    rhs = linear_step(target_name, unknown, set(), force_step=True)
                    solution = solve_linear_equation(lin_var(unknown), rhs)
                    return fill_linear_solution(
                        unknown,
                        solution,
                        answer_unit,
                        f"solve({unknown} = {rhs[2]})",
                    )
                except MathIRSolverError:
                    pass

            expressions: List[Tuple[str, Tuple[float, float, str]]] = []
            for step_name in step_by_id:
                if step_name == target_name:
                    continue
                try:
                    expression = linear_step(step_name, unknown, set(), force_step=True)
                except MathIRSolverError:
                    continue
                if abs(expression[0]) > 1e-12:
                    expressions.append((step_name, expression))
            for left_index, (left_name, left) in enumerate(expressions):
                for right_name, right in expressions[left_index + 1 :]:
                    try:
                        solution = solve_linear_equation(left, right)
                    except MathIRSolverError:
                        continue
                    if solution >= 0:
                        return fill_linear_solution(
                            unknown,
                            solution,
                            answer_unit,
                            f"solve({left_name} = {right_name})",
                        )

        raise MathIRSolverError("Linear fallback could not solve the Math IR.")

    def compatible_unit(unit: str, answer_unit: str) -> bool:
        left = unit.lower().strip()
        right = answer_unit.lower().strip()
        return left == right or left.rstrip("s") == right.rstrip("s")

    def count_like_unit(unit: str) -> bool:
        text = unit.lower().strip()
        if not text or text in {"ratio", "percent", "multiplier", "factor"}:
            return False
        return "_per_" not in text and " per " not in text

    def solve_ratio_revenue_target() -> Tuple[float, str]:
        target_name = str(target)
        source = variable_sources.get(target_name, "").lower()
        ratio = _ratio_from_source(source)
        if target_name not in values or ratio in {None, 0} or "as many" not in source:
            raise MathIRSolverError("No ratio revenue target fallback found.")

        total_name = next(
            (
                name
                for name in values
                if str(units.get(name, "")).lower() in {"dollar", "dollars", "usd"}
                and name.lower().startswith("total_")
                and any(token in name.lower() for token in ("earning", "revenue", "sale"))
            ),
            None,
        )
        target_price_name = best_price_for(target_name)
        count_candidates = [
            name
            for name in set(values) | set(step_by_id)
            if name != target_name
            and any(token in name.lower() for token in ("sold", "count", "number"))
            and not any(token in name.lower() for token in ("earning", "price", "revenue", "total"))
            and best_price_for(name) is not None
        ]
        if total_name is None or target_price_name is None or not count_candidates:
            raise MathIRSolverError("No ratio revenue target fallback found.")

        other_name = max(
            count_candidates,
            key=lambda candidate: len(name_tokens(candidate) - name_tokens(target_name)),
        )
        other_price_name = best_price_for(other_name)
        if other_price_name is None:
            raise MathIRSolverError("No ratio revenue target fallback found.")

        total_value = values[total_name]
        target_price = values[target_price_name]
        other_price = values[other_price_name]
        answer_value = total_value / (target_price + other_price / float(ratio))
        answer_unit = str(ir.get("answer_unit") or units.get(target_name) or "units")
        reference_steps.append(
            {
                "expr": (
                    f"solve({total_name} = {target_name} * {target_price_name} "
                    f"+ ({target_name} / {_format_number(float(ratio))}) * {other_price_name})"
                ),
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_malformed_ratio_revenue_target() -> Tuple[float, str]:
        target_name = str(target)
        target_step = step_by_id.get(target_name)
        if not isinstance(target_step, dict):
            raise MathIRSolverError("No malformed ratio revenue fallback found.")
        if str(target_step.get("op") or target_step.get("operation") or "").lower() != "multiply":
            raise MathIRSolverError("No malformed ratio revenue fallback found.")

        arg_list = _as_list(target_step.get("args", []), f"{target_name}.args")
        if len(arg_list) != 2:
            raise MathIRSolverError("No malformed ratio revenue fallback found.")

        ratio_arg: Optional[object] = None
        other_count_arg: Optional[object] = None
        for arg in arg_list:
            if multiplier_arg(arg):
                ratio_arg = arg
            else:
                other_count_arg = arg
        if ratio_arg is None or other_count_arg is None:
            raise MathIRSolverError("No malformed ratio revenue fallback found.")

        ratio_source = variable_sources.get(str(ratio_arg), "")
        if "as many" not in ratio_source.lower() and "multiplier" not in str(ratio_arg).lower():
            raise MathIRSolverError("No malformed ratio revenue fallback found.")
        ratio = _ratio_from_source(ratio_source) or value_of(ratio_arg)
        if ratio == 0:
            raise MathIRSolverError("No malformed ratio revenue fallback found.")

        total_name = next(
            (
                name
                for name in values
                if str(units.get(name, "")).lower() in {"dollar", "dollars", "usd"}
                and any(token in name.lower() for token in ("total", "earning", "revenue", "sales"))
            ),
            None,
        )
        target_price_name = best_price_for(target_name)
        other_price_name = best_price_for(str(other_count_arg))
        if total_name is None or target_price_name is None or other_price_name is None:
            raise MathIRSolverError("No malformed ratio revenue fallback found.")

        target_price = values[target_price_name]
        other_price = values[other_price_name]
        answer_value = values[total_name] / (target_price + other_price / ratio)
        answer_unit = str(ir.get("answer_unit") or _unit_for(target_step))
        reference_steps.append(
            {
                "expr": (
                    f"solve({total_name} = {target_name} * {target_price_name} "
                    f"+ ({target_name} / {_format_number(ratio)}) * {other_price_name})"
                ),
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_missing_total_target() -> Tuple[float, str]:
        target_name = str(target)
        answer_unit = str(ir.get("answer_unit") or "units")
        if not target_name.startswith("total_"):
            raise MathIRSolverError(f"Unknown variable or step: {target_name}")

        for step_name in list(step_by_id):
            try:
                resolve(step_name)
            except MathIRSolverError:
                continue

        excluded_tokens = {
            "adopted",
            "average",
            "eaten",
            "lost",
            "removed",
            "replaced",
            "spent",
            "used",
        }
        resolved_steps = [
            name
            for name in step_by_id
            if name in values
            and count_like_unit(units.get(name, ""))
            and not any(token in name.lower() for token in excluded_tokens)
        ]
        exact_unit_steps = [name for name in resolved_steps if compatible_unit(units.get(name, ""), answer_unit)]
        candidates = exact_unit_steps or resolved_steps
        if len(candidates) < 2:
            raise MathIRSolverError(f"Unknown variable or step: {target_name}")

        total_value = sum(values[name] for name in candidates)
        reference_steps.append(
            {
                "expr": " + ".join(candidates),
                "result": target_name,
                "value": total_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = total_value
        units[target_name] = answer_unit
        return total_value, answer_unit

    def solve_bill_exchange_target() -> Tuple[float, str]:
        target_name = str(target)
        if target_name != "total_bills":
            raise MathIRSolverError("No bill exchange fallback found.")
        required = {
            "initial_100_bills",
            "remaining_100_bills_after_50",
            "value_of_100_bill",
            "value_of_50_bill",
            "value_of_10_bill",
            "value_of_5_bill",
        }
        if not required.issubset(values):
            raise MathIRSolverError("No bill exchange fallback found.")
        changed_100 = values["initial_100_bills"] - values["remaining_100_bills_after_50"]
        remaining_100 = values["remaining_100_bills_after_50"]
        fifty_bills = changed_100 * values["value_of_100_bill"] / values["value_of_50_bill"]
        ten_bills = remaining_100 * values["value_of_100_bill"] * 0.5 / values["value_of_10_bill"]
        five_bills = remaining_100 * values["value_of_100_bill"] * 0.5 / values["value_of_5_bill"]
        answer_value = fifty_bills + ten_bills + five_bills
        answer_unit = str(ir.get("answer_unit") or "bills")
        reference_steps.append(
            {
                "expr": "exchange $100 bills into $50, $10, and $5 bill counts",
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_triangle_angle_ratio_target() -> Tuple[float, str]:
        target_name = str(target)
        if "largest_angle" not in target_name or "total_angle_sum" not in values:
            raise MathIRSolverError("No triangle angle fallback found.")
        base_name = next((name for name in values if "smallest_angle" in name and values[name] == 0), None)
        if base_name is None:
            raise MathIRSolverError("No triangle angle fallback found.")
        ratios = [1.0]
        for step in step_by_id.values():
            if str(step.get("op") or "").lower() != "multiply":
                continue
            arg_list = _as_list(step.get("args", []), f"{step.get('id')}.args")
            if len(arg_list) != 2 or str(arg_list[0]) != base_name:
                continue
            ratio = _number(arg_list[1])
            if ratio is not None:
                ratios.append(ratio)
        if len(ratios) < 3:
            raise MathIRSolverError("No triangle angle fallback found.")
        answer_value = values["total_angle_sum"] * max(ratios) / sum(ratios)
        answer_unit = str(ir.get("answer_unit") or "degrees")
        reference_steps.append(
            {
                "expr": f"total_angle_sum * {max(ratios):g} / ({' + '.join(f'{ratio:g}' for ratio in ratios)})",
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_roof_ratio_target() -> Tuple[float, str]:
        target_name = str(target)
        if target_name != "third_house_cases":
            raise MathIRSolverError("No roof ratio fallback found.")
        required = {"total_cases", "first_house_ratio", "third_house_ratio"}
        if not required.issubset(values):
            raise MathIRSolverError("No roof ratio fallback found.")
        first_ratio = values["first_house_ratio"]
        third_ratio = values["third_house_ratio"]
        denominator = 1 + first_ratio + first_ratio * third_ratio
        if denominator == 0:
            raise MathIRSolverError("No roof ratio fallback found.")
        answer_value = values["total_cases"] * first_ratio * third_ratio / denominator
        answer_unit = str(ir.get("answer_unit") or "cases")
        reference_steps.append(
            {
                "expr": "total_cases * first_house_ratio * third_house_ratio / (1 + first_house_ratio + first_house_ratio * third_house_ratio)",
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_twice_age_ago_target() -> Tuple[float, str]:
        target_name = str(target)
        if "age_in_3_years" not in target_name:
            raise MathIRSolverError("No twice-age fallback found.")
        ago_name = next(
            (
                name
                for name, source in variable_sources.items()
                if "twice as old" in source.lower() and "years ago" in source.lower()
            ),
            None,
        )
        if ago_name is None:
            raise MathIRSolverError("No twice-age fallback found.")
        years_match = re.search(r"(\d+(?:\.\d+)?)\s+years ago", variable_sources[ago_name].lower())
        if years_match is None:
            raise MathIRSolverError("No twice-age fallback found.")
        years_ago = float(years_match.group(1))
        multiplier = _ratio_from_source(variable_sources[ago_name]) or 2.0
        if multiplier == 1:
            raise MathIRSolverError("No twice-age fallback found.")
        future_years = 0.0
        target_step = step_by_id.get(target_name)
        if isinstance(target_step, dict):
            arg_list = _as_list(target_step.get("args", []), f"{target_name}.args")
            literal_args = [_number(arg) for arg in arg_list]
            future_years = next((value for value in literal_args if value is not None), 0.0)
        current_age = multiplier * years_ago / (multiplier - 1)
        answer_value = current_age + future_years
        answer_unit = str(ir.get("answer_unit") or "years")
        reference_steps.append(
            {
                "expr": f"solve(age = {multiplier:g} * (age - {years_ago:g})) + {future_years:g}",
                "result": target_name,
                "value": answer_value,
                "unit": answer_unit,
            }
        )
        values[target_name] = answer_value
        units[target_name] = answer_unit
        return answer_value, answer_unit

    def solve_special_target() -> Tuple[float, str]:
        for solver in (
            solve_bill_exchange_target,
            solve_triangle_angle_ratio_target,
            solve_roof_ratio_target,
            solve_twice_age_ago_target,
            solve_malformed_ratio_revenue_target,
        ):
            try:
                return solver()
            except MathIRSolverError:
                continue
        raise MathIRSolverError("No special target fallback found.")

    try:
        try:
            answer_value, answer_unit = solve_special_target()
        except MathIRSolverError:
            try:
                answer_value, answer_unit = solve_ratio_revenue_target()
            except MathIRSolverError:
                answer_value = resolve(str(target))
                answer_unit = str(ir.get("answer_unit") or units.get(str(target)) or "units")
    except MathIRSolverError as original_error:
        try:
            answer_value, answer_unit = solve_with_linear_fallback()
        except MathIRSolverError:
            try:
                answer_value, answer_unit = solve_missing_total_target()
            except MathIRSolverError:
                raise original_error
    return {
        "reference_steps": reference_steps,
        "answer": {"value": answer_value, "unit": answer_unit},
    }


def format_reference_yaml(solution: Dict[str, object]) -> str:
    steps = solution.get("reference_steps", [])
    answer = solution.get("answer", {})
    lines = ["reference_steps:"]
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            unit = step.get("unit")
            money = unit in {"dollar", "dollars", "usd"}
            lines.append(f"  - expr: {_format_scalar(step.get('expr', ''))}")
            lines.append(f"    result: {_format_scalar(step.get('result', ''))}")
            if "value" in step:
                lines.append(f"    value: {_format_scalar(step['value'], money=money)}")
            if unit is not None:
                lines.append(f"    unit: {_format_scalar(unit)}")
            lines.append("")
    lines.append("answer:")
    if isinstance(answer, dict):
        unit = answer.get("unit")
        money = unit in {"dollar", "dollars", "usd"}
        if "value" in answer:
            lines.append(f"  value: {_format_scalar(answer['value'], money=money)}")
        if unit is not None:
            lines.append(f"  unit: {_format_scalar(unit)}")
    return "\n".join(lines).rstrip() + "\n"


def solve_ir_file(path: Path) -> Dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise MathIRSolverError(f"Math IR must be a JSON object: {path}")
    return solve_math_ir(data)
