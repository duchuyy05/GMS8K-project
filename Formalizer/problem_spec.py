from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

from graph_model import Edge, Node, normalize_text, parse_number


ProblemSpec = Dict[str, Dict[str, object]]


MONEY_UNITS = {
    "$": "dollars",
    "dollar": "dollars",
    "dollars": "dollars",
    "usd": "dollars",
}

TIME_UNITS = {"day", "days", "week", "weeks", "month", "months", "year", "years"}
PERIOD_WORDS = ("morning", "afternoon", "evening", "night")
LENGTH_UNITS = {
    "inch": "inches",
    "inches": "inches",
    "in": "inches",
    "foot": "feet",
    "feet": "feet",
    "ft": "feet",
}
NUMBER_PATTERN = (
    r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand"
)


def _slug(raw: object, fallback: str = "value") -> str:
    text = normalize_text(raw or fallback).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return slug or fallback


def _number(raw: object) -> Optional[float]:
    if isinstance(raw, (int, float)):
        return float(raw)
    return parse_number(raw)


def _money_unit(raw: object) -> str:
    return MONEY_UNITS.get(normalize_text(raw or "").lower(), "dollars")


def _pluralize(unit: object, amount: Optional[float]) -> str:
    text = normalize_text(unit or "").lower()
    if not text:
        return "units"
    if amount == 1:
        return text[:-1] if text.endswith("s") else text
    if text.endswith("s"):
        return text
    if text.endswith("y") and len(text) > 1 and text[-2] not in "aeiou":
        return f"{text[:-1]}ies"
    return f"{text}s"


def _dedupe_key(base: str, used: Iterable[str]) -> str:
    used_set = set(used)
    if base not in used_set:
        return base
    index = 2
    while f"{base}_{index}" in used_set:
        index += 1
    return f"{base}_{index}"


def _edge_node_props(edge: Edge, node: Optional[Node]) -> Dict[str, object]:
    props: Dict[str, object] = {}
    if node is not None:
        props.update(node.properties)
    props.update(edge.properties)
    return props


def _period_from_props(props: Dict[str, object]) -> Optional[str]:
    period = normalize_text(props.get("period", "")).lower()
    if period:
        return period

    sentence = normalize_text(props.get("sentence", "")).lower()
    for word in PERIOD_WORDS:
        if re.search(rf"\b{word}\b", sentence):
            return word
    return None


def _rate_item(edges: List[Edge]) -> Optional[str]:
    for edge in edges:
        if edge.rel_type == "HAS_RATE":
            item = normalize_text(edge.properties.get("item", ""))
            if item:
                return item
    return None


def _target_value(node: Optional[Node], props: Dict[str, object]) -> str:
    role = normalize_text(props.get("role", "")).lower()
    name = normalize_text(node.name if node is not None else "")
    name_lower = name.lower()
    if role in {"total_spent", "total_cost"} or "money spent" in name_lower:
        return "total_cost"
    if role == "final":
        unit = normalize_text(props.get("unit", "")).lower()
        return f"final_{_slug(unit)}" if unit else "final_value"
    return _slug(name or "target")


def _problem_text(nodes: Dict[str, Node]) -> str:
    for node in nodes.values():
        if node.label == "Problem":
            return normalize_text(node.properties.get("text", ""))
    return ""


def _amount_is_explicit(amount: Optional[float], problem_text: str) -> bool:
    if amount is None:
        return False
    candidates = {_format_problem_number(amount)}
    if amount.is_integer():
        candidates.add(str(int(amount)))
    normalized_problem = normalize_text(problem_text)
    return any(re.search(rf"(?<![\d.]){re.escape(candidate)}(?![\d.])", normalized_problem) for candidate in candidates)


def _format_problem_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _is_quantity_node(node: Optional[Node]) -> bool:
    if node is None:
        return False
    label = normalize_text(node.label).lower()
    class_name = normalize_text(node.properties.get("class_name", "")).lower()
    return label == "quantity" or class_name == "quantity"


def _state_role(node: Optional[Node], props: Dict[str, object]) -> str:
    role = normalize_text(props.get("role", "")).lower()
    if role:
        return role
    name = normalize_text(node.name if node is not None else "").lower()
    if "remaining" in name:
        return "remaining"
    return "intermediate"


def _ensure_quantity_state(
    spec: ProblemSpec,
    node_to_spec_key: Dict[str, str],
    *,
    node_key_value: str,
    node: Optional[Node],
    props: Dict[str, object],
    problem_text: str,
    default_role: str = "intermediate",
) -> str:
    existing = node_to_spec_key.get(node_key_value)
    if existing:
        return existing

    amount = _number(props.get("amount") or props.get("value"))
    unit = _pluralize(props.get("unit"), amount)
    base_name = normalize_text(node.name if node is not None else "")
    base_key = _slug(base_name or unit)
    key = _dedupe_key(base_key, spec)
    attrs: Dict[str, object] = {
        "unit": unit,
        "location": "derived",
        "role": _state_role(node, props) if default_role == "intermediate" else default_role,
        "operation": "state",
        "trusted_value": False,
    }
    if amount is not None and _amount_is_explicit(amount, problem_text):
        attrs["value"] = amount
        attrs["trusted_value"] = True
    spec[key] = attrs
    node_to_spec_key[node_key_value] = key
    return key


def _quantity_keys_by_unit(spec: ProblemSpec) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for key, attrs in spec.items():
        if key == "target":
            continue
        unit = normalize_text(attrs.get("unit", "")).lower()
        if not unit:
            continue
        mapping.setdefault(unit, key)
        if unit.endswith("s"):
            mapping.setdefault(unit[:-1], key)
    return mapping


def _clean_quantity_unit(raw: object) -> str:
    text = normalize_text(raw).lower().strip(" ,.;:!?")
    text = re.sub(r"^(?:of|the|a|an)\s+", "", text)
    text = re.split(
        r"\s+(?:on|in|at|for|over|per|each|from|to|with|before|after|than|that|who|when|if)\b",
        text,
        maxsplit=1,
    )[0]
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_quantity_pairs(raw: object) -> List[Tuple[float, str]]:
    text = normalize_text(raw)
    pairs: List[Tuple[float, str]] = []
    pair_re = re.compile(
        rf"(?P<amount>\$?\d+(?:,\d{{3}})*(?:\.\d+)?|{NUMBER_PATTERN})\s+"
        rf"(?P<unit>[A-Za-z][A-Za-z -]*?)(?=,|\.|;|\?|$|\s+and\s+|\s+at\s+|\s+on\s+|\s+in\s+|\s+for\s+)",
        flags=re.IGNORECASE,
    )
    for match in pair_re.finditer(text):
        unit = _clean_quantity_unit(match.group("unit"))
        if (
            not unit
            or unit in TIME_UNITS
            or unit in LENGTH_UNITS
            or unit in {"it", "them", "the remaining", "remaining"}
            or unit.startswith("the remaining")
            or "more" in unit
            or "less" in unit
            or "fewer" in unit
        ):
            continue
        amount = _number(match.group("amount"))
        if amount is None:
            continue
        pairs.append((amount, unit))
    return pairs


def _add_value_spec(
    spec: ProblemSpec,
    key_base: str,
    *,
    value: float,
    unit: str,
    role: str = "quantity",
    location: str = "input",
    operation: str = "amount",
) -> str:
    key = _dedupe_key(_slug(key_base), spec)
    spec[key] = {
        "value": value,
        "unit": unit,
        "location": location,
        "role": role,
        "operation": operation,
    }
    return key


def _add_explicit_quantity_specs(spec: ProblemSpec, problem_text: str) -> None:
    unit_to_key = _quantity_keys_by_unit(spec)
    context_re = re.compile(
        rf"\b(?:there\s+(?:are|were|is|was)|has|have|had|contains?|contained|harvested|made|got|read|bought|saved|uses?|needs?|requires?|wants?|started\s+with)\s+"
        rf"(?P<items>[^.?!]+)",
        flags=re.IGNORECASE,
    )
    for match in context_re.finditer(problem_text):
        for amount, unit in _extract_quantity_pairs(match.group("items")):
            unit_key = unit.rstrip("s")
            if unit in unit_to_key or unit_key in unit_to_key:
                continue
            key = _add_value_spec(spec, unit, value=amount, unit=unit, role="quantity", location="input")
            unit_to_key[unit] = key
            unit_to_key[unit_key] = key


def _add_comparison_specs(spec: ProblemSpec, problem_text: str) -> None:
    unit_to_key = _quantity_keys_by_unit(spec)
    patterns = [
        ("more", re.compile(
            rf"\b(?:there\s+are|has|have|had)?\s*(?P<amount>{NUMBER_PATTERN})\s+more\s+"
            rf"(?P<target>[a-zA-Z]+)\s+than\s+(?P<source>[a-zA-Z]+)",
            flags=re.IGNORECASE,
        )),
        ("less", re.compile(
            rf"\b(?:there\s+are|has|have|had)?\s*(?P<amount>{NUMBER_PATTERN})\s+"
            rf"(?:fewer|less)\s+(?P<target>[a-zA-Z]+)\s+than\s+(?P<source>[a-zA-Z]+)",
            flags=re.IGNORECASE,
        )),
    ]
    for relation, pattern in patterns:
        for match in pattern.finditer(problem_text):
            amount = _number(match.group("amount"))
            if amount is None:
                continue
            target_unit = normalize_text(match.group("target")).lower()
            source_unit = normalize_text(match.group("source")).lower()
            target_key = unit_to_key.get(target_unit.rstrip("s")) or unit_to_key.get(target_unit)
            source_key = unit_to_key.get(source_unit.rstrip("s")) or unit_to_key.get(source_unit)
            if not source_key:
                continue
            if not target_key:
                target_key = _dedupe_key(_slug(target_unit), spec)
                spec[target_key] = {
                    "unit": _pluralize(target_unit, None),
                    "location": "derived",
                    "role": "derived_quantity",
                    "operation": "state",
                    "trusted_value": False,
                }
                unit_to_key[target_unit] = target_key
                unit_to_key[target_unit.rstrip("s")] = target_key

            diff_key = _dedupe_key(f"{_slug(target_unit)}_{relation}_than_{_slug(source_unit)}", spec)
            spec[diff_key] = {
                "value": amount,
                "unit": "items",
                "location": "input",
                "role": "comparison",
                "operation": "difference",
                "relation": relation,
                "target": target_key,
                "source": source_key,
            }
            target_attrs = spec[target_key]
            target_attrs["location"] = "derived"
            target_attrs["role"] = "derived_quantity"
            target_attrs["operation"] = "add_difference" if relation == "more" else "subtract_difference"
            target_attrs["source"] = source_key
            target_attrs["difference"] = diff_key
            target_attrs["trusted_value"] = False


def _question_text(problem_text: str) -> str:
    question_match = re.search(r"([^?.!]*\?)(?!.*\?)", problem_text)
    return normalize_text(question_match.group(1) if question_match else problem_text).lower()


def _add_total_target_fallback(spec: ProblemSpec, problem_text: str) -> None:
    if str(spec.get("target", {}).get("operation") or "").lower():
        return
    question = _question_text(problem_text)
    if re.search(r"\b(?:money|salary|pay|cost|price|spent|spend|dollars?)\b", question):
        return
    if not any(word in question for word in ("altogether", "in all", "total")):
        return

    terms: List[str] = []
    for key, attrs in spec.items():
        role = normalize_text(attrs.get("role", "")).lower()
        unit = normalize_text(attrs.get("unit", "")).lower()
        if role not in {"quantity", "derived_quantity"}:
            continue
        if unit and unit.rstrip("s") in question:
            terms.append(key)

    if len(terms) < 2:
        return
    if len(terms) >= 2:
        spec["target"] = {
            "value": "total_items",
            "unit": "items",
            "location": "goal",
            "operation": "sum",
            "terms": terms,
        }


def _add_inventory_remaining_specs(spec: ProblemSpec, problem_text: str) -> None:
    if not re.search(r"\b(?:remain|remaining|left|left over)\b", problem_text, flags=re.IGNORECASE):
        return
    sentences = re.split(r"(?<=[.!?])\s+", normalize_text(problem_text))
    initial_terms: List[str] = []
    subtract_terms: List[str] = []
    add_terms: List[str] = []
    initial_verbs = re.compile(r"\b(?:contains?|contained|has|have|had|harvested|got|made|there\s+(?:are|were|is|was))\b", re.IGNORECASE)
    subtract_verbs = re.compile(r"\b(?:sells?|sold|eats?|ate|uses?|used|loses?|lost|gave|gives|spent|spends)\b", re.IGNORECASE)
    add_verbs = re.compile(r"\b(?:left over from yesterday|left from yesterday)\b", re.IGNORECASE)
    for sentence in sentences:
        pairs = _extract_quantity_pairs(sentence)
        if not pairs:
            continue
        if re.search(r"\d+\s*/\s*\d+|%", sentence):
            continue
        if subtract_verbs.search(sentence):
            for amount, unit in pairs:
                subtract_terms.append(_add_value_spec(spec, f"removed_{unit}", value=amount, unit=unit, role="removed"))
        elif add_verbs.search(sentence) or initial_verbs.search(sentence):
            for amount, unit in pairs:
                add_terms.append(_add_value_spec(spec, f"initial_{unit}", value=amount, unit=unit, role="initial"))
    initial_terms = add_terms
    if initial_terms and subtract_terms:
        spec["target"] = {
            "value": "remaining_items",
            "unit": "items",
            "location": "goal",
            "operation": "inventory_remaining",
            "initial_terms": initial_terms,
            "subtract_terms": subtract_terms,
        }


def _add_cards_each_left_specs(spec: ProblemSpec, problem_text: str) -> None:
    match = re.search(
        rf"\bgave\s+(?P<per>{NUMBER_PATTERN})\s+(?P<unit>[a-zA-Z]+)\s+to\s+each\s+of\s+(?:his|her|their)?\s*"
        rf"(?P<count>{NUMBER_PATTERN})\s+[a-zA-Z]+\s+and\s+had\s+(?P<left>{NUMBER_PATTERN})\s+(?P=unit)\s+left",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    per = _number(match.group("per"))
    count = _number(match.group("count"))
    left = _number(match.group("left"))
    if per is None or count is None or left is None:
        return
    unit = _pluralize(match.group("unit"), per)
    per_key = _add_value_spec(spec, f"{unit}_per_person", value=per, unit=unit, role="rate")
    count_key = _add_value_spec(spec, "people_count", value=count, unit="people", role="count")
    distributed_key = _dedupe_key(f"distributed_{_slug(unit)}", spec)
    spec[distributed_key] = {
        "unit": unit,
        "location": "derived",
        "role": "distributed",
        "operation": "product",
        "factors": [per_key, count_key],
    }
    left_key = _add_value_spec(spec, f"left_{unit}", value=left, unit=unit, role="left")
    spec["target"] = {
        "value": f"initial_{_slug(unit)}",
        "unit": unit,
        "location": "goal",
        "operation": "sum",
        "terms": [distributed_key, left_key],
    }


def _add_batch_time_specs(spec: ProblemSpec, problem_text: str) -> None:
    match = re.search(
        rf"\bmade\s+(?P<batches>{NUMBER_PATTERN})\s+batches\b.*?"
        rf"took\s+(?P<first>{NUMBER_PATTERN})\s+minutes\b.*?\band\s+(?P<second>{NUMBER_PATTERN})\s+minutes\b.*?\bper\s+batch\b",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    batches = _number(match.group("batches"))
    first = _number(match.group("first"))
    second = _number(match.group("second"))
    if batches is None or first is None or second is None:
        return
    batches_key = _add_value_spec(spec, "batches", value=batches, unit="batches", role="count")
    first_key = _add_value_spec(spec, "first_minutes_per_batch", value=first, unit="minutes", role="duration")
    second_key = _add_value_spec(spec, "second_minutes_per_batch", value=second, unit="minutes", role="duration")
    per_batch_key = _dedupe_key("minutes_per_batch", spec)
    spec[per_batch_key] = {
        "unit": "minutes",
        "location": "derived",
        "role": "duration",
        "operation": "sum",
        "terms": [first_key, second_key],
    }
    spec["target"] = {
        "value": "total_minutes",
        "unit": "minutes",
        "location": "goal",
        "operation": "product",
        "factors": [batches_key, per_batch_key],
    }


def _add_each_product_specs(spec: ProblemSpec, problem_text: str) -> None:
    question = _question_text(problem_text)
    if "equally" in normalize_text(problem_text).lower() or re.search(r"\b(?:pay|cost|price|spent|spend)\b", question):
        return
    match = re.search(
        rf"\b(?P<count>{NUMBER_PATTERN})\s+(?P<item>[a-zA-Z]+).*?\beach\s+(?:[a-zA-Z]+\s+)?"
        rf"(?:consists\s+of|has|requires|takes|weighing|weighs)\s+"
        rf"(?P<per>{NUMBER_PATTERN})\s+(?P<unit>[a-zA-Z]+)",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    count = _number(match.group("count"))
    per = _number(match.group("per"))
    if count is None or per is None:
        return
    result_unit = _pluralize(match.group("unit"), count * per)
    if not re.search(rf"\b{re.escape(result_unit.rstrip('s'))}s?\b", question):
        return
    if re.search(rf"\beach\s+{re.escape(result_unit.rstrip('s'))}\s+(?:has|contains|consists|requires|takes)\b", problem_text, flags=re.IGNORECASE):
        return
    count_key = _add_value_spec(spec, f"{match.group('item')}_count", value=count, unit=_pluralize(match.group("item"), count), role="count")
    per_key = _add_value_spec(spec, f"{result_unit}_per_{match.group('item')}", value=per, unit=result_unit, role="rate")
    spec["target"] = {
        "value": f"total_{_slug(result_unit)}",
        "unit": result_unit,
        "location": "goal",
        "operation": "product",
        "factors": [count_key, per_key],
    }


def _add_nested_each_product_specs(spec: ProblemSpec, problem_text: str) -> None:
    match = re.search(
        rf"\b(?:created|made|has|had)\s+(?:a\s+[a-zA-Z]+\s+with\s+)?(?P<outer>{NUMBER_PATTERN})\s+(?P<outer_unit>[a-zA-Z]+).*?"
        rf"\beach\s+[a-zA-Z]+\s+has\s+(?P<middle>{NUMBER_PATTERN})\s+(?P<middle_unit>[a-zA-Z]+).*?"
        rf"\beach\s+[a-zA-Z]+\s+has\s+(?P<inner>{NUMBER_PATTERN})\s+(?P<inner_unit>[a-zA-Z]+)",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    outer = _number(match.group("outer"))
    middle = _number(match.group("middle"))
    inner = _number(match.group("inner"))
    if outer is None or middle is None or inner is None:
        return
    question = _question_text(problem_text)
    result_unit = _pluralize(match.group("inner_unit"), outer * middle * inner)
    if not re.search(rf"\b{re.escape(result_unit.rstrip('s'))}s?\b", question):
        return
    outer_key = _add_value_spec(spec, f"{match.group('outer_unit')}_count", value=outer, unit=_pluralize(match.group("outer_unit"), outer), role="count")
    middle_key = _add_value_spec(spec, f"{match.group('middle_unit')}_per_{match.group('outer_unit')}", value=middle, unit=_pluralize(match.group("middle_unit"), middle), role="rate")
    inner_key = _add_value_spec(spec, f"{match.group('inner_unit')}_per_{match.group('middle_unit')}", value=inner, unit=result_unit, role="rate")
    spec["target"] = {
        "value": f"total_{_slug(result_unit)}",
        "unit": result_unit,
        "location": "goal",
        "operation": "product",
        "factors": [outer_key, middle_key, inner_key],
    }


def _add_rate_projection_specs(spec: ProblemSpec, problem_text: str) -> None:
    match = re.search(
        rf"\breads?\s+(?P<hours>{NUMBER_PATTERN})\s+hours?\s+over\s+(?P<days>{NUMBER_PATTERN})\s+days?.*?"
        rf"(?P<rate>{NUMBER_PATTERN})\s+pages?\s+per\s+hour.*?\bin\s+(?P<target_days>{NUMBER_PATTERN})\s+days?",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    hours = _number(match.group("hours"))
    days = _number(match.group("days"))
    rate = _number(match.group("rate"))
    target_days = _number(match.group("target_days"))
    if hours is None or days in {None, 0} or rate is None or target_days is None:
        return
    hours_key = _add_value_spec(spec, "source_hours", value=hours, unit="hours", role="duration")
    days_key = _add_value_spec(spec, "source_days", value=float(days), unit="days", role="duration")
    rate_key = _add_value_spec(spec, "pages_per_hour", value=rate, unit="pages", role="rate")
    target_days_key = _add_value_spec(spec, "target_days", value=target_days, unit="days", role="duration")
    hours_per_day_key = _dedupe_key("hours_per_day", spec)
    spec[hours_per_day_key] = {
        "unit": "hours",
        "location": "derived",
        "role": "rate",
        "operation": "quotient",
        "numerator": hours_key,
        "denominator": days_key,
    }
    pages_per_day_key = _dedupe_key("pages_per_day", spec)
    spec[pages_per_day_key] = {
        "unit": "pages",
        "location": "derived",
        "role": "rate",
        "operation": "product",
        "factors": [hours_per_day_key, rate_key],
    }
    spec["target"] = {
        "value": "total_pages",
        "unit": "pages",
        "location": "goal",
        "operation": "product",
        "factors": [pages_per_day_key, target_days_key],
    }


def _add_road_trip_time_specs(spec: ProblemSpec, problem_text: str) -> None:
    question = _question_text(problem_text)
    if "hour" not in question or not re.search(r"\b(?:road trip|trip|drive|driving)\b", problem_text, flags=re.IGNORECASE):
        return

    distances = [
        _number(match.group("distance"))
        for match in re.finditer(
            rf"\b(?:first|last|next)?\s*(?P<distance>{NUMBER_PATTERN}|\d+(?:,\d{{3}})*(?:\.\d+)?)\s+miles?\b(?!\s+per\s+hour)",
            problem_text,
            flags=re.IGNORECASE,
        )
    ]
    speeds = [
        _number(match.group("speed"))
        for match in re.finditer(
            rf"\bdrives?\s+(?P<speed>{NUMBER_PATTERN}|\d+(?:,\d{{3}})*(?:\.\d+)?)\s+miles?\s+per\s+hour\b",
            problem_text,
            flags=re.IGNORECASE,
        )
    ]
    distances = [value for value in distances if value is not None]
    speeds = [value for value in speeds if value not in {None, 0}]
    if not distances or len(distances) != len(speeds):
        return

    time_terms: List[str] = []
    for index, (distance, speed) in enumerate(zip(distances, speeds), start=1):
        distance_key = _add_value_spec(spec, f"trip_{index}_distance", value=float(distance), unit="miles", role="distance")
        speed_key = _add_value_spec(spec, f"trip_{index}_speed", value=float(speed), unit="miles_per_hour", role="speed")
        time_key = _dedupe_key(f"trip_{index}_driving_hours", spec)
        spec[time_key] = {
            "unit": "hours",
            "location": "derived",
            "role": "duration",
            "operation": "quotient",
            "numerator": distance_key,
            "denominator": speed_key,
        }
        time_terms.append(time_key)

    break_match = re.search(
        rf"\btaking\s+(?P<count>{NUMBER_PATTERN}|\d+(?:\.\d+)?)\s+"
        rf"(?P<minutes>{NUMBER_PATTERN}|\d+(?:\.\d+)?)[-\s]?minute\s+breaks?\b",
        problem_text,
        flags=re.IGNORECASE,
    )
    if break_match:
        break_count = _number(break_match.group("count"))
        break_minutes = _number(break_match.group("minutes"))
        if break_count is not None and break_minutes is not None:
            count_key = _add_value_spec(spec, "break_count", value=break_count, unit="breaks", role="count")
            minutes_key = _add_value_spec(spec, "minutes_per_break", value=break_minutes, unit="minutes", role="duration")
            total_minutes_key = _dedupe_key("total_break_minutes", spec)
            spec[total_minutes_key] = {
                "unit": "minutes",
                "location": "derived",
                "role": "duration",
                "operation": "product",
                "factors": [count_key, minutes_key],
            }
            break_hours_key = _dedupe_key("total_break_hours", spec)
            spec[break_hours_key] = {
                "unit": "hours",
                "location": "derived",
                "role": "duration",
                "operation": "unit_convert",
                "source": total_minutes_key,
                "factor": 1 / 60,
            }
            time_terms.append(break_hours_key)

    if len(time_terms) >= 2:
        spec["target"] = {
            "value": "total_hours_on_the_road",
            "unit": "hours",
            "location": "goal",
            "operation": "sum",
            "terms": time_terms,
        }


def _length_unit(raw: object) -> str:
    return LENGTH_UNITS.get(normalize_text(raw).lower(), normalize_text(raw).lower())


def _add_rectangular_volume_specs(spec: ProblemSpec, problem_text: str) -> None:
    dimension_pattern = re.compile(
        rf"\b(?P<owner>[A-Z][a-zA-Z]*)\s+builds?\s+a\s+"
        rf"(?P<object>[a-zA-Z]+)\s+that\s+is\s+"
        rf"(?P<width>{NUMBER_PATTERN})\s+(?P<width_unit>inches?|feet|foot|ft|in)\s+wide,\s*"
        rf"(?P<height>{NUMBER_PATTERN})\s+(?P<height_unit>inches?|feet|foot|ft|in)\s+"
        rf"(?:tall|high)\s+and\s+"
        rf"(?P<depth>{NUMBER_PATTERN})\s+(?P<depth_unit>inches?|feet|foot|ft|in)\s+deep",
        flags=re.IGNORECASE,
    )
    volumes: List[str] = []
    for match in dimension_pattern.finditer(problem_text):
        owner = normalize_text(match.group("owner")).lower()
        obj = normalize_text(match.group("object")).lower()
        object_key = _slug(f"{owner}_{obj}")
        dimensions: List[str] = []
        for dimension in ("width", "height", "depth"):
            value = _number(match.group(dimension))
            if value is None:
                continue
            key = _dedupe_key(f"{object_key}_{dimension}", spec)
            spec[key] = {
                "value": value,
                "unit": _length_unit(match.group(f"{dimension}_unit")),
                "location": "input",
                "role": "dimension",
                "object": object_key,
                "dimension": dimension,
            }
            dimensions.append(key)
        if len(dimensions) == 3:
            volume_key = _dedupe_key(f"{object_key}_volume", spec)
            spec[volume_key] = {
                "unit": "cubic_inches",
                "location": "derived",
                "role": "volume",
                "operation": "rectangular_volume",
                "dimensions": dimensions,
            }
            volumes.append(volume_key)

    question = _question_text(problem_text)
    if len(volumes) >= 2 and "volume" in question and "difference" in question:
        spec["target"] = {
            "value": "volume_difference",
            "unit": "cubic_inches",
            "location": "goal",
            "operation": "absolute_difference",
            "terms": volumes[:2],
        }


def _add_length_difference_specs(spec: ProblemSpec, problem_text: str) -> None:
    if "longer" not in problem_text.lower() and "shorter" not in problem_text.lower():
        return
    matches = list(
        re.finditer(
            rf"\b(?P<name>[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*)\s+(?:Road\s+)?(?:is|goes[^.]*is)\s+"
            rf"(?P<amount>{NUMBER_PATTERN}|\d+(?:,\d{{3}})*(?:\.\d+)?)\s+"
            rf"(?P<unit>kilometers?|meters?|miles?|feet|foot|inches?)\s+long",
            problem_text,
            flags=re.IGNORECASE,
        )
    )
    if len(matches) < 2:
        return

    terms: List[str] = []
    for match in matches[:2]:
        amount = _number(match.group("amount"))
        if amount is None:
            continue
        raw_unit = normalize_text(match.group("unit")).lower()
        base = _slug(match.group("name"))
        value_key = _add_value_spec(spec, f"{base}_{raw_unit}", value=amount, unit=raw_unit, role="length")
        if raw_unit.startswith("meter"):
            km_key = _dedupe_key(f"{base}_kilometers", spec)
            spec[km_key] = {
                "unit": "kilometers",
                "location": "derived",
                "role": "length",
                "operation": "unit_convert",
                "source": value_key,
                "factor": 0.001,
            }
            terms.append(km_key)
        else:
            terms.append(value_key)
    question = _question_text(problem_text)
    if len(terms) == 2 and "kilometer" in question:
        spec["target"] = {
            "value": "length_difference",
            "unit": "kilometers",
            "location": "goal",
            "operation": "absolute_difference",
            "terms": terms,
        }


def _add_half_of_total_specs(spec: ProblemSpec, problem_text: str) -> None:
    question = _question_text(problem_text)
    if not re.search(r"\bhalf\s+of\s+all\b", problem_text, flags=re.IGNORECASE):
        return
    if not re.search(r"\b(?:sick|selected|chosen|picked|used|ate|left)\b", question):
        return
    quantity_terms = [
        key
        for key, attrs in spec.items()
        if normalize_text(attrs.get("role", "")).lower() == "quantity"
    ]
    if len(quantity_terms) < 2:
        return
    total_key = _dedupe_key("total_items_before_half", spec)
    spec[total_key] = {
        "unit": "items",
        "location": "derived",
        "role": "total",
        "operation": "sum",
        "terms": quantity_terms,
    }
    spec["target"] = {
        "value": "half_total_items",
        "unit": "items",
        "location": "goal",
        "operation": "product",
        "factors": [total_key, 0.5],
    }


def _add_sales_revenue_specs(spec: ProblemSpec, problem_text: str) -> None:
    if not re.search(r"\bhow much money\b", problem_text, flags=re.IGNORECASE):
        return
    quantity_terms = _quantity_keys_by_unit(spec)
    price_re = re.compile(
        r"\b(?:a|an|one)\s+(?P<unit>[a-zA-Z]+)\s+for\s+\$(?P<price>\d+(?:\.\d+)?)",
        flags=re.IGNORECASE,
    )
    revenue_terms: List[str] = []
    for match in price_re.finditer(problem_text):
        unit = normalize_text(match.group("unit")).lower()
        quantity_key = quantity_terms.get(unit) or quantity_terms.get(f"{unit}s") or quantity_terms.get(f"{unit}es")
        price = _number(match.group("price"))
        if not quantity_key or price is None:
            continue
        price_key = _add_value_spec(spec, f"{unit}_price", value=price, unit="dollars", role="price")
        revenue_key = _dedupe_key(f"{unit}_revenue", spec)
        spec[revenue_key] = {
            "unit": "dollars",
            "location": "derived",
            "role": "revenue",
            "operation": "product",
            "factors": [quantity_key, price_key],
        }
        revenue_terms.append(revenue_key)
    if revenue_terms:
        spec["target"] = {
            "value": "total_revenue",
            "unit": "dollars",
            "location": "goal",
            "operation": "sum",
            "terms": revenue_terms,
        }


def _add_percent_price_specs(spec: ProblemSpec, problem_text: str) -> None:
    discount_match = re.search(
        r"\b(?:was|is|costs?)\s+\$(?P<price>\d+(?:\.\d+)?).*?(?P<percent>\d+(?:\.\d+)?)%\s+off\b.*?\b(?:final cost|cost)",
        problem_text,
        flags=re.IGNORECASE,
    )
    if discount_match:
        price = _number(discount_match.group("price"))
        percent = _number(discount_match.group("percent"))
        if price is not None and percent is not None:
            price_key = _add_value_spec(spec, "original_price", value=price, unit="dollars", role="price")
            spec["target"] = {
                "value": "final_price",
                "unit": "dollars",
                "location": "goal",
                "operation": "subtract_percent",
                "source": price_key,
                "percent": percent,
            }
            return

    original_match = re.search(
        r"\breduced\s+to\s+\$(?P<price>\d+(?:\.\d+)?).*?(?:at|is)\s+(?P<percent>\d+(?:\.\d+)?)%\s+of\s+the\s+original\s+price",
        problem_text,
        flags=re.IGNORECASE,
    )
    if original_match:
        price = _number(original_match.group("price"))
        percent = _number(original_match.group("percent"))
        if price is not None and percent not in {None, 0}:
            reduced_key = _add_value_spec(spec, "reduced_price", value=price, unit="dollars", role="price")
            percent_key = _add_value_spec(spec, "price_percent", value=float(percent) / 100, unit="ratio", role="ratio")
            spec["target"] = {
                "value": "original_price",
                "unit": "dollars",
                "location": "goal",
                "operation": "quotient",
                "numerator": reduced_key,
                "denominator": percent_key,
            }


def _add_percent_weight_specs(spec: ProblemSpec, problem_text: str) -> None:
    match = re.search(
        rf"\buses\s+(?P<count>{NUMBER_PATTERN})\s+(?P<item>[a-zA-Z]+).*?\beach\s+weighing\s+"
        rf"(?P<weight>{NUMBER_PATTERN})\s+pounds?.*?(?P<percent>\d+(?:\.\d+)?)%\s+heavier",
        problem_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    count = _number(match.group("count"))
    weight = _number(match.group("weight"))
    percent = _number(match.group("percent"))
    if count is None or weight is None or percent is None:
        return
    count_key = _add_value_spec(spec, f"{match.group('item')}_count", value=count, unit=_pluralize(match.group("item"), count), role="count")
    weight_key = _add_value_spec(spec, "pounds_per_item", value=weight, unit="pounds", role="rate")
    base_key = _dedupe_key("base_weight", spec)
    spec[base_key] = {
        "unit": "pounds",
        "location": "derived",
        "role": "weight",
        "operation": "product",
        "factors": [count_key, weight_key],
    }
    spec["target"] = {
        "value": "heavier_weight",
        "unit": "pounds",
        "location": "goal",
        "operation": "add_percent",
        "source": base_key,
        "percent": percent,
    }


def _add_backward_remaining_money_specs(spec: ProblemSpec, problem_text: str) -> None:
    text = normalize_text(problem_text)
    if not re.search(r"\binitially\b", text, flags=re.IGNORECASE):
        return
    match = re.search(
        r"spent\s+(?P<first>\d+(?:\.\d+)?)%\s+of\s+(?:her|his|their)\s+money.*?"
        r"(?P<second>\d+(?:\.\d+)?)%\s+of\s+the\s+remainder.*?"
        r"spending\s+\$(?P<fixed>\d+(?:\.\d+)?)\s+.*?"
        r"left\s+with\s+\$(?P<final>\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return
    first = _number(match.group("first"))
    second = _number(match.group("second"))
    fixed = _number(match.group("fixed"))
    final = _number(match.group("final"))
    if first is None or second is None or fixed is None or final is None:
        return

    final_key = _add_value_spec(spec, "final_money", value=final, unit="dollars", role="final")
    fixed_key = _add_value_spec(spec, "fixed_spending", value=fixed, unit="dollars", role="spent")
    spec["target"] = {
        "value": "initial_money",
        "unit": "dollars",
        "location": "goal",
        "operation": "backsolve_remaining_percent",
        "final": final_key,
        "fixed_subtractions": [fixed_key],
        "remaining_percents": [100 - first, 100 - second],
    }


def build_problem_spec(nodes: Dict[str, Node], edges: List[Edge]) -> ProblemSpec:
    """Build a compact verifier-facing problem spec from reasoning/display graph facts."""
    spec: ProblemSpec = {}
    category_item = _rate_item(edges)
    node_to_spec_key: Dict[str, str] = {}
    original_problem_text = _problem_text(nodes)

    fraction_sources: Dict[str, Dict[str, object]] = {}
    multiple_sources: Dict[str, Dict[str, object]] = {}
    for edge in edges:
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        if edge.rel_type == "FRACTION_OF":
            fraction_sources[edge.source_key] = {
                "source_node": edge.target_key,
                "numerator": _number(props.get("numerator")),
                "denominator": _number(props.get("denominator")),
                "fraction": _number(props.get("value") or props.get("decimal_value")),
            }
        elif edge.rel_type == "MULTIPLE_OF":
            multiple_sources[edge.source_key] = {
                "source_node": edge.target_key,
                "multiplier": _number(props.get("multiplier")),
            }

    for edge in edges:
        if edge.rel_type != "BUYS":
            continue
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        price = _number(props.get("price"))
        if price is None:
            continue

        item = normalize_text(props.get("item", ""))
        period = _period_from_props(props)
        unit = _money_unit(props.get("unit"))
        if period and category_item:
            base_key = f"{_slug(period)}_{_slug(category_item)}_price"
        elif period and item:
            base_key = f"{_slug(period)}_{_slug(item)}_price"
        else:
            base_key = f"{_slug(item or 'item')}_price"
        key = _dedupe_key(base_key, spec)
        spec[key] = {"value": price, "unit": unit, "location": "input"}

    for edge in edges:
        if edge.rel_type != "HAS_TARGET_PERIOD":
            continue
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        amount = _number(props.get("amount"))
        if amount is None:
            continue
        unit = _pluralize(props.get("unit"), amount)
        key = _dedupe_key(_slug(unit), spec)
        spec[key] = {"value": amount, "unit": unit, "location": "input"}

    for edge in edges:
        if edge.rel_type != "STARTS_WITH":
            continue
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        amount = _number(props.get("amount") or props.get("value"))
        if amount is None:
            continue
        unit = _pluralize(props.get("unit"), amount)
        base_key = f"initial_{_slug(unit)}"
        key = _dedupe_key(base_key, spec)
        spec[key] = {
            "value": amount,
            "unit": unit,
            "location": "input",
            "role": "initial",
        }
        node_to_spec_key[edge.target_key] = key

    for edge in edges:
        if edge.rel_type != "HAS_QUANTITY":
            continue
        if edge.target_key in node_to_spec_key:
            continue
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        if not _is_quantity_node(node):
            continue
        _ensure_quantity_state(
            spec,
            node_to_spec_key,
            node_key_value=edge.target_key,
            node=node,
            props=props,
            problem_text=original_problem_text,
            default_role="remaining" if "remaining" in normalize_text(node.name if node else "").lower() else "quantity",
        )

    for fraction in fraction_sources.values():
        source_node = str(fraction.get("source_node") or "")
        if not source_node or source_node in node_to_spec_key:
            continue
        node = nodes.get(source_node)
        if not _is_quantity_node(node):
            continue
        _ensure_quantity_state(
            spec,
            node_to_spec_key,
            node_key_value=source_node,
            node=node,
            props=node.properties,
            problem_text=original_problem_text,
        )

    _add_explicit_quantity_specs(spec, original_problem_text)
    _add_comparison_specs(spec, original_problem_text)

    change_records: List[Tuple[str, Dict[str, object]]] = []
    change_index = 0
    for edge in edges:
        if edge.rel_type not in {"SPENDS", "RECEIVES"}:
            continue
        change_index += 1
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        unit = _pluralize(props.get("unit"), _number(props.get("amount")))
        direction = normalize_text(props.get("direction", "")).lower()
        if not direction:
            direction = "decrease" if edge.rel_type == "SPENDS" else "increase"
        role = normalize_text(props.get("role", "")).lower()
        if not role:
            role = "spent" if direction == "decrease" else "received"

        activity = normalize_text(props.get("activity") or props.get("base_activity") or (node.name if node else "change"))
        if direction == "decrease" and activity:
            base_key = f"spent_{_slug(activity)}"
        elif direction == "increase" and activity:
            base_key = f"received_{_slug(activity)}"
        else:
            base_key = f"{role}_{_slug(unit)}"

        key = _dedupe_key(base_key, spec)
        attrs: Dict[str, object] = {
            "unit": unit,
            "location": "input",
            "role": role,
            "direction": direction,
            "order": _number(props.get("sentence_idx")) or change_index,
        }
        amount = _number(props.get("amount"))
        if amount is not None:
            attrs["value"] = amount
            attrs["operation"] = "amount"
        spec[key] = attrs
        node_to_spec_key[edge.target_key] = key
        change_records.append((edge.target_key, attrs))

    for change_node_key, attrs in change_records:
        fraction = fraction_sources.get(change_node_key)
        if fraction is not None:
            source_node = str(fraction.get("source_node") or "")
            attrs["operation"] = "fraction_of"
            attrs["source"] = node_to_spec_key.get(source_node, _slug(nodes.get(source_node).name if nodes.get(source_node) else source_node))
            numerator = fraction.get("numerator")
            denominator = fraction.get("denominator")
            fraction_value = fraction.get("fraction")
            if numerator is not None:
                attrs["numerator"] = numerator
            if denominator is not None:
                attrs["denominator"] = denominator
            if fraction_value is not None:
                attrs["fraction"] = fraction_value
            continue

        multiple = multiple_sources.get(change_node_key)
        if multiple is not None:
            source_node = str(multiple.get("source_node") or "")
            attrs["operation"] = "multiple_of"
            attrs["source"] = node_to_spec_key.get(source_node, _slug(nodes.get(source_node).name if nodes.get(source_node) else source_node))
            multiplier = multiple.get("multiplier")
            if multiplier is not None:
                attrs["multiplier"] = multiplier

    for edge in edges:
        if edge.rel_type != "ASKS_FOR":
            continue
        node = nodes.get(edge.target_key)
        props = _edge_node_props(edge, node)
        raw_unit = normalize_text(props.get("unit", "")).lower()
        unit = _money_unit(raw_unit) if raw_unit in MONEY_UNITS else raw_unit
        if not unit:
            unit = "unknown"
        spec["target"] = {
            "value": _target_value(node, props),
            "unit": unit,
            "location": "goal",
        }
        break

    _add_rectangular_volume_specs(spec, original_problem_text)
    _add_length_difference_specs(spec, original_problem_text)
    _add_inventory_remaining_specs(spec, original_problem_text)
    _add_cards_each_left_specs(spec, original_problem_text)
    _add_batch_time_specs(spec, original_problem_text)
    _add_each_product_specs(spec, original_problem_text)
    _add_nested_each_product_specs(spec, original_problem_text)
    _add_rate_projection_specs(spec, original_problem_text)
    _add_road_trip_time_specs(spec, original_problem_text)
    _add_half_of_total_specs(spec, original_problem_text)
    _add_sales_revenue_specs(spec, original_problem_text)
    _add_percent_price_specs(spec, original_problem_text)
    _add_percent_weight_specs(spec, original_problem_text)
    _add_backward_remaining_money_specs(spec, original_problem_text)
    _add_total_target_fallback(spec, original_problem_text)

    return spec


def _format_scalar(value: object, *, unit: Optional[object] = None, key: Optional[str] = None) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if key == "value" and normalize_text(unit or "").lower() == "dollars":
            return f"{float(value):.2f}"
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):g}"
    return normalize_text(value)


def format_problem_spec_yaml(spec: ProblemSpec) -> str:
    lines: List[str] = []
    for name, attrs in spec.items():
        lines.append(f"{name}:")
        unit = attrs.get("unit")
        for key in ("value", "unit", "location"):
            if key in attrs:
                lines.append(f"  {key}: {_format_scalar(attrs[key], unit=unit, key=key)}")
        for key, value in attrs.items():
            if key not in {"value", "unit", "location"}:
                lines.append(f"  {key}: {_format_scalar(value)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
