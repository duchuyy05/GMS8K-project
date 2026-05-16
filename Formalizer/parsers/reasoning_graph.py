from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from graph_model import Edge, Node, dedupe_edges, node_key, normalize_text, parse_number


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TECHNICAL_RELATIONS = {"INSTANCE_OF", "CONTAINS_OBJECT"}
QUESTION_RELATIONS = {"ASKS_FOR", "HAS_QUESTION"}

NUMBER_WORD_PATTERN = (
    r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty"
)
MONEY_PATTERN = r"\$?\d+(?:\.\d+)?"
PERSON_PATTERN = r"[A-Z][a-zA-Z]*"
FRACTION_DENOMINATORS = {
    "half": 2,
    "halves": 2,
    "third": 3,
    "thirds": 3,
    "fourth": 4,
    "fourths": 4,
    "quarter": 4,
    "quarters": 4,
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
STOP_PERSONS = {
    "After",
    "Then",
    "How",
    "In",
    "She",
    "He",
    "They",
    "His",
    "Her",
    "Their",
}


def _slug(raw: object, fallback: str = "item") -> str:
    text = normalize_text(raw or fallback).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return slug or fallback


def _clean_name(raw: object) -> str:
    return normalize_text(raw).strip(" ,.;:!?")


def _singular(raw: object) -> str:
    text = _clean_name(raw).lower()
    if text.endswith("ies") and len(text) > 4:
        return f"{text[:-3]}y"
    if text.endswith("s") and len(text) > 3 and not text.endswith("ss"):
        return text[:-1]
    return text


def _clean_activity(raw: object) -> str:
    text = _clean_name(raw)
    text = re.sub(r"^(?:and|then)\s+", "", text, flags=re.IGNORECASE)
    return text.strip()


def _infer_primary_person(text: str) -> Optional[str]:
    for match in re.finditer(rf"\b({PERSON_PATTERN})\b", text):
        name = match.group(1)
        if name not in STOP_PERSONS:
            return name
    return None


def _fraction_from_text(raw: str) -> Optional[Tuple[float, float, float]]:
    text = normalize_text(raw).lower()
    match = re.fullmatch(
        rf"(?:(?P<numer>a|an|{NUMBER_WORD_PATTERN})\s+)?(?P<denom>[a-z]+)",
        text,
    )
    if not match:
        return None
    denom_word = match.group("denom")
    denominator = FRACTION_DENOMINATORS.get(denom_word)
    if denominator is None:
        return None
    numer_word = match.group("numer") or "one"
    numerator = 1.0 if numer_word in {"a", "an"} else parse_number(numer_word)
    if numerator is None:
        return None
    return numerator, float(denominator), numerator / float(denominator)


class ReasoningGraphBuilder:
    def __init__(self, problem_id: str, problem_text: str) -> None:
        self.problem_id = problem_id
        self.problem_text = normalize_text(problem_text)
        self.sentences = [
            s.strip()
            for s in SENTENCE_SPLIT_RE.split(self.problem_text)
            if s.strip()
        ]
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []
        self.initial_quantity_key: Optional[str] = None
        self.primary_person = _infer_primary_person(self.problem_text)
        self.default_unit: Optional[str] = None
        self.spend_by_activity: Dict[str, str] = {}
        self.increase_keys: List[str] = []
        self.decrease_keys: List[str] = []
        self.fact_edges = 0

        self.problem_key = self._ensure_node(
            "Problem",
            problem_id,
            properties={"text": self.problem_text, "view": "reasoning"},
        )

    def _ensure_node(
        self,
        label: str,
        name: str,
        *,
        key_suffix: Optional[str] = None,
        properties: Optional[Dict[str, object]] = None,
    ) -> str:
        key = node_key(label, key_suffix or name)
        if key not in self.nodes:
            self.nodes[key] = Node(
                key=key,
                label=label,
                name=normalize_text(name),
                properties={},
            )
        if properties:
            self.nodes[key].properties.update(properties)
        return key

    def _add_edge(
        self,
        source_key: str,
        rel_type: str,
        target_key: str,
        properties: Optional[Dict[str, object]] = None,
        *,
        fact: bool = True,
    ) -> None:
        edge_props = dict(properties or {})
        edge_props.setdefault("_expand_quantity_node", False)
        self.edges.append(Edge(source_key, target_key, rel_type, edge_props))
        if fact and rel_type not in QUESTION_RELATIONS:
            self.fact_edges += 1

    def build(self) -> Tuple[Dict[str, Node], List[Edge], List[str]]:
        for idx, sentence in enumerate(self.sentences, start=1):
            self._extract_initial_quantity(sentence, idx)
            self._extract_daily_purchase_rate(sentence, idx)
            self._extract_price_purchase(sentence, idx)
            self._extract_spending_changes(sentence, idx)
            self._extract_multiple_received(sentence, idx)
            self._extract_target_period(sentence, idx)
            self._extract_question(sentence, idx)

        return self.nodes, dedupe_edges(self.edges), self.sentences

    def _person_key(self, raw_person: Optional[str] = None) -> Optional[str]:
        person = raw_person or self.primary_person
        if not person:
            return None
        return self._ensure_node("Person", person)

    def _activity_key(self, raw_activity: str) -> str:
        activity = _clean_activity(raw_activity)
        return self._ensure_node("Activity", activity, key_suffix=_slug(activity))

    def _extract_initial_quantity(self, sentence: str, sentence_idx: int) -> None:
        pattern = re.compile(
            rf"\b(?P<person>{PERSON_PATTERN})\s+"
            rf"(?:started|starts|began|begins)\s+with\s+"
            rf"(?P<amount>{NUMBER_WORD_PATTERN})\s+"
            rf"(?P<unit>[a-zA-Z]+)",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(sentence):
            amount = parse_number(match.group("amount"))
            if amount is None:
                continue
            person = _clean_name(match.group("person"))
            unit = _singular(match.group("unit"))
            self.primary_person = self.primary_person or person
            self.default_unit = unit
            person_key = self._person_key(person)
            if not person_key:
                continue
            quantity_key = self._ensure_node(
                "Quantity",
                f"Initial {unit}",
                key_suffix=f"initial_{unit}",
                properties={
                    "amount": amount,
                    "unit": unit,
                    "role": "initial",
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self.initial_quantity_key = quantity_key
            self._add_edge(
                person_key,
                "STARTS_WITH",
                quantity_key,
                {"amount": amount, "unit": unit, "sentence_idx": sentence_idx},
            )

    def _extract_daily_purchase_rate(self, sentence: str, sentence_idx: int) -> None:
        pattern = re.compile(
            rf"\b(?P<person>{PERSON_PATTERN})\s+buys?\s+"
            rf"(?P<count>{NUMBER_WORD_PATTERN})\s+"
            rf"(?P<item>[a-zA-Z]+)\s+(?:a|per|each)\s+"
            rf"(?P<period>day|week|month|year)",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(sentence):
            count = parse_number(match.group("count"))
            if count is None:
                continue
            person = _clean_name(match.group("person"))
            item = _singular(match.group("item"))
            period = match.group("period").lower()
            self.primary_person = self.primary_person or person
            person_key = self._person_key(person)
            if not person_key:
                continue
            rate_key = self._ensure_node(
                "Rate",
                f"{count:g} {item}/{period}",
                key_suffix=f"{count:g}_{item}_per_{period}",
                properties={
                    "amount": count,
                    "item": item,
                    "period": period,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self._add_edge(
                person_key,
                "HAS_RATE",
                rate_key,
                {"amount": count, "item": item, "period": period, "sentence_idx": sentence_idx},
            )

    def _extract_price_purchase(self, sentence: str, sentence_idx: int) -> None:
        pattern = re.compile(
            rf"\b(?:(?P<person>{PERSON_PATTERN}|he|she|they)\s+)?"
            rf"(?:grabs?|buys?|gets?|purchases?)\s+"
            rf"(?:an?|the)?\s*"
            rf"(?P<item>[a-zA-Z][a-zA-Z -]*?)\s+for\s+"
            rf"(?P<price>{MONEY_PATTERN})"
            rf"(?:\s+every\s+(?P<period>[a-zA-Z]+))?",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(sentence):
            price = parse_number(match.group("price"))
            if price is None:
                continue
            raw_person = match.group("person")
            if raw_person and raw_person.lower() in {"he", "she", "they"}:
                raw_person = None
            person_key = self._person_key(raw_person)
            if not person_key:
                continue
            item = _singular(match.group("item"))
            period = match.group("period")
            if not period:
                for period_word in ("morning", "afternoon", "evening", "night"):
                    if re.search(rf"\b{period_word}\b", sentence, flags=re.IGNORECASE):
                        period = period_word
                        break
            price_key = self._ensure_node(
                "ItemPrice",
                f"{item} (${price:g})",
                key_suffix=f"{_slug(item)}_{price:g}",
                properties={
                    "item": item,
                    "price": price,
                    "unit": "usd",
                    "period": period.lower() if period else None,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self._add_edge(
                person_key,
                "BUYS",
                price_key,
                {"price": price, "unit": "usd", "period": period, "sentence_idx": sentence_idx},
            )

    def _extract_spending_changes(self, sentence: str, sentence_idx: int) -> None:
        if not re.search(r"\b(?:wasted|spent|used|lost|paid)\b", sentence, flags=re.IGNORECASE):
            return
        person_match = re.search(rf"\b(?P<person>{PERSON_PATTERN})\s+(?:wasted|spent|used|lost|paid)\b", sentence)
        person = _clean_name(person_match.group("person")) if person_match else self.primary_person
        person_key = self._person_key(person)
        if not person_key:
            return

        fraction_pattern = re.compile(
            rf"(?P<fraction>(?:a|an|{NUMBER_WORD_PATTERN})?\s*"
            rf"(?:half|halves|thirds?|fourths?|quarters?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?))"
            rf"\s+of\s+(?:his|her|their|{PERSON_PATTERN}'s)?\s*"
            rf"(?P<unit>[a-zA-Z]+)\s+on\s+"
            rf"(?P<activity>[A-Za-z][A-Za-z -]*?)(?=,|\.| and \d| and (?:a|an|{NUMBER_WORD_PATTERN})?\s*(?:half|third|fourth|quarter|fifth|sixth|seventh|eighth|ninth|tenth)|$)",
            flags=re.IGNORECASE,
        )
        for match in fraction_pattern.finditer(sentence):
            fraction = _fraction_from_text(match.group("fraction"))
            if fraction is None:
                continue
            numerator, denominator, value = fraction
            unit = _singular(match.group("unit"))
            self.default_unit = self.default_unit or unit
            activity = _clean_activity(match.group("activity"))
            spend_key = self._ensure_node(
                "QuantityChange",
                f"Spent on {activity}",
                key_suffix=f"spent_on_{_slug(activity)}",
                properties={
                    "direction": "decrease",
                    "unit": unit,
                    "numerator": numerator,
                    "denominator": denominator,
                    "value": value,
                    "role": "spent",
                    "activity": activity,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self.decrease_keys.append(spend_key)
            self.spend_by_activity[_slug(activity)] = spend_key
            activity_key = self._activity_key(activity)
            self._add_edge(person_key, "SPENDS", spend_key, {"unit": unit, "sentence_idx": sentence_idx})
            self._add_edge(spend_key, "USED_ON", activity_key, {"sentence_idx": sentence_idx})
            if self.initial_quantity_key:
                self._add_edge(
                    spend_key,
                    "FRACTION_OF",
                    self.initial_quantity_key,
                    {
                        "numerator": numerator,
                        "denominator": denominator,
                        "value": value,
                        "sentence_idx": sentence_idx,
                    },
                )

        amount_pattern = re.compile(
            rf"(?:^|,|\band\b)\s*(?P<amount>{NUMBER_WORD_PATTERN})\s+"
            rf"(?:(?P<unit>[a-zA-Z]+)\s+)?on\s+"
            rf"(?P<activity>[A-Za-z][A-Za-z -]*?)(?=,|\.|$)",
            flags=re.IGNORECASE,
        )
        for match in amount_pattern.finditer(sentence):
            amount = parse_number(match.group("amount"))
            if amount is None:
                continue
            activity = _clean_activity(match.group("activity"))
            if not activity:
                continue
            unit = _singular(match.group("unit") or self.default_unit or "item")
            spend_key = self._ensure_node(
                "QuantityChange",
                f"Spent on {activity}",
                key_suffix=f"spent_on_{_slug(activity)}",
                properties={
                    "direction": "decrease",
                    "amount": amount,
                    "unit": unit,
                    "role": "spent",
                    "activity": activity,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self.decrease_keys.append(spend_key)
            self.spend_by_activity[_slug(activity)] = spend_key
            activity_key = self._activity_key(activity)
            self._add_edge(
                person_key,
                "SPENDS",
                spend_key,
                {"amount": amount, "unit": unit, "sentence_idx": sentence_idx},
            )
            self._add_edge(spend_key, "USED_ON", activity_key, {"sentence_idx": sentence_idx})

    def _extract_multiple_received(self, sentence: str, sentence_idx: int) -> None:
        pattern = re.compile(
            rf"\b(?P<giver>(?:his|her|their)\s+parents|parents|{PERSON_PATTERN})\s+"
            rf"(?:bought|gave|gives|buys)\s+"
            rf"(?P<recipient>him|her|them|{PERSON_PATTERN})\s+"
            rf"(?P<multiplier>{NUMBER_WORD_PATTERN})\s+times\s+as\s+many\s+"
            rf"(?P<unit>[a-zA-Z]+)\s+as\s+"
            rf"(?:he|she|they|{PERSON_PATTERN})\s+"
            rf"(?:spent|wasted|used|lost|paid)\s+on\s+"
            rf"(?P<activity>[A-Za-z][A-Za-z -]*?)(?=\.|,|$)",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(sentence):
            multiplier = parse_number(match.group("multiplier"))
            if multiplier is None:
                continue
            unit = _singular(match.group("unit"))
            activity = _clean_activity(match.group("activity"))
            giver = _clean_name(match.group("giver"))
            recipient = match.group("recipient")
            if recipient.lower() in {"him", "her", "them"}:
                recipient = self.primary_person
            recipient_key = self._person_key(recipient)
            if not recipient_key:
                continue
            giver_key = self._ensure_node("PersonGroup", giver)
            increase_key = self._ensure_node(
                "QuantityChange",
                f"Received from {giver}",
                key_suffix=f"received_{unit}_from_{_slug(giver)}",
                properties={
                    "direction": "increase",
                    "unit": unit,
                    "multiplier": multiplier,
                    "base_activity": activity,
                    "role": "received",
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self.increase_keys.append(increase_key)
            self._add_edge(
                recipient_key,
                "RECEIVES",
                increase_key,
                {"multiplier": multiplier, "unit": unit, "sentence_idx": sentence_idx},
            )
            self._add_edge(giver_key, "PROVIDES", increase_key, {"sentence_idx": sentence_idx})
            base_key = self.spend_by_activity.get(_slug(activity))
            if base_key:
                self._add_edge(
                    increase_key,
                    "MULTIPLE_OF",
                    base_key,
                    {"multiplier": multiplier, "sentence_idx": sentence_idx},
                )

    def _extract_target_period(self, sentence: str, sentence_idx: int) -> None:
        pattern = re.compile(
            rf"\bafter\s+(?P<amount>{NUMBER_WORD_PATTERN})\s+"
            rf"(?P<unit>days?|weeks?|months?|years?)\b",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(sentence):
            amount = parse_number(match.group("amount"))
            if amount is None:
                continue
            unit = _singular(match.group("unit"))
            period_key = self._ensure_node(
                "TargetPeriod",
                f"{amount:g} {unit}",
                key_suffix=f"target_{amount:g}_{unit}",
                properties={
                    "amount": amount,
                    "unit": unit,
                    "role": "target_period",
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            self._add_edge(
                self.problem_key,
                "HAS_TARGET_PERIOD",
                period_key,
                {"amount": amount, "unit": unit, "sentence_idx": sentence_idx},
            )

    def _extract_question(self, sentence: str, sentence_idx: int) -> None:
        end_match = re.search(
            rf"\bhow\s+many\s+(?P<unit>[a-zA-Z]+)\s+did\s+"
            rf"(?P<person>{PERSON_PATTERN})\s+end\s+up\s+with",
            sentence,
            flags=re.IGNORECASE,
        )
        if end_match:
            person = _clean_name(end_match.group("person"))
            unit = _singular(end_match.group("unit"))
            final_key = self._ensure_node(
                "UnknownQuantity",
                f"Final {unit}",
                key_suffix=f"final_{unit}",
                properties={
                    "unit": unit,
                    "role": "final",
                    "unknown": True,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            person_key = self._person_key(person)
            self._add_edge(self.problem_key, "ASKS_FOR", final_key, {"sentence_idx": sentence_idx}, fact=False)
            if person_key:
                self._add_edge(final_key, "ABOUT", person_key, {"sentence_idx": sentence_idx}, fact=False)
            if self.initial_quantity_key:
                self._add_edge(final_key, "STARTS_FROM", self.initial_quantity_key, {"sentence_idx": sentence_idx})
            for decrease_key in self.decrease_keys:
                self._add_edge(final_key, "SUBTRACTS", decrease_key, {"sentence_idx": sentence_idx})
            for increase_key in self.increase_keys:
                self._add_edge(final_key, "ADDS", increase_key, {"sentence_idx": sentence_idx})
            return

        money_match = re.search(
            rf"\bhow\s+much\s+money\s+(?:has|have|did)\s+"
            rf"(?P<person>{PERSON_PATTERN}|he|she|they)",
            sentence,
            flags=re.IGNORECASE,
        )
        if money_match:
            raw_person = money_match.group("person")
            if raw_person.lower() in {"he", "she", "they"}:
                raw_person = self.primary_person
            total_key = self._ensure_node(
                "UnknownQuantity",
                "Total money spent",
                key_suffix="total_money_spent",
                properties={
                    "unit": "usd",
                    "role": "total_spent",
                    "unknown": True,
                    "sentence": sentence,
                    "sentence_idx": sentence_idx,
                },
            )
            person_key = self._person_key(raw_person)
            self._add_edge(self.problem_key, "ASKS_FOR", total_key, {"sentence_idx": sentence_idx}, fact=False)
            if person_key:
                self._add_edge(total_key, "ABOUT", person_key, {"sentence_idx": sentence_idx}, fact=False)


def _filtered_base_graph(
    base_nodes: Dict[str, Node],
    base_edges: List[Edge],
    *,
    problem_id: str,
    problem_text: str,
) -> Tuple[Dict[str, Node], List[Edge], List[str]]:
    nodes: Dict[str, Node] = {}
    for key, node in base_nodes.items():
        if node.label == "Class":
            continue
        props = dict(node.properties)
        props["view"] = "reasoning"
        nodes[key] = Node(key=key, label=node.label, name=node.name, properties=props)

    problem_key = node_key("Problem", problem_id)
    nodes.setdefault(
        problem_key,
        Node(
            key=problem_key,
            label="Problem",
            name=problem_id,
            properties={"text": normalize_text(problem_text), "view": "reasoning"},
        ),
    )

    edges = [
        edge
        for edge in base_edges
        if edge.rel_type not in TECHNICAL_RELATIONS
        and edge.source_key in nodes
        and edge.target_key in nodes
    ]
    sentences = [
        s.strip()
        for s in SENTENCE_SPLIT_RE.split(normalize_text(problem_text))
        if s.strip()
    ]
    return nodes, dedupe_edges(edges), sentences


def build_reasoning_graph(
    *,
    problem_text: str,
    problem_id: str,
    base_nodes: Dict[str, Node],
    base_edges: List[Edge],
) -> Tuple[Dict[str, Node], List[Edge], List[str]]:
    builder = ReasoningGraphBuilder(problem_id=problem_id, problem_text=problem_text)
    rule_nodes, rule_edges, rule_sentences = builder.build()

    if builder.fact_edges >= 2:
        return rule_nodes, rule_edges, rule_sentences

    nodes, edges, sentences = _filtered_base_graph(
        base_nodes,
        base_edges,
        problem_id=problem_id,
        problem_text=problem_text,
    )
    nodes.update(rule_nodes)
    edges.extend(rule_edges)
    return nodes, dedupe_edges(edges), sentences


DISPLAY_RELATIONS = {
    "ASKS_FOR",
    "BUYS",
    "FRACTION_OF",
    "HAS_QUANTITY",
    "HAS_RATE",
    "HAS_TARGET_PERIOD",
    "MULTIPLE_OF",
    "RECEIVES",
    "SPENDS",
    "STARTS_WITH",
}
DISPLAY_SKIP_LABELS = {"Activity", "Class", "PersonGroup"}


def _format_amount(value: object) -> Optional[str]:
    if not isinstance(value, (int, float)):
        return None
    return f"{float(value):g}"


def _display_node(node: Node) -> Optional[Node]:
    if node.label in DISPLAY_SKIP_LABELS:
        return None

    props = dict(node.properties)
    props["view"] = "display"
    name = node.name
    label = node.label

    if node.label == "Quantity":
        amount = _format_amount(props.get("amount"))
        unit = props.get("unit")
        role = props.get("role")
        if amount and unit:
            name = f"{amount} {unit}"
            if role == "initial":
                name = f"{name} initially"

    if node.label == "QuantityChange":
        direction = normalize_text(props.get("direction", ""))
        activity = normalize_text(props.get("activity", ""))
        unit = normalize_text(props.get("unit", ""))
        amount = _format_amount(props.get("amount"))
        numerator = _format_amount(props.get("numerator"))
        denominator = _format_amount(props.get("denominator"))
        multiplier = _format_amount(props.get("multiplier"))
        base_activity = normalize_text(props.get("base_activity", ""))

        if direction == "decrease":
            label = "Spend"
            if numerator and denominator and activity:
                name = f"{activity}: {numerator}/{denominator} of initial"
            elif amount and unit and activity:
                name = f"{activity}: {amount} {unit}"
            elif activity:
                name = f"{activity} spend"
        elif direction == "increase":
            label = "Receive"
            if multiplier and base_activity:
                name = f"Parents add: {multiplier} x {base_activity}"
            elif multiplier:
                name = f"Received: {multiplier}x"

    if node.label == "UnknownQuantity":
        label = "Question"

    return Node(key=node.key, label=label, name=name, properties=props)


def build_display_graph(
    *,
    problem_text: str,
    problem_id: str,
    base_nodes: Dict[str, Node],
    base_edges: List[Edge],
) -> Tuple[Dict[str, Node], List[Edge], List[str]]:
    reasoning_nodes, reasoning_edges, sentences = build_reasoning_graph(
        problem_text=problem_text,
        problem_id=problem_id,
        base_nodes=base_nodes,
        base_edges=base_edges,
    )

    nodes: Dict[str, Node] = {}
    for key, node in reasoning_nodes.items():
        display_node = _display_node(node)
        if display_node is not None:
            nodes[key] = display_node

    edges: List[Edge] = []
    for edge in reasoning_edges:
        if edge.rel_type not in DISPLAY_RELATIONS:
            continue
        if edge.source_key not in nodes or edge.target_key not in nodes:
            continue
        props = dict(edge.properties)
        props["_expand_quantity_node"] = False
        edges.append(Edge(edge.source_key, edge.target_key, edge.rel_type, props))

    return nodes, dedupe_edges(edges), sentences
