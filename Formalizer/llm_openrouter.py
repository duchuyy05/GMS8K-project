#!/usr/bin/env python3
"""
OpenRouter client for structured extraction of math word problems.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class OpenRouterError(RuntimeError):
    pass


def _extract_json_object(text: str) -> Dict[str, Any]:
    candidate = text.strip()

    # Prefer fenced JSON blocks when present.
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, flags=re.DOTALL)
    if fenced_match:
        candidate = fenced_match.group(1).strip()

    # Fallback: find first plausible JSON object.
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise OpenRouterError("LLM response did not contain a JSON object.")
        candidate = candidate[start : end + 1]

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise OpenRouterError(f"Failed to decode JSON from LLM response: {exc}") from exc
    if not isinstance(data, dict):
        raise OpenRouterError("Structured output must be a JSON object.")
    return data


def _build_prompt(problem_text: str) -> str:
    return (
        "Extract the math problem into STRICT JSON only.\n"
        "No markdown, no explanations, only one JSON object.\n\n"
        "Schema:\n"
        "{\n"
        '  "entities": [\n'
        '    {"type":"Person|Item|Period|Problem","name":"string"}\n'
        "  ],\n"
        '  "facts": [\n'
        "    {\n"
        '      "relation":"HAS_QUANTITY|GAINS_QUANTITY|LOSES_QUANTITY|TRANSFER_TO|RATE_MULTIPLIER|UNIT_RATE|OWNS_ITEM|HAS_VALUE|VALUE_DECREASE_PER_PERIOD|ASKS_FOR|ASKS_WORTH_AFTER",\n'
        '      "source":{"type":"Person|Item|Period|Problem","name":"string"},\n'
        '      "target":{"type":"Person|Item|Period|Problem","name":"string"},\n'
        '      "value": number or null,\n'
        '      "unit":"string or null",\n'
        '      "period":"string or null",\n'
        '      "sentence":"string or null"\n'
        "    }\n"
        "  ],\n"
        '  "question": {\n'
        '    "relation":"ASKS_FOR|ASKS_WORTH_AFTER",\n'
        '    "source":{"type":"Person|Problem","name":"string"},\n'
        '    "target":{"type":"Item|Person|Period","name":"string"},\n'
        '    "value": number or null,\n'
        '    "unit":"string or null",\n'
        '    "period":"string or null",\n'
        '    "sentence":"string or null"\n'
        "  }\n"
        "}\n\n"
        "Rules:\n"
        "- Keep names short and canonical.\n"
        "- Put numeric facts in value whenever possible.\n"
        "- If unknown, use null.\n"
        "- Include question as the question object.\n\n"
        f"Problem:\n{problem_text.strip()}\n"
    )


def _build_constructed_text_prompt(problem_text: str) -> str:
    return (
        "Convert the math word problem into a strict line-based DSL.\n"
        "Return plain text only. No markdown fences.\n\n"
        "Line formats:\n"
        "ENTITY|<Label>|<Name>\n"
        "FACT|<Relation>|<SourceLabel>:<SourceName>|<TargetLabel>:<TargetName>|<Value>|<Unit>|<Period>\n"
        "QUESTION|<Relation>|<SourceLabel>:<SourceName>|<TargetLabel>:<TargetName>|<Value>|<Unit>|<Period>\n\n"
        "Allowed Label: Person, Item, Period, Problem\n"
        "Allowed Relation: HAS_QUANTITY, GAINS_QUANTITY, LOSES_QUANTITY, TRANSFER_TO, RATE_MULTIPLIER, UNIT_RATE, OWNS_ITEM, HAS_VALUE, VALUE_DECREASE_PER_PERIOD, ASKS_FOR, ASKS_WORTH_AFTER, LESS_THAN_BY, MORE_THAN_BY, TIMES_OF\n"
        "Use '-' for unknown Value/Unit/Period.\n"
        "Keep names short canonical.\n"
        "Always include at least one QUESTION line.\n\n"
        "Example:\n"
        "ENTITY|Person|An\n"
        "ENTITY|Person|Binh\n"
        "ENTITY|Item|Keo\n"
        "FACT|HAS_QUANTITY|Person:An|Item:Keo|50|keo|-\n"
        "FACT|LESS_THAN_BY|Person:Binh|Person:An|3|keo|-\n"
        "QUESTION|ASKS_FOR|Person:Binh|Item:Keo|-|-|-\n\n"
        f"Problem:\n{problem_text.strip()}\n"
    )


def _build_oop_prompt(problem_text: str) -> str:
    return (
        "Convert the math word problem into a strict JSON object model, like OOP.\n"
        "Return JSON only. No markdown, no explanations.\n\n"
        "This is a formalizer, not a solver. Encode stated facts and unresolved dependencies from the problem text.\n"
        "Do not compute the final answer. Do not create solution steps, formulas, derivations, or arithmetic plans.\n"
        "Never invent numeric intermediate states. A numeric amount is allowed only if that exact number appears in the problem text.\n\n"
        "Top-level schema:\n"
        "{\n"
        '  "compact": "short human-readable expression",\n'
        '  "classes": [\n'
        "    {\n"
        '      "name": "PascalCase class name",\n'
        '      "description": "short role in the problem",\n'
        '      "attributes": [\n'
        '        {"name": "attribute_name", "type": "number|string|boolean|object_ref|null", "description": "short"}\n'
        "      ]\n"
        "    }\n"
        "  ],\n"
        '  "objects": [\n'
        "    {\n"
        '      "id": "snake_case_unique_id",\n'
        '      "class": "PascalCase class name",\n'
        '      "name": "short display name",\n'
        '      "attributes": {"flat_key": "flat scalar value or list"}\n'
        "    }\n"
        "  ],\n"
        '  "relationships": [\n'
        "    {\n"
        '      "type": "UPPERCASE_RELATION_TYPE",\n'
        '      "source": "source_object_id",\n'
        '      "target": "target_object_id",\n'
        '      "attributes": {"value": 1, "unit": "item", "sentence": "source sentence"}\n'
        "    }\n"
        "  ],\n"
        '  "question": {\n'
        '    "id": "question_object_id",\n'
        '    "class": "Question",\n'
        '    "name": "short question name",\n'
        '    "asks": "what must be found",\n'
        '    "target": "object_id being asked for or null",\n'
        '    "attributes": {"flat_key": "flat scalar value or list"}\n'
        "  }\n"
        "}\n\n"
        "Rules:\n"
        "- Always include compact.\n"
        "- compact must be one short expression with no explanation, optimized for human debugging.\n"
        "- compact should use nested notation like target:20day(1day(Nancy(double_espresso($3),iced_coffee($2.5)))).\n"
        "- If the question asks after/for N days/weeks/months/years, compact root must be target:Nunit(...), e.g. target:20day(...).\n"
        "- If the problem describes a repeated daily pattern, compact should group it as 1day(Person(item($price),item($price))).\n"
        "- compact should prefer names, periods, prices, rates, quantities, and target. Avoid verbose labels.\n"
        "- Treat classes as reusable concepts, and objects as instances in this specific problem.\n"
        "- Include every explicit number as a Quantity, MoneyAmount, Fraction, Rate, TimePeriod, Count, or QuantityChange object.\n"
        "- Do not include computed intermediate amounts such as remaining counts after a fraction is removed, unless the exact number is stated in the text.\n"
        "- Use HAS_QUANTITY only for quantities explicitly stated in the problem text, not for quantities you computed.\n"
        "- For phrases like '2/5 of the remaining tabs', create a Quantity object such as remaining_after_first with role='remaining' and unknown=true, but do not assign an amount.\n"
        "- For comparison phrases like '50 more pens than notebooks' or '7 fewer apples than oranges', encode the stated difference and dependency; do not compute the larger/smaller quantity.\n"
        "- For rectangular dimensions like width/height/depth, keep each dimension's numeric value and unit. Do not compute volume; use a requested UnknownQuantity for volume or volume difference.\n"
        "- Represent the requested unknown as a Question object, not as a solved answer.\n"
        "- Prefer verifier-oriented objects: initial quantities, spent/lost/received changes, prices, rates, target periods, and unknown requested quantities.\n"
        "- For fractional phrases like 'a third of his tokens', create a QuantityChange with numerator, denominator, decimal_value, unit, and a FRACTION_OF edge to the base quantity.\n"
        "- For multiplicative dependency phrases like 'seven times as many tokens as he spent on Ski-ball', create a QuantityChange with multiplier and a MULTIPLE_OF edge to the referenced spent/lost change.\n"
        "- For final/end-up questions, create an UnknownQuantity object with role='final' and connect it to the actor with ABOUT or ASKS_FOR; do not compute its amount.\n"
        "- Dependency edges such as STARTS_WITH, SPENDS, RECEIVES, FRACTION_OF, MULTIPLE_OF, HAS_PRICE, HAS_RATE, HAS_TARGET_PERIOD, ASKS_FOR are allowed because they encode stated facts, not arithmetic work.\n"
        "- Do not use classes named ComputationStep, Solution, Answer, Derivation, or CalculationStep.\n"
        "- Do not use relationship types INPUT_TO, OUTPUTS, SOLVES, COMPUTES, CALCULATES, or DERIVES.\n"
        "- Keep relationship types uppercase with underscores, such as HAS_QUANTITY, COSTS, OCCURS_EVERY, HAS_PRICE, ASKS_FOR.\n"
        "- Object ids must be unique snake_case strings.\n"
        "- attributes must be flat JSON values; do not put nested objects inside attributes.\n"
        "- Use null only when genuinely unknown.\n\n"
        "Example:\n"
        "{\n"
        '  "compact": "target:20day(1day(Nancy(double_espresso($3),iced_coffee($2.5))))",\n'
        '  "classes": [\n'
        '    {"name":"Person","description":"Actor in the problem","attributes":[]},\n'
        '    {"name":"Item","description":"Thing counted or bought","attributes":[]},\n'
        '    {"name":"MoneyAmount","description":"Dollar amount","attributes":[{"name":"amount","type":"number","description":"numeric dollars"}]},\n'
        '    {"name":"Quantity","description":"Count of an item","attributes":[{"name":"amount","type":"number","description":"numeric count"}]},\n'
        '    {"name":"Question","description":"Unknown requested by the problem","attributes":[]}\n'
        "  ],\n"
        '  "objects": [\n'
        '    {"id":"an","class":"Person","name":"An","attributes":{}},\n'
        '    {"id":"binh","class":"Person","name":"Binh","attributes":{}},\n'
        '    {"id":"keo","class":"Item","name":"keo","attributes":{}},\n'
        '    {"id":"an_keo_50","class":"Quantity","name":"50 keo","attributes":{"amount":50,"unit":"keo"}},\n'
        '    {"id":"difference_3_keo","class":"Quantity","name":"3 keo less","attributes":{"amount":3,"unit":"keo","comparison":"less_than"}}\n'
        "  ],\n"
        '  "relationships": [\n'
        '    {"type":"HAS_QUANTITY","source":"an","target":"an_keo_50","attributes":{"sentence":"An has 50 candies."}},\n'
        '    {"type":"LESS_THAN_BY","source":"binh","target":"an","attributes":{"amount":3,"unit":"keo","sentence":"Binh has 3 fewer candies than An."}}\n'
        "  ],\n"
        '  "question": {"id":"question_binh_keo","class":"Question","name":"Binh candies?","asks":"how many candies Binh has","target":"binh","attributes":{"unit":"keo"}}\n'
        "}\n\n"
        "Verifier-oriented example for fractional/dependency problems:\n"
        "{\n"
        '  "compact": "final:Ryan(tokens(initial:36,spend:Pac-Man(1/3 initial),spend:Candy_Crush(1/4 initial),spend:Ski-ball(7),receive:parents(7*spend:Ski-ball)))",\n'
        '  "classes": [\n'
        '    {"name":"Person","description":"Actor in the problem","attributes":[]},\n'
        '    {"name":"PersonGroup","description":"Group of people","attributes":[]},\n'
        '    {"name":"Quantity","description":"Measured count","attributes":[{"name":"amount","type":"number","description":"numeric amount"},{"name":"unit","type":"string","description":"unit"}]},\n'
        '    {"name":"QuantityChange","description":"Increase or decrease of a quantity","attributes":[{"name":"direction","type":"string","description":"increase or decrease"},{"name":"amount","type":"number|null","description":"known amount"},{"name":"numerator","type":"number|null","description":"fraction numerator"},{"name":"denominator","type":"number|null","description":"fraction denominator"},{"name":"multiplier","type":"number|null","description":"multiplicative factor"}]},\n'
        '    {"name":"Activity","description":"Place or activity where a quantity is used","attributes":[]},\n'
        '    {"name":"UnknownQuantity","description":"Requested unknown quantity","attributes":[]}\n'
        "  ],\n"
        '  "objects": [\n'
        '    {"id":"ryan","class":"Person","name":"Ryan","attributes":{}},\n'
        '    {"id":"parents","class":"PersonGroup","name":"parents","attributes":{}},\n'
        '    {"id":"initial_tokens","class":"Quantity","name":"initial tokens","attributes":{"amount":36,"unit":"tokens","role":"initial"}},\n'
        '    {"id":"spent_pac_man","class":"QuantityChange","name":"spent on Pac-Man","attributes":{"direction":"decrease","unit":"tokens","numerator":1,"denominator":3,"decimal_value":0.3333333333}},\n'
        '    {"id":"spent_candy_crush","class":"QuantityChange","name":"spent on Candy Crush","attributes":{"direction":"decrease","unit":"tokens","numerator":1,"denominator":4,"decimal_value":0.25}},\n'
        '    {"id":"spent_ski_ball","class":"QuantityChange","name":"spent on Ski-ball","attributes":{"direction":"decrease","amount":7,"unit":"tokens"}},\n'
        '    {"id":"received_from_parents","class":"QuantityChange","name":"received from parents","attributes":{"direction":"increase","unit":"tokens","multiplier":7}},\n'
        '    {"id":"final_tokens","class":"UnknownQuantity","name":"final tokens","attributes":{"unit":"tokens","role":"final","unknown":true}}\n'
        "  ],\n"
        '  "relationships": [\n'
        '    {"type":"STARTS_WITH","source":"ryan","target":"initial_tokens","attributes":{"sentence":"Ryan started with 36 tokens at the arcade."}},\n'
        '    {"type":"SPENDS","source":"ryan","target":"spent_pac_man","attributes":{"sentence":"Ryan wasted a third of his tokens on Pac-Man."}},\n'
        '    {"type":"FRACTION_OF","source":"spent_pac_man","target":"initial_tokens","attributes":{"numerator":1,"denominator":3}},\n'
        '    {"type":"SPENDS","source":"ryan","target":"spent_candy_crush","attributes":{"sentence":"Ryan wasted a fourth of his tokens on Candy Crush."}},\n'
        '    {"type":"FRACTION_OF","source":"spent_candy_crush","target":"initial_tokens","attributes":{"numerator":1,"denominator":4}},\n'
        '    {"type":"SPENDS","source":"ryan","target":"spent_ski_ball","attributes":{"amount":7,"unit":"tokens","sentence":"Ryan wasted 7 on Ski-ball."}},\n'
        '    {"type":"RECEIVES","source":"ryan","target":"received_from_parents","attributes":{"sentence":"His parents bought him seven times as many tokens as he spent on Ski-ball."}},\n'
        '    {"type":"PROVIDES","source":"parents","target":"received_from_parents","attributes":{}},\n'
        '    {"type":"MULTIPLE_OF","source":"received_from_parents","target":"spent_ski_ball","attributes":{"multiplier":7}},\n'
        '    {"type":"ASKS_FOR","source":"ryan","target":"final_tokens","attributes":{"sentence":"How many tokens did Ryan end up with?"}}\n'
        "  ],\n"
        '  "question": {"id":"question_final_tokens","class":"Question","name":"final tokens?","asks":"how many tokens Ryan ended up with","target":"final_tokens","attributes":{"unit":"tokens"}}\n'
        "}\n\n"
        "Sequential remaining example: if a problem says '400 tabs, closes 1/4, then closes 2/5 of the remaining tabs', do not compute 300 or 180.\n"
        "Represent the remaining state without amount and point later fractions to it:\n"
        "{\n"
        '  "objects": [\n'
        '    {"id":"initial_tabs","class":"Quantity","name":"initial tabs","attributes":{"amount":400,"unit":"tabs","role":"initial"}},\n'
        '    {"id":"closed_first","class":"QuantityChange","name":"closed first","attributes":{"direction":"decrease","unit":"tabs","numerator":1,"denominator":4}},\n'
        '    {"id":"remaining_after_first","class":"Quantity","name":"remaining after first","attributes":{"unit":"tabs","role":"remaining","unknown":true}},\n'
        '    {"id":"closed_second","class":"QuantityChange","name":"closed second","attributes":{"direction":"decrease","unit":"tabs","numerator":2,"denominator":5}}\n'
        "  ],\n"
        '  "relationships": [\n'
        '    {"type":"FRACTION_OF","source":"closed_first","target":"initial_tabs","attributes":{"numerator":1,"denominator":4}},\n'
        '    {"type":"FRACTION_OF","source":"closed_second","target":"remaining_after_first","attributes":{"numerator":2,"denominator":5}}\n'
        "  ]\n"
        "}\n\n"
        f"Problem:\n{problem_text.strip()}\n"
    )


def _build_math_ir_prompt(problem_text: str) -> str:
    return (
        "Convert the GSM8K math word problem into executable Math IR JSON.\n"
        "Return JSON only. No markdown, no explanation.\n\n"
        "The Python runtime will compute the answer. Your job is to produce a correct operation graph.\n"
        "Use only constants stated or directly implied by words in the problem, such as half=0.5, third=1/3, percent conversion, feet-to-inches=12, minutes-to-hours=1/60.\n"
        "Do not include a prose solution. Do not include a final answer field unless it is a variable/step id in target.\n\n"
        "Schema:\n"
        "{\n"
        '  "version": "math_ir_v1",\n'
        '  "variables": [\n'
        '    {"id": "snake_case_id", "value": number, "unit": "string", "source": "short quote/paraphrase"}\n'
        "  ],\n"
        '  "steps": [\n'
        "    {\n"
        '      "id": "snake_case_id",\n'
        '      "op": "add|subtract|multiply|divide|abs_difference|percent_of|add_percent|subtract_percent|unit_convert|ceil|floor|round|max|min",\n'
        '      "args": ["id_or_number", "id_or_number"],\n'
        '      "source": "id",\n'
        '      "percent": number,\n'
        '      "factor": number,\n'
        '      "unit": "string",\n'
        '      "description": "short description"\n'
        "    }\n"
        "  ],\n"
        '  "target": "step_or_variable_id",\n'
        '  "answer_unit": "string"\n'
        "}\n\n"
        "Rules:\n"
        "- Variables are givens only. Do not put computed values in variables.\n"
        "- Every computed quantity must be a step.\n"
        "- Steps can depend on previous or later step ids; the runtime resolves dependencies.\n"
        "- Do not create placeholder variables or steps for unknowns, such as op='x' or args=['x']. Algebra must be solved into ordinary arithmetic steps.\n"
        "- For 'more than', use add. For 'fewer/less than', use subtract.\n"
        "- For 'of the remaining', create the previous remaining as a step and reference it.\n"
        "- For unknown initial amount problems, solve backward with divide/multiply/add/subtract steps.\n"
        "- If a known cost/amount is a fraction of an unknown remaining amount, first divide known_cost by the fraction to get that remaining amount, then add back earlier spending if needed.\n"
        "- For 'per month' and a full year, compute annual total as monthly_rate * 12 before subtracting available items.\n"
        "- For 'she/he and friends', the paid people include the actor plus friends. If the question asks friends invited, subtract 1 from the affordable people count.\n"
        "- For 'A has k more than n times B', compute n * B first, then add k. Do not add k before multiplying.\n"
        "- For 'A is n times as many as B' and A+B is a known total, compute B = total / (n + 1), then A = n * B.\n"
        "- For 'A is n times as many as B' and the question asks for A with total A+B, directly compute A = total * n / (n + 1); do not compute total / n and multiply back.\n"
        "- For sales revenue with two item types and a count ratio, include both revenue terms. Example: if small_count = 2 * large_count, small_price=4, large_price=12, total=120, solve small_count = total / (small_price + large_price / 2). Do not divide total revenue by only one item price.\n"
        "- For 'A is half as many as B' and A is known, compute B = A / 0.5.\n"
        "- For 'X is m times as old/older than Y' and X is known, compute Y = X / m.\n"
        "- For 'check/payment is a fraction of the new balance', compute new_balance = check_or_payment / fraction, then previous_balance = new_balance - check_or_payment.\n"
        "- For score lead problems, current_lead = initial_lead + leader_points - opponent_points. Keep the leader's lead as leader_total_minus_opponent_response, not the reverse.\n"
        "- If a discount applies only to people 18 or younger, count discounted people separately from full-price adults.\n"
        "- For conditional discounts like 'before the 25th', paying on the 25th does not satisfy 'before'; use the undiscounted price unless the text says paid before that day.\n"
        "- If half of a starting total is in group A and half in group B, and different fractions of both groups are eaten/used, compute the remaining fraction of the whole total and solve total = left / remaining_fraction.\n"
        "- For shared savings questions asking what each person saves per month, compute total monthly savings first, then divide by the number of people sharing it.\n"
        "- For road-trip fuel questions where distances are stated as one-way, double the one-way fuel/cost for the round trip unless the question explicitly asks one-way cost.\n"
        "- For item-count phrases like 'a sandwich ..., one for ..., and one for ...', count each mentioned item; that example is 3 sandwiches.\n"
        "- For grids, '4 rows of 6 squares' means 4 * 6 colored squares, not all squares in those rows, unless the text says all squares in those rows.\n"
        "- For overlapping categories such as pieces using silk, cashmere, and a blend of both, use overlap = silk_count + cashmere_count - total_pieces.\n"
        "- For age equations like 'Jerry is twice as old as he was 5 years ago', solve current_age = 2 * (current_age - 5); do not treat '5 years ago' as a numeric age.\n"
        "- For 'n fewer/less than m times that number', compute m * number - n.\n"
        "- For yearly traditions where age 15 was the second color/item and one is added each year, colors_at_age = 2 + (age - 15).\n"
        "- Never invent dummy unknown variables with values like 0 or 1. If an unknown must be solved, build algebraic steps using the known total and rates.\n"
        "- For money, use dollars. For counts, use items or the specific count unit.\n"
        "- For volume, choose one common unit and add conversion steps. If a volume problem mixes feet and inches, convert every dimension to inches and answer in cubic_inches.\n"
        "- If the answer requires rounding up/down, include ceil/floor explicitly.\n"
        "- All ids must be unique snake_case strings.\n\n"
        "Examples:\n"
        "{\n"
        '  "version": "math_ir_v1",\n'
        '  "variables": [\n'
        '    {"id":"notebooks","value":30,"unit":"notebooks","source":"30 notebooks"},\n'
        '    {"id":"extra_pens","value":50,"unit":"pens","source":"50 more pens than notebooks"}\n'
        "  ],\n"
        '  "steps": [\n'
        '    {"id":"pens","op":"add","args":["notebooks","extra_pens"],"unit":"pens","description":"pens are 50 more than notebooks"},\n'
        '    {"id":"total_items","op":"add","args":["notebooks","pens"],"unit":"items","description":"notebooks plus pens"}\n'
        "  ],\n"
        '  "target":"total_items",\n'
        '  "answer_unit":"items"\n'
        "}\n\n"
        "{\n"
        '  "version": "math_ir_v1",\n'
        '  "variables": [\n'
        '    {"id":"final_money","value":40,"unit":"dollars","source":"left with $40"},\n'
        '    {"id":"entertainment","value":20,"unit":"dollars","source":"spending $20"},\n'
        '    {"id":"after_food_remaining_ratio","value":0.40,"unit":"ratio","source":"spent 60%, so 40% remains"},\n'
        '    {"id":"after_phone_remaining_ratio","value":0.75,"unit":"ratio","source":"spent 25% of remainder, so 75% remains"}\n'
        "  ],\n"
        '  "steps": [\n'
        '    {"id":"before_entertainment","op":"add","args":["final_money","entertainment"],"unit":"dollars"},\n'
        '    {"id":"before_phone","op":"divide","args":["before_entertainment","after_phone_remaining_ratio"],"unit":"dollars"},\n'
        '    {"id":"initial_money","op":"divide","args":["before_phone","after_food_remaining_ratio"],"unit":"dollars"}\n'
        "  ],\n"
        '  "target":"initial_money",\n'
        '  "answer_unit":"dollars"\n'
        "}\n\n"
        "{\n"
        '  "version": "math_ir_v1",\n'
        '  "variables": [\n'
        '    {"id":"a_width_ft","value":1,"unit":"feet","source":"1 foot wide"},\n'
        '    {"id":"a_height_ft","value":2,"unit":"feet","source":"2 feet tall"},\n'
        '    {"id":"a_depth_ft","value":2,"unit":"feet","source":"2 feet deep"},\n'
        '    {"id":"b_width_in","value":16,"unit":"inches","source":"16 inches wide"},\n'
        '    {"id":"b_height_in","value":20,"unit":"inches","source":"20 inches tall"},\n'
        '    {"id":"b_depth_in","value":18,"unit":"inches","source":"18 inches deep"},\n'
        '    {"id":"feet_to_inches","value":12,"unit":"inches_per_foot","source":"1 foot = 12 inches"}\n'
        "  ],\n"
        '  "steps": [\n'
        '    {"id":"a_width_in","op":"multiply","args":["a_width_ft","feet_to_inches"],"unit":"inches"},\n'
        '    {"id":"a_height_in","op":"multiply","args":["a_height_ft","feet_to_inches"],"unit":"inches"},\n'
        '    {"id":"a_depth_in","op":"multiply","args":["a_depth_ft","feet_to_inches"],"unit":"inches"},\n'
        '    {"id":"a_volume","op":"multiply","args":["a_width_in","a_height_in","a_depth_in"],"unit":"cubic_inches"},\n'
        '    {"id":"b_volume","op":"multiply","args":["b_width_in","b_height_in","b_depth_in"],"unit":"cubic_inches"},\n'
        '    {"id":"volume_difference","op":"abs_difference","args":["a_volume","b_volume"],"unit":"cubic_inches"}\n'
        "  ],\n"
        '  "target":"volume_difference",\n'
        '  "answer_unit":"cubic_inches"\n'
        "}\n\n"
        f"Problem:\n{problem_text.strip()}\n"
    )


def _call_openrouter_text(
    *,
    prompt: str,
    api_key: str,
    model: str,
    timeout_sec: int = 90,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
    as_json_object: bool = False,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You convert math word problems into deterministic structured formats."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    if as_json_object:
        payload["response_format"] = {"type": "json_object"}

    request_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url="https://openrouter.ai/api/v1/chat/completions",
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **({"HTTP-Referer": site_url} if site_url else {}),
            **({"X-Title": app_name} if app_name else {}),
        },
        data=request_data,
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8")
        except Exception:
            body = "<unavailable>"
        raise OpenRouterError(
            f"OpenRouter HTTP error {exc.code}: {body}"
        ) from exc
    except urllib.error.URLError as exc:
        raise OpenRouterError(f"OpenRouter network error: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OpenRouterError(f"Invalid JSON from OpenRouter: {exc}") from exc

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenRouterError("OpenRouter response missing choices.")
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        text = ""
        for part in content:
            if isinstance(part, dict):
                text += str(part.get("text", ""))
            else:
                text += str(part)
    else:
        text = str(content or "")
    if not text.strip():
        raise OpenRouterError("OpenRouter response had empty content.")
    return text.strip()


def extract_structured_problem(
    problem_text: str,
    *,
    api_key: str,
    model: str,
    timeout_sec: int = 90,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not api_key:
        raise OpenRouterError("Missing OpenRouter API key.")
    if not model:
        raise OpenRouterError("Missing OpenRouter model name.")

    text = _call_openrouter_text(
        prompt=_build_prompt(problem_text),
        api_key=api_key,
        model=model,
        timeout_sec=timeout_sec,
        site_url=site_url,
        app_name=app_name,
        as_json_object=True,
    )

    structured = _extract_json_object(text)
    if "facts" not in structured:
        structured["facts"] = []
    if "entities" not in structured:
        structured["entities"] = []
    return structured


def extract_constructed_text(
    problem_text: str,
    *,
    api_key: str,
    model: str,
    timeout_sec: int = 90,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
) -> str:
    if not api_key:
        raise OpenRouterError("Missing OpenRouter API key.")
    if not model:
        raise OpenRouterError("Missing OpenRouter model name.")

    text = _call_openrouter_text(
        prompt=_build_constructed_text_prompt(problem_text),
        api_key=api_key,
        model=model,
        timeout_sec=timeout_sec,
        site_url=site_url,
        app_name=app_name,
        as_json_object=False,
    )
    # Strip accidental markdown fencing if model still adds it.
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    if not text:
        raise OpenRouterError("OpenRouter constructed text output is empty.")
    return text


def extract_oop_problem(
    problem_text: str,
    *,
    api_key: str,
    model: str,
    timeout_sec: int = 90,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not api_key:
        raise OpenRouterError("Missing OpenRouter API key.")
    if not model:
        raise OpenRouterError("Missing OpenRouter model name.")

    text = _call_openrouter_text(
        prompt=_build_oop_prompt(problem_text),
        api_key=api_key,
        model=model,
        timeout_sec=timeout_sec,
        site_url=site_url,
        app_name=app_name,
        as_json_object=True,
    )

    model_data = _extract_json_object(text)
    if "classes" not in model_data:
        model_data["classes"] = []
    if "objects" not in model_data:
        model_data["objects"] = []
    if "relationships" not in model_data:
        model_data["relationships"] = []
    return model_data


def extract_math_ir(
    problem_text: str,
    *,
    api_key: str,
    model: str,
    timeout_sec: int = 90,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not api_key:
        raise OpenRouterError("Missing OpenRouter API key.")
    if not model:
        raise OpenRouterError("Missing OpenRouter model name.")

    text = _call_openrouter_text(
        prompt=_build_math_ir_prompt(problem_text),
        api_key=api_key,
        model=model,
        timeout_sec=timeout_sec,
        site_url=site_url,
        app_name=app_name,
        as_json_object=True,
    )

    ir = _extract_json_object(text)
    if "version" not in ir:
        ir["version"] = "math_ir_v1"
    if "variables" not in ir:
        ir["variables"] = []
    if "steps" not in ir:
        ir["steps"] = []
    return ir
