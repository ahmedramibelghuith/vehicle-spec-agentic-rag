"""Check that one table row or prose clause supports a complete claim."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from vehicle_specs.retrieval import RetrievalHit

from .evidence import ResolvedTableRow, parse_table_rows
from .models import SpecificationResult

GroundingIssue = Literal[
    "component_mismatch",
    "qualifier_mismatch",
    "value_not_in_evidence",
    "unit_mismatch",
    "negated_claim",
]

_TOKEN = re.compile(r"[^\W_]+")
_AXIS_PAIRS = (
    frozenset({"front", "rear"}),
    frozenset({"left", "right"}),
    frozenset({"upper", "lower"}),
    frozenset({"inner", "outer"}),
)
_AXES = frozenset().union(*_AXIS_PAIRS)
_NEGATIONS = frozenset({"except", "non", "not", "without"})
_ARTICLES = frozenset(
    {"a", "an", "and", "at", "by", "for", "in", "is", "of", "on", "or", "the", "to"}
)
_COMPONENT_NOISE = _ARTICLES | {
    "capacity",
    "dimension",
    "material",
    "number",
    "part",
    "quantity",
    "spec",
    "specification",
    "tightening",
    "torque",
    "value",
    "with",
}
_QUALIFIER_NOISE = _ARTICLES | {
    "all",
    "equipped",
    "model",
    "only",
    "vehicle",
    "with",
}
# Words that can surround a measurement without naming the component it belongs to.
_CLAUSE_NOISE = _COMPONENT_NOISE | {
    "additional",
    "again",
    "apply",
    "are",
    "but",
    "final",
    "finally",
    "must",
    "should",
    "stage",
    "step",
    "then",
    "tighten",
    "use",
}
_GENERIC_HEADERS = frozenset(
    {"capacity", "description", "item", "name", "number", "specification", "value"}
)
_KNOWN_UNITS = (
    "%",
    "a",
    "bar",
    "cc",
    "cm",
    "deg",
    "degrees",
    "fl oz",
    "ft",
    "ft-lb",
    "ft-lbs",
    "g",
    "gal",
    "in",
    "in-lb",
    "in-lbs",
    "inch",
    "inches",
    "kg",
    "kpa",
    "l",
    "lb",
    "lb-ft",
    "lb-in",
    "lbs",
    "liter",
    "liters",
    "litre",
    "litres",
    "m",
    "ml",
    "mm",
    "mpa",
    "n",
    "n.m",
    "n·m",
    "nm",
    "oz",
    "pint",
    "pints",
    "psi",
    "pt",
    "qt",
    "quart",
    "quarts",
    "rpm",
    "v",
    "°",
    "°c",
    "°f",
)
_NUMBER = r"\d+(?:\s+\d+)?/\d+|\d[\d,]*(?:\.\d+)?"
_QUANTITY = rf"[+-]?(?:{_NUMBER})(?:\s*[-\u2013]\s*(?:{_NUMBER}))?"
_NUMERIC = re.compile(_QUANTITY)
_UNIT_END = r"(?!\w)(?![-/·]\w)"
_GROUP_JOIN = re.compile(r"[\s()\[\],/=\u2013\u2014-]*(?:or)?[\s(]*")
_GROUP_TAIL = re.compile(
    r"\)?(?:\s*\([^()\d]*\)|\s+(?:for|at|on)\s+[^,;]*?(?=[,;]|\s+and\s|$))"
)
_PART_LIKE = re.compile(
    r"(?<![\w-])(?=[\w-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*(?![\w-])", re.IGNORECASE
)
_SEGMENT_BREAK = re.compile(r"\s+[\u2014\u2013]\s+|;|<br\s*/?>")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?<=;)\s+")
_NEGATION = re.compile(
    r"\b(?:(?:do|does|did|must|should|shall|may|can|could|would|will|need)\s+not"
    r"|(?:do|does|did|must|should|ca|could|would|wo|need)n['\u2019]t"
    r"|cannot|never|avoid(?:ing)?|refrain(?:ing)?\s+from|under\s+no\s+circumstances"
    r"|prohibited|forbidden"
    r"|(?:is|are|was|were)(?:\s+not|n['\u2019]t)\s+"
    r"(?:to|the|tighten\w*|torqued?|recommended|permitted|allowed|acceptable)"
    r"|not\s+to\s+(?:be|exceed|tighten|torque|apply|use|fill))\b"
    # ``Do not, under any circumstances, tighten``
    r"(?:\s*,[^,]*,)?"
)
_NEGATED_VALUE = re.compile(
    r"\b(?:not|rather\s+than|instead\s+of)\s+(?:(?:at|to|with)\s+)?\(?$"
)
_REJECTED_VALUE = re.compile(
    r"(?:(?!\band\b)(?:[^,;:]|,(?=\d)))*?\b(?:"
    r"(?:is|are)(?:\s+not|n['\u2019]t)\s+"
    r"(?:the|to\s+be|allowed|permitted|acceptable|recommended|correct)"
    r"|(?:is|are)\s+(?:prohibited|forbidden|incorrect|wrong)"
    r"|(?:(?:must|should|shall|may|can)\s+(?:not|never)|cannot)\s+be\s+"
    r"(?:used|applied|exceeded))\b"
)
# An affirmative instruction that follows a negated one in the same sentence.
_NEGATION_END = re.compile(
    r",\s*(?:(?:and|then|always|instead)\s+)*"
    r"(?:re)?(?:tighten|torque|apply|install|use|set|fill|replace|adjust|add)\b"
    r"(?!\s*(?:,|or\b|and\b))"
    r"|\bbut\b|\bother\s+than\b"
    r"|\b(?:until|unless|before|without)\b.*\b(?:tighten|torqu|fill)(?:ed|ing)\b"
    r"|^\s+(?:be\s+)?re-?us(?:e|ed|ing)\b(?!\s+and\b)(?!.*\bor\b)"
)
_CONDITION = re.compile(r"\b(?:if|when|where|that|which)\b[^,;:]*$")
_OPEN_LINE = re.compile(r"(?:\b(?:a|an|and|be|for|not|of|or|the|to|with)|,)$", re.I)
_LIST_ITEM = re.compile(r"(?:[-•*]|\d+[.)]|\(?[a-z][.)])\s+", re.IGNORECASE)


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _token_list(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN.findall(text.casefold()):
        if len(token) > 4 and token.endswith("ies"):
            token = f"{token[:-3]}y"
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


def _tokens(*texts: str | None) -> set[str]:
    return {token for text in texts if text for token in _token_list(text)}


def component_tokens(text: str) -> set[str]:
    """Return the words that distinguish one named component from another."""
    return _tokens(text).difference(_COMPONENT_NOISE)


def component_fits_row(
    component: str, row: ResolvedTableRow, hit: RetrievalHit
) -> bool:
    """Reject a relabel when the claim names nothing here or fits another row better."""
    claimed = _tokens(component).difference(_ARTICLES)
    scope = _tokens(*row.cells, *row.header_cells, hit.section_title, hit.article_title)
    scope |= _tokens(_text_outside_tables(hit.text))
    if not claimed.intersection(scope):
        return False

    def score(candidate: ResolvedTableRow) -> int:
        return len(claimed.intersection(_tokens(*candidate.cells)))

    return score(row) >= max(map(score, parse_table_rows(hit.text)), default=0)


def _value_pattern(value: str, *, has_unit: bool) -> str:
    normalized = _normalize(value)
    escaped = re.escape(normalized)
    if not _NUMERIC.fullmatch(normalized):
        # Hyphens are part of identifiers: a shortened part number is a wrong one.
        return rf"(?<![\w-]){escaped}(?![\w-])"
    # Reject part of a longer number, fraction, or range.
    pattern = (
        rf"(?<![\w./+\-\u2013\u2212])(?<!\d,){escaped}"
        r"(?!\d)(?![.,/]\d)(?!\s*[-\u2013]\s*\d)"
    )
    return pattern if has_unit else rf"{pattern}(?!\w)"


def contains_value(text: str, value: str, *, has_unit: bool) -> bool:
    """Return whether text prints exactly this value, not part of another one."""
    return bool(re.search(_value_pattern(value, has_unit=has_unit), _normalize(text)))


def _unit_alternatives(units: Iterable[str]) -> str:
    ordered = sorted({_normalize(unit) for unit in units}, key=len, reverse=True)
    return "|".join(re.escape(unit) for unit in ordered)


def _header_unit(header: str) -> str | None:
    """Read the unit from headers such as ``Nm``, ``Torque (Nm)``, ``Torque, Nm``."""
    normalized = _normalize(header)
    bracketed = re.fullmatch(r"(.*?)\s*[(\[]([^()\[\]]+)[)\]]", normalized)
    if bracketed is not None:
        # ``Nm (lb-ft)`` governs two values, so neither can be assigned safely.
        return None if bracketed[1] in _KNOWN_UNITS else bracketed[2].strip()
    words = normalized.replace(",", " ").split()
    if not words or words[-1] in _GENERIC_HEADERS:
        return None
    return words[-1]


def _measurement_in_cell(text: str, value: str, unit: str | None, header: str) -> bool:
    normalized = _normalize(text)
    pattern = _value_pattern(value, has_unit=unit is not None)
    if unit is None:
        return bool(re.search(pattern, normalized))
    claimed = _normalize(unit)
    known = rf"\s*(?:{_unit_alternatives(_KNOWN_UNITS)}){_UNIT_END}"
    for match in re.finditer(pattern, normalized):
        following = normalized[match.end() :]
        if re.match(rf"\s*{re.escape(claimed)}{_UNIT_END}", following):
            return True
        # A unit printed beside the value overrides the column header.
        if not re.match(known, following) and _header_unit(header) == claimed:
            return True
    return False


def _component_issue(
    result: SpecificationResult, local: Sequence[str], context: set[str]
) -> GroundingIssue | None:
    """Compare component words with the claim's own row or clause, then its titles."""
    claimed = component_tokens(result.component)
    names = claimed.difference(_AXES)
    local_set = set(local)
    if not names.intersection(local_set) or not names <= local_set | context:
        return "component_mismatch"
    for pair in _AXIS_PAIRS:
        axes = claimed & pair
        if axes and not axes <= ((local_set & pair) or (context & pair)):
            return "qualifier_mismatch"

    # ``rear caliper bolt`` must not be reported as an unqualified caliper bolt.
    stated = claimed | _tokens(result.applicability) | context
    for previous, word in pairwise(local):
        if word in names and previous in _AXES and previous not in stated:
            return "qualifier_mismatch"
    return None


def _applicability_issue(
    applicability: str | None, local: set[str], context: set[str]
) -> GroundingIssue | None:
    claimed = _tokens(applicability).difference(_QUALIFIER_NOISE)
    if not claimed:
        return None
    support = local | context
    if bool(claimed & _NEGATIONS) != bool(local & _NEGATIONS) and not (
        claimed & _NEGATIONS and context & _NEGATIONS
    ):
        return "qualifier_mismatch"
    if not claimed - _AXES - _NEGATIONS <= support:
        return "qualifier_mismatch"
    for pair in _AXIS_PAIRS:
        axes = claimed & pair
        local_axes = local & pair
        if not axes or axes <= local_axes:
            continue
        # A section may scope a row whose product name mentions the other axis, such
        # as ``Rear Axle Lubricant`` in a front axle section.
        if context & pair != axes:
            return "qualifier_mismatch"
    return None


def _row_issues(
    result: SpecificationResult, row: ResolvedTableRow, context: set[str]
) -> list[set[GroundingIssue]]:
    """Check each printed occurrence of the value in one table row."""
    candidates: list[set[GroundingIssue]] = []
    headers = [
        row.header_cells[index] if index < len(row.header_cells) else ""
        for index in range(len(row.cells))
    ]
    row_words = [word for cell in row.cells for word in _token_list(cell)]
    scope = context | _tokens(*row.header_cells)

    for column, cell in enumerate(row.cells):
        segments = _SEGMENT_BREAK.split(cell)
        for segment in segments:
            if not contains_value(
                segment, result.value, has_unit=result.unit is not None
            ):
                continue
            issues: set[GroundingIssue] = set()
            printed = _normalize(segment)
            value = re.search(
                _value_pattern(result.value, has_unit=result.unit is not None), printed
            )
            if value and _is_negated(
                printed[: value.start()], printed[value.start() :]
            ):
                issues.add("negated_claim")
            if not _measurement_in_cell(
                segment, result.value, result.unit, headers[column]
            ):
                issues.add("unit_mismatch")
            for alternate in result.alternate_values:
                places = [(segment, headers[column])] + [
                    (other, headers[index])
                    for index, other in enumerate(row.cells)
                    if index != column
                ]
                if not any(
                    _measurement_in_cell(text, alternate.value, alternate.unit, header)
                    for text, header in places
                ):
                    issues.add("unit_mismatch")
            if issue := _component_issue(result, row_words, scope):
                issues.add(issue)
            other_cells = (text for i, text in enumerate(row.cells) if i != column)
            if issue := _applicability_issue(
                result.applicability, _tokens(segment, *other_cells), scope
            ):
                issues.add(issue)
            candidates.append(issues)
    return candidates


@dataclass(frozen=True)
class _Statement:
    text: str
    lead: str = ""
    # Unfinished text before this statement, such as ``Do not:`` or a wrapped line.
    opening: str = ""


def _prose_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("|")
    ]


def _text_outside_tables(text: str) -> str:
    return "\n".join(_prose_lines(text))


def _names_something(text: str) -> bool:
    without_values = re.sub(
        rf"(?:{_QUANTITY})\s*(?:{_unit_alternatives(_KNOWN_UNITS)}){_UNIT_END}",
        " ",
        _normalize(text),
    )
    words = _tokens(without_values) - _CLAUSE_NOISE - _AXES
    return any(not word.isdigit() for word in words)


def _unfinished(text: str) -> str:
    """Return the last sentence when it continues on the next line."""
    sentence = _SENTENCE_BREAK.split(text.strip())[-1]
    return "" if sentence.endswith((".", "!", "?", ";")) else sentence


def _is_negated(before: str, measured: str) -> bool:
    """Return whether the words around a measurement forbid or deny it."""
    before = _normalize(before) + " "
    if _NEGATED_VALUE.search(before) or _REJECTED_VALUE.match(_normalize(measured)):
        return True
    for negation in _NEGATION.finditer(before):
        scope = before[negation.end() :]
        # ``If the marks do not align, ...`` only negates the condition.
        if _CONDITION.search(before[: negation.start()]) and re.search("[,:]", scope):
            continue
        if not _NEGATION_END.search(scope):
            return True
    return False


def _statements(text: str) -> list[_Statement]:
    """Split prose into sentences and list items, keeping a list's lead-in."""
    statements: list[_Statement] = []
    lead = previous = unfinished = ""
    for line in _prose_lines(text):
        wrapped = not _LIST_ITEM.match(line) and (
            line[0].islower() or line[0].isdigit() or bool(_OPEN_LINE.search(previous))
        )
        if previous.endswith(":") or not _names_something(line):
            lead = lead if lead and _LIST_ITEM.match(previous) else previous
        elif not (lead and _LIST_ITEM.match(line)):
            lead = ""
        opening = unfinished if wrapped else _unfinished(lead)
        for part in filter(None, _SENTENCE_BREAK.split(line)):
            statements.append(_Statement(part, lead, opening))
            unfinished = _unfinished(f"{opening} {part}")
            opening = ""
        previous = line
    return statements


def _cited_statements(text: str, evidence: str) -> list[_Statement]:
    """Return the complete statements that the cited excerpt overlaps."""
    document = _normalize(text)
    excerpt = _normalize(evidence)
    spans: list[tuple[int, int]] = []
    start = document.find(excerpt)
    while start >= 0:
        spans.append((start, start + len(excerpt)))
        start = document.find(excerpt, start + 1)

    cited: list[_Statement] = []
    cursor = 0
    for statement in _statements(text):
        normalized = _normalize(statement.text)
        begin = document.find(normalized, cursor)
        if begin < 0:
            continue
        cursor = begin + len(normalized)
        if any(begin < stop and first < cursor for first, stop in spans):
            cited.append(statement)
    return cited


def _measurement_groups(
    text: str, result: SpecificationResult
) -> list[tuple[int, int]]:
    """Locate values, joining equivalents such as ``37 Nm (27 lb-ft)``."""
    if result.unit is None:
        spans = [
            match.span()
            for match in re.finditer(_value_pattern(result.value, has_unit=False), text)
        ]
        if result.spec_type == "part_number":
            named = _tokens(result.component)
            spans += [
                match.span()
                for match in _PART_LIKE.finditer(text)
                if len(match.group()) >= 5 and not _tokens(match.group()) <= named
            ]
    else:
        units = (
            *_KNOWN_UNITS,
            result.unit,
            *(alternate.unit for alternate in result.alternate_values),
        )
        measurement = (
            rf"(?<![\w./-])(?:{_QUANTITY})\s*"
            rf"(?:{_unit_alternatives(units)}){_UNIT_END}"
        )
        spans = [match.span() for match in re.finditer(measurement, text)]
        literal = _value_pattern(result.value, has_unit=True)
        unit = re.escape(_normalize(result.unit))
        spans += [
            match.span()
            for match in re.finditer(rf"{literal}\s*{unit}{_UNIT_END}", text)
        ]

    groups: list[tuple[int, int]] = []
    for start, end in sorted(set(spans)):
        if groups and (
            start < groups[-1][1]
            or (
                result.unit is not None
                and _GROUP_JOIN.fullmatch(text, groups[-1][1], start)
            )
        ):
            groups[-1] = (groups[-1][0], max(end, groups[-1][1]))
        else:
            groups.append((start, end))

    extended: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(groups):
        limit = groups[index + 1][0] if index + 1 < len(groups) else len(text)
        tail = _GROUP_TAIL.match(text, end, limit)
        extended.append((start, tail.end() if tail else end))
    return extended


def _clauses(
    statement: _Statement, result: SpecificationResult
) -> list[tuple[int, str, list[str]]]:
    """Pair each value and its position with the words describing it."""
    text = _normalize(statement.text)
    groups = _measurement_groups(text, result)
    if len(groups) < 2:
        words = _token_list(text)
        if not _names_something(text):
            words = _token_list(statement.lead) + words
        value = _value_pattern(result.value, has_unit=result.unit is not None)
        match = re.search(value, text)
        start = groups[0][0] if groups else match.start() if match else 0
        return [(start, text, words)]

    value_first = not _names_something(text[: groups[0][0]]) and not statement.lead
    clauses: list[tuple[int, str, list[str]]] = []
    inherited = _token_list(statement.lead)
    for index, (start, end) in enumerate(groups):
        if value_first:
            stop = groups[index + 1][0] if index + 1 < len(groups) else len(text)
            description = text[start:stop]
        else:
            description = text[groups[index - 1][1] if index else 0 : end]
        words = _token_list(description)
        if not _names_something(description):
            words = [word for word in inherited if word not in _AXES] + words
        inherited = words
        clauses.append((start, text[start:end], words))
    return clauses


def _clause_issues(
    result: SpecificationResult, statement: _Statement, context: set[str]
) -> list[set[GroundingIssue]]:
    candidates: list[set[GroundingIssue]] = []
    scope = context | _tokens(statement.lead)
    text = _normalize(statement.text)
    for start, measured, words in _clauses(statement, result):
        if not contains_value(measured, result.value, has_unit=result.unit is not None):
            continue
        issues: set[GroundingIssue] = set()
        if _is_negated(f"{statement.opening} {text[:start]}", text[start:]):
            issues.add("negated_claim")
        claims = [(result.value, result.unit)] + [
            (alternate.value, alternate.unit) for alternate in result.alternate_values
        ]
        if not all(
            _measurement_in_cell(measured, value, unit, "") for value, unit in claims
        ):
            issues.add("unit_mismatch")
        if issue := _component_issue(result, words, scope):
            issues.add(issue)
        if issue := _applicability_issue(result.applicability, set(words), scope):
            issues.add(issue)
        candidates.append(issues)
    return candidates


def _cited_rows(
    rows: Sequence[ResolvedTableRow], evidence: str
) -> list[ResolvedTableRow]:
    excerpt = _normalize(evidence)
    # A canonical citation runs from the header to the cited row, which comes last.
    exact = [row for row in rows if _normalize(row.citation_span) == excerpt]
    if exact:
        return exact
    return [
        row
        for row in rows
        if _normalize(row.row_text) in excerpt or excerpt in _normalize(row.row_text)
    ]


def grounding_issues(
    result: SpecificationResult, hit: RetrievalHit
) -> set[GroundingIssue]:
    """Require one row or clause to support component, scope, value, and unit."""
    context = _tokens(hit.section_title, hit.article_title)
    evidence = result.source.evidence
    if not contains_value(evidence, result.value, has_unit=result.unit is not None):
        return {"value_not_in_evidence"}

    rows = _cited_rows(parse_table_rows(hit.text), evidence)
    if rows:
        context |= _tokens(_text_outside_tables(hit.text))
        candidates = [
            issues for row in rows for issues in _row_issues(result, row, context)
        ]
    else:
        candidates = [
            issues
            for statement in _cited_statements(hit.text, evidence)
            for issues in _clause_issues(result, statement, context)
        ]
    return min(candidates, key=len, default={"value_not_in_evidence"})
