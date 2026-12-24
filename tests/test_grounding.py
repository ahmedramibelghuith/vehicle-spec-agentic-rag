"""Component, scope, value, and unit must be supported together."""

import pytest

from vehicle_specs.extraction import (
    AlternateValue,
    CandidateExtraction,
    EvidenceValidationError,
    SourceEvidence,
    SpecificationResult,
    validate_candidate,
)
from vehicle_specs.indexing import PipelineVersions
from vehicle_specs.pipeline import VehicleSpecificationPipeline
from vehicle_specs.retrieval import RetrievalHit

PROSE = "Tighten the caliper bolt to 37 Nm (27 lb-ft). Tighten the hub nut to 250 Nm."
TABLE = (
    "Torque Specifications\n"
    "| Description | Nm | lb-ft |\n"
    "| --- | --- | --- |\n"
    "| Front caliper guide pin bolt | 37 | 27 |\n"
    "| Rear caliper guide pin bolt | 33 | 24 |\n"
    "| Wheel hub nut | 250 | 184 |"
)


def make_hit(text: str, *, section_title: str = "Wheel Service") -> RetrievalHit:
    return RetrievalHit(
        point_id=1,
        chunk_id="chunk",
        text=text,
        source="manual.pdf",
        kind="table" if "| --- |" in text else "prose",
        pdf_pages=(1,),
        pipeline_versions=PipelineVersions(),
        section_id="100-01",
        section_title=section_title,
        rank=1,
        score=1.0,
    )


def claim(
    component: str,
    value: str,
    unit: str | None = "Nm",
    *,
    evidence: str,
    applicability: str | None = None,
    alternate: tuple[str, str] | None = None,
    spec_type: str = "torque",
) -> CandidateExtraction:
    result = SpecificationResult(
        component=component,
        spec_type=spec_type,
        value=value,
        unit=unit,
        applicability=applicability,
        alternate_values=(
            (AlternateValue(value=alternate[0], unit=alternate[1]),)
            if alternate
            else ()
        ),
        source=SourceEvidence(
            chunk_id="chunk", pdf_page=1, section_id="100-01", evidence=evidence
        ),
    )
    return CandidateExtraction(status="found", results=(result,))


def codes(candidate: CandidateExtraction, hit: RetrievalHit) -> set[str]:
    try:
        validate_candidate(candidate, [hit])
    except EvidenceValidationError as error:
        return {issue.code for issue in error.issues}
    return set()


@pytest.mark.parametrize(
    ("component", "value", "unit", "expected"),
    [
        ("hub nut", "250", "Nm", set()),
        ("Caliper bolts", "37", "Nm", set()),
        ("caliper bolt", "27", "lb-ft", set()),
        ("hub nut", "37", "Nm", {"component_mismatch"}),
        ("spark plug", "250", "Nm", {"component_mismatch"}),
        ("hub nut", "250", "lb-ft", {"unit_mismatch"}),
        ("caliper bolt", "37", "lb-ft", {"unit_mismatch"}),
        ("hub nut", "25", "Nm", {"value_not_in_evidence"}),
        ("torque specification", "250", "Nm", {"component_mismatch"}),
    ],
)
def test_prose_requires_one_statement(
    component: str, value: str, unit: str, expected: set[str]
) -> None:
    candidate = claim(component, value, unit, evidence=PROSE)
    assert codes(candidate, make_hit(PROSE)) == expected


@pytest.mark.parametrize(
    ("text", "component", "value", "applicability", "valid"),
    [
        ("Tighten the caliper bolt to 37 Nm and the hub nut to 250 Nm.",
         "hub nut", "250", None, True),
        ("Tighten the caliper bolt to 37 Nm and the hub nut to 250 Nm.",
         "hub nut", "37", None, False),
        ("Apply 37 Nm to the caliper bolt and 250 Nm to the hub nut.",
         "hub nut", "250", None, True),
        ("Apply 37 Nm to the caliper bolt and 250 Nm to the hub nut.",
         "caliper bolt", "250", None, False),
        ("Tighten the hub nut to 40 Nm, then to 90 Nm.", "hub nut", "90", None, True),
        ("Caliper bolt: 37 Nm for the front and 33 Nm for the rear.",
         "caliper bolt", "33", "Rear", True),
        ("Caliper bolt: 37 Nm for the front and 33 Nm for the rear.",
         "caliper bolt", "33", "Front", False),
        ("Caliper bolt torque is 37 Nm (front) and 33 Nm (rear).",
         "caliper bolt", "33", "Front", False),
        ("Tighten the rear caliper bolt to 33 Nm.", "caliper bolt", "33", None, False),
        ("Tighten the rear caliper bolt to 33 Nm.",
         "front caliper bolt", "33", None, False),
        ("Tighten the hub nut:\n- Stage 1: 40 Nm\n- Stage 2: 90 Nm",
         "hub nut", "90", None, True),
        ("Tighten the hub nut to 37-45 Nm.", "hub nut", "37-45", None, True),
        ("Tighten the hub nut to 37-45 Nm.", "hub nut", "37", None, False),
        ("Tighten the hub nut to 37-45 Nm.", "hub nut", "45", None, False),
        ("Tighten the hub nut to 1,250 Nm.", "hub nut", "250", None, False),
    ],
)  # fmt: skip
def test_prose_binds_each_value_to_its_own_component_and_scope(
    text: str, component: str, value: str, applicability: str | None, valid: bool
) -> None:
    candidate = claim(component, value, evidence=text, applicability=applicability)
    assert (codes(candidate, make_hit(text)) == set()) is valid


def test_partial_excerpt_is_judged_by_its_complete_statement() -> None:
    text = "Tighten the rear caliper bolt to 33 Nm."
    candidate = claim("caliper bolt", "33", evidence="caliper bolt to 33 Nm")
    assert codes(candidate, make_hit(text)) == {"qualifier_mismatch"}


ROWS = TABLE.splitlines()[3:]


@pytest.mark.parametrize(
    ("component", "value", "unit", "alternate", "row", "expected"),
    [
        ("Wheel hub nut", "250", "Nm", ("184", "lb-ft"), 2, set()),
        ("Wheel hub nut", "184", "lb-ft", None, 2, set()),
        ("Wheel hub nut", "250", "lb-ft", None, 2, {"unit_mismatch"}),
        ("Wheel hub nut", "250", "Nm", ("184", "Nm"), 2, {"unit_mismatch"}),
        ("Spark plug", "250", "Nm", None, 2, {"component_mismatch"}),
        ("Wheel hub nut", "33", "Nm", None, 1, {"component_mismatch"}),
        ("Front caliper guide pin bolt", "33", "Nm", None, 1, {"qualifier_mismatch"}),
        ("Caliper guide pin bolt", "33", "Nm", None, 1, {"qualifier_mismatch"}),
    ],
)
def test_table_requires_matching_row_and_unit_column(
    component: str,
    value: str,
    unit: str,
    alternate: tuple[str, str] | None,
    row: int,
    expected: set[str],
) -> None:
    candidate = claim(component, value, unit, evidence=ROWS[row], alternate=alternate)
    assert codes(candidate, make_hit(TABLE)) == expected


@pytest.mark.parametrize(
    ("value", "applicability", "valid"),
    [
        ("2.60", "ELD only", True),
        ("2.48", "Non Traction-Lok equipped", True),
        ("2.60", "Non Traction-Lok equipped", False),
        ("2.48", "ELD only", False),
        ("2.48", "Traction-Lok equipped", False),
    ],
)
def test_table_variant_stays_attached_to_its_value(
    value: str, applicability: str, valid: bool
) -> None:
    row = (
        "| Axle lubricant | 2.84L (6.0 pt) — ELD only 2.60L (5.5 pt) — "
        "Non Traction-Lok equipped 2.48L (5.25 pt) |"
    )
    candidate = claim(
        "Axle lubricant",
        value,
        "L",
        evidence=row,
        applicability=applicability,
        spec_type="capacity",
    )
    hit = make_hit(f"| Item | Fill Capacity |\n| --- | --- |\n{row}")
    assert (codes(candidate, hit) == set()) is valid


@pytest.mark.parametrize(
    ("header", "unit", "valid"),
    [
        ("Torque (Nm)", "Nm", True),
        ("Torque, Nm", "Nm", True),
        ("Nm (lb-ft)", "lb-ft", False),
        ("Specification", "Nm", False),
    ],
)
def test_table_header_units(header: str, unit: str, valid: bool) -> None:
    hit = make_hit(f"| Item | {header} |\n| --- | --- |\n| Hub nut | 250 |")
    candidate = claim("Hub nut", "250", unit, evidence="| Hub nut | 250 |")
    assert (codes(candidate, hit) == set()) is valid


@pytest.mark.parametrize(
    ("component", "value", "valid"),
    [
        ("Sensor carrier", "DEMO-EC-42", True),
        ("Sensor carrier", "DEMO-EC", False),
        ("Sensor bracket", "DEMO-EC-42", False),
        ("Sensor bracket", "DEMO-BR-07", True),
    ],
)
def test_part_numbers_are_whole_and_bound_to_their_part(
    component: str, value: str, valid: bool
) -> None:
    text = "Sensor carrier part number DEMO-EC-42, sensor bracket DEMO-BR-07."
    candidate = claim(component, value, None, evidence=text, spec_type="part_number")
    assert (codes(candidate, make_hit(text)) == set()) is valid


class FixedExtractor:
    model_name = "fake"
    prompt_version = "fake"

    def __init__(self, candidate: CandidateExtraction) -> None:
        self.candidate = candidate

    def extract(self, query: str, hits: object) -> CandidateExtraction:
        return self.candidate


class FixedRetriever:
    def __init__(self, text: str) -> None:
        self.text = text

    def retrieve(self, query: str, *, filters: object = None) -> list[RetrievalHit]:
        return [make_hit(self.text)]


@pytest.mark.parametrize(
    ("component", "value", "row"),
    [
        ("Front caliper guide pin bolt", "33", 1),
        ("Wheel hub nut", "37", 0),
        ("Spark plug", "250", 2),
    ],
)
def test_pipeline_does_not_relabel_a_claim_taken_from_another_row(
    component: str, value: str, row: int
) -> None:
    pipeline = VehicleSpecificationPipeline(
        FixedRetriever(TABLE),
        FixedExtractor(claim(component, value, evidence=ROWS[row])),
    )
    with pytest.raises(EvidenceValidationError):
        pipeline.run("What is the value?")


def test_pipeline_keeps_a_printed_range_whole() -> None:
    table = (
        "Torque Specifications\n| Item | Nm |\n| --- | --- |\n| Wheel hub nut | 37-45 |"
    )
    pipeline = VehicleSpecificationPipeline(
        FixedRetriever(table), FixedExtractor(CandidateExtraction(status="not_found"))
    )
    response = pipeline.run("wheel hub nut torque").response
    assert [result.value for result in response.results] == ["37-45"]


@pytest.mark.parametrize(
    "wording", ["Do not tighten", "Never tighten", "You must not tighten"]
)
def test_negative_instruction_does_not_support_positive_spec(wording: str) -> None:
    text = f"{wording} the demo nut to 17 Nm."
    candidate = claim("demo nut", "17", evidence="demo nut to 17 Nm")
    assert codes(candidate, make_hit(text)) == {"negated_claim"}


def test_adjacent_warning_does_not_invalidate_positive_spec() -> None:
    text = "Do not reuse the demo nut. Tighten the demo nut to 17 Nm."
    candidate = claim("demo nut", "17", evidence=text)
    assert not codes(candidate, make_hit(text))


@pytest.mark.parametrize(
    "text",
    [
        "The hub nut should not be tightened to 250 Nm.",
        "The hub nut cannot be tightened to 250 Nm.",
        "The hub nut can't be tightened to 250 Nm.",
        "Don\u2019t tighten the hub nut to 250 Nm.",
        "The hub nut is not to be tightened to 250 Nm.",
        "Avoid tightening the hub nut to 250 Nm.",
        "Under no circumstances tighten the hub nut to 250 Nm.",
        "Do not, under any circumstances, tighten the hub nut to 250 Nm.",
        "It is forbidden to tighten the hub nut to 250 Nm.",
        "Do not exceed 250 Nm on the hub nut.",
        "The hub nut torque is not 250 Nm.",
        "Tighten the hub nut to 200 Nm, not 250 Nm.",
        "Tighten the hub nut to 200 Nm instead of 250 Nm.",
        "250 Nm is not the hub nut torque.",
        "250 Nm for the hub nut is not allowed.",
        "Do not tighten the caliper bolt to 37 Nm or the hub nut to 250 Nm.",
        "Do not loosen, tighten, or torque the hub nut to 250 Nm.",
        "Do not reuse the washer or tighten the hub nut to 250 Nm.",
        "When servicing, do not tighten the hub nut to 250 Nm.",
        "Do not:\n- Tighten the caliper bolt to 37 Nm\n- Tighten the hub nut to 250 Nm",
        "Do not tighten the hub nut\nto 250 Nm.",
        "Do not tighten the\nhub nut to 250 Nm.",
    ],
)
def test_negated_wording_is_rejected(text: str) -> None:
    candidate = claim("hub nut", "250", evidence=text)
    assert "negated_claim" in codes(candidate, make_hit(text))


@pytest.mark.parametrize(
    "text",
    [
        "Do not reuse the hub nut; tighten the new hub nut to 250 Nm.",
        "Do not reuse the hub nut, and tighten the new hub nut to 250 Nm.",
        "Do not use air tools, then tighten the hub nut to 250 Nm.",
        "If the marks do not align, tighten the hub nut to 250 Nm.",
        "If the marks do not align:\n- Tighten the hub nut to 250 Nm",
        "Do not drive the vehicle until the hub nut is tightened to 250 Nm.",
        "Do not lower the vehicle without tightening the hub nut to 250 Nm.",
        "Do not tighten the hub nut to 200 Nm but to 250 Nm.",
        "Tighten the hub nut to 250 Nm, not 200 Nm.",
        "Tighten the hub nut to 250 Nm and do not reuse the cotter pin.",
        "Tighten the hub nut to 250 Nm. The hub nut must not be reused.",
        "Do not reuse the cotter pin.\nTighten the hub nut to 250 Nm.",
        "Do not reuse the cotter pin\nTighten the hub nut to 250 Nm.",
        "Hub nut, vehicles not equipped with ABS: 250 Nm.",
    ],
)
def test_unrelated_negation_keeps_a_valid_spec(text: str) -> None:
    candidate = claim("hub nut", "250", evidence=text)
    assert not codes(candidate, make_hit(text))


def test_negated_table_cell_is_rejected() -> None:
    row = "| Hub nut | Do not tighten to 250 Nm |"
    hit = make_hit(f"| Item | Instruction |\n| --- | --- |\n{row}")
    assert codes(claim("Hub nut", "250", evidence=row), hit) == {"negated_claim"}


def test_quote_must_be_on_the_cited_page() -> None:
    page_one = "Tighten the demo nut to 17 Nm."
    page_two = "Tighten the demo clip to 23 Nm."
    hit = make_hit(f"{page_one}\n\n{page_two}").model_copy(
        update={"pdf_pages": (1, 2), "page_text": {1: page_one, 2: page_two}}
    )
    correct = claim("demo nut", "17", evidence=page_one)
    assert not codes(correct, hit)

    result = correct.results[0]
    wrong_source = result.source.model_copy(update={"pdf_page": 2})
    wrong = correct.model_copy(
        update={"results": (result.model_copy(update={"source": wrong_source}),)}
    )
    assert codes(wrong, hit) == {"evidence_not_found"}
    assert codes(correct, hit.model_copy(update={"page_text": {}})) == {"page_mismatch"}
