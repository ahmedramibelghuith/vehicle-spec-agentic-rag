"""Deterministic validation of LLM claims against retrieved evidence."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vehicle_specs.retrieval import RetrievalHit

from .grounding import GroundingIssue, grounding_issues
from .models import CandidateExtraction, SpecificationResult

ValidationCode = Literal[
    "chunk_not_retrieved",
    "page_mismatch",
    "section_mismatch",
    "evidence_not_found",
    "component_mismatch",
    "qualifier_mismatch",
    "value_not_in_evidence",
    "unit_mismatch",
    "negated_claim",
]

_GROUNDING_MESSAGES: dict[GroundingIssue, str] = {
    "component_mismatch": "cited row or statement does not name the component",
    "qualifier_mismatch": "cited row or statement has a different applicability",
    "value_not_in_evidence": "value does not occur in the cited row or statement",
    "unit_mismatch": "a value is not printed with its claimed unit",
    "negated_claim": "the cited statement prohibits the claimed specification",
}


class ValidationIssue(BaseModel):
    """One reason an LLM-produced result cannot be trusted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result_index: int = Field(ge=0)
    chunk_id: str = Field(min_length=1)
    code: ValidationCode
    message: str = Field(min_length=1)


class EvidenceValidationError(ValueError):
    """Raised when any extracted claim lacks exact retrieved evidence."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(
            f"result {issue.result_index}: {issue.code}" for issue in self.issues
        )
        super().__init__(f"extraction evidence validation failed ({summary})")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _result_issues(
    result: SpecificationResult,
    result_index: int,
    retrieved_by_id: dict[str, RetrievalHit],
) -> list[ValidationIssue]:
    source = result.source
    hit = retrieved_by_id.get(source.chunk_id)
    if hit is None:
        return [
            ValidationIssue(
                result_index=result_index,
                chunk_id=source.chunk_id,
                code="chunk_not_retrieved",
                message="cited chunk was not supplied to the extraction model",
            )
        ]

    issues: list[ValidationIssue] = []
    page_text = hit.page_text.get(source.pdf_page)
    if page_text is None and not hit.page_text and hit.pdf_pages == (source.pdf_page,):
        page_text = hit.text
    if page_text is None:
        issues.append(
            ValidationIssue(
                result_index=result_index,
                chunk_id=source.chunk_id,
                code="page_mismatch",
                message=f"No page evidence is available for page {source.pdf_page}",
            )
        )
    if source.section_id != hit.section_id:
        issues.append(
            ValidationIssue(
                result_index=result_index,
                chunk_id=source.chunk_id,
                code="section_mismatch",
                message=(
                    f"section {source.section_id!r} does not match {hit.section_id!r}"
                ),
            )
        )

    if page_text is None:
        return issues
    normalized_evidence = _normalize_whitespace(source.evidence)
    normalized_chunk = _normalize_whitespace(page_text)
    evidence_found = normalized_evidence.casefold() in normalized_chunk.casefold()
    if not evidence_found:
        issues.append(
            ValidationIssue(
                result_index=result_index,
                chunk_id=source.chunk_id,
                code="evidence_not_found",
                message="evidence is not a contiguous excerpt of the cited page",
            )
        )
        return issues

    cited_hit = hit.model_copy(update={"text": page_text})
    issues.extend(
        ValidationIssue(
            result_index=result_index,
            chunk_id=source.chunk_id,
            code=code,
            message=_GROUNDING_MESSAGES[code],
        )
        for code in sorted(grounding_issues(result, cited_hit))
    )
    return issues


def validate_candidate(
    candidate: CandidateExtraction,
    hits: Sequence[RetrievalHit],
) -> CandidateExtraction:
    """Return the candidate unchanged only when every claim is grounded."""
    retrieved_by_id = {hit.chunk_id: hit for hit in hits}
    issues = [
        issue
        for result_index, result in enumerate(candidate.results)
        for issue in _result_issues(result, result_index, retrieved_by_id)
    ]
    if issues:
        raise EvidenceValidationError(issues)
    return candidate
