"""Synchronous retrieval, extraction, and validation orchestration."""

import logging
from collections.abc import Sequence
from math import tanh
from typing import Protocol

from langchain_core.exceptions import OutputParserException
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vehicle_specs.extraction import (
    EvidenceValidationError,
    ExtractionResponse,
    StructuredExtractor,
    assemble_table_evidence,
    complete_capacity_table_results,
    complete_dimension_table_results,
    complete_torque_table_results,
    normalize_candidate,
    normalize_table_fields,
    validate_candidate,
)
from vehicle_specs.extraction.models import CandidateExtraction, RetrievedEvidence
from vehicle_specs.retrieval import RetrievalFilters, RetrievalHit

LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = "1.7.0"


class Retriever(Protocol):
    """Minimal retrieval boundary required by the pipeline."""

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievalHit]: ...


class PipelineRun(BaseModel):
    """Public answer plus optional retrieval diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1)
    response: ExtractionResponse
    retrieved: tuple[RetrievalHit, ...]


def _ranking_score(
    candidate: CandidateExtraction, hits: Sequence[RetrievalHit]
) -> float:
    """Summarize passage ranking and repetition for diagnostics, not correctness."""
    scores: list[float] = []
    for result in candidate.results:
        evidence = " ".join(result.source.evidence.casefold().split())
        cited = next(hit for hit in hits if hit.chunk_id == result.source.chunk_id)
        rank_score = (
            (1 + tanh(cited.rerank_score / 2)) / 2
            if cited.rerank_score is not None
            else 1 / cited.rank
        )
        seen_pages = {(cited.source, page) for page in cited.pdf_pages}
        agreeing = 0
        for hit in hits:
            pages = {(hit.source, page) for page in hit.pdf_pages}
            if pages.isdisjoint(seen_pages) and evidence in (
                " ".join(hit.text.casefold().split())
            ):
                agreeing += 1
                seen_pages.update(pages)
        scores.append(0.8 * rank_score + 0.2 * min(agreeing, 2) / 2)
    return round(min(scores, default=0.0), 3)


class VehicleSpecificationPipeline:
    """Run retrieval and fail-closed structured specification extraction."""

    def __init__(
        self,
        retriever: Retriever,
        extractor: StructuredExtractor,
        retry_extractor: StructuredExtractor | None = None,
    ) -> None:
        self.retriever = retriever
        self.extractor = extractor
        self.retry_extractor = retry_extractor

    def run(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> PipelineRun:
        """Retrieve context, extract claims, then validate every citation."""
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty")

        hits = self.retriever.retrieve(query, filters=filters)
        return self.extract(query, hits)

    def extract(self, query: str, hits: Sequence[RetrievalHit]) -> PipelineRun:
        """Extract and validate a response from the retrieved evidence."""
        try:
            candidate = self._validated(self.extractor, query, hits)
        except EvidenceValidationError:
            if self.retry_extractor is None:
                raise
            response = self._retry(query, hits, self.retry_extractor)
        else:
            response = ExtractionResponse(
                **candidate.model_dump(),
                model_name=self.extractor.model_name,
                prompt_version=self.extractor.prompt_version,
                pipeline_version=PIPELINE_VERSION,
                ranking_score=_ranking_score(candidate, hits),
                validation="passed" if candidate.results else "not_applicable",
            )
        return PipelineRun(query=query, response=response, retrieved=tuple(hits))

    def _retry(
        self, query: str, hits: Sequence[RetrievalHit], extractor: StructuredExtractor
    ) -> ExtractionResponse:
        try:
            candidate = self._validated(extractor, query, hits)
        except (
            EvidenceValidationError,
            OpenAIError,
            OutputParserException,
            ValidationError,
        ) as error:
            LOGGER.info(
                "Strict evidence retry did not recover: %s", type(error).__name__
            )
        else:
            if candidate.results:
                return ExtractionResponse(
                    **candidate.model_dump(),
                    model_name=extractor.model_name,
                    prompt_version=extractor.prompt_version,
                    pipeline_version=PIPELINE_VERSION,
                    ranking_score=_ranking_score(candidate, hits),
                    validation="recovered",
                )

        return ExtractionResponse(
            status="unverified",
            model_name=extractor.model_name,
            prompt_version=extractor.prompt_version,
            pipeline_version=PIPELINE_VERSION,
            validation="unverified",
            retrieved_evidence=tuple(
                RetrievedEvidence(
                    chunk_id=hit.chunk_id,
                    source=hit.source,
                    pdf_pages=hit.pdf_pages,
                    section_id=hit.section_id,
                    text=hit.text,
                )
                for hit in hits
            ),
        )

    @staticmethod
    def _validated(
        extractor: StructuredExtractor, query: str, hits: Sequence[RetrievalHit]
    ) -> CandidateExtraction:
        candidate = extractor.extract(query, hits)
        candidate = complete_torque_table_results(candidate, hits, query)
        candidate = complete_capacity_table_results(candidate, hits, query)
        candidate = complete_dimension_table_results(candidate, hits, query)
        candidate = assemble_table_evidence(candidate, hits, query)
        candidate = normalize_table_fields(candidate, hits, query)
        candidate = normalize_candidate(candidate, hits, query)
        return validate_candidate(candidate, hits)

    def query(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> ExtractionResponse:
        """Return only the validated public answer."""
        return self.run(query, filters=filters).response
