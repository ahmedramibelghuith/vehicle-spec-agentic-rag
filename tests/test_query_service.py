from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from typing import Any, cast

import pytest
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

import vehicle_specs.query_service as service_module
from vehicle_specs.extraction import (
    CandidateExtraction,
    SourceEvidence,
    SpecificationResult,
)
from vehicle_specs.indexing import IndexConfig, PipelineVersions
from vehicle_specs.query_service import QueryService
from vehicle_specs.retrieval import RetrievalConfig, RetrievalFilters, RetrievalHit


def make_hit() -> RetrievalHit:
    return RetrievalHit(
        point_id=1,
        chunk_id="battery-monitoring-sensor-nut",
        text="Battery monitoring sensor nut 8 Nm",
        source="manual.pdf",
        kind="prose",
        pdf_pages=(42,),
        pipeline_versions=PipelineVersions(),
        section_id="414-01",
        section_title="Battery",
        rank=1,
        score=0.9,
        rerank_score=0.98,
    )


class FakeExtractor:
    model_name = "fake-model"
    prompt_version = "fake-prompt"

    def extract(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
    ) -> CandidateExtraction:
        assert query == "battery sensor nut torque"
        assert hits == [make_hit()]
        return CandidateExtraction(
            status="found",
            results=(
                SpecificationResult(
                    component="Battery monitoring sensor nut",
                    spec_type="torque",
                    value="8",
                    unit="Nm",
                    source=SourceEvidence(
                        chunk_id="battery-monitoring-sensor-nut",
                        pdf_page=42,
                        section_id="414-01",
                        evidence="Battery monitoring sensor nut 8 Nm",
                    ),
                ),
            ),
        )


class FakeRetriever:
    last_filters: RetrievalFilters | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievalHit]:
        type(self).last_filters = filters
        return [make_hit()]


def make_service(
    extractor: FakeExtractor | None = None,
    retry_extractor: FakeExtractor | None = None,
) -> QueryService:
    return QueryService(
        index_config=IndexConfig(
            path="unused",
            dense_model="fake-dense",
            sparse_model="fake-sparse",
        ),
        retrieval_config=RetrievalConfig(candidate_k=5, context_k=1),
        extractor=extractor or FakeExtractor(),
        retry_extractor=retry_extractor,
        dense_embeddings=cast(Embeddings, object()),
        sparse_embeddings=cast(SparseEmbeddings, object()),
    )


def test_query_service_runs_validated_pipeline_and_releases_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_state = {"opened": 0, "closed": 0}

    @contextmanager
    def fake_open_index(*args: Any, **kwargs: Any) -> Iterator[QdrantVectorStore]:
        index_state["opened"] += 1
        try:
            yield cast(QdrantVectorStore, object())
        finally:
            index_state["closed"] += 1

    monkeypatch.setattr(service_module, "open_index", fake_open_index)
    monkeypatch.setattr(service_module, "VehicleSpecRetriever", FakeRetriever)
    filters = RetrievalFilters(section_ids=("414-01",))

    run = make_service().run("  battery sensor nut torque  ", filters=filters)

    assert run.response.status == "found"
    assert run.response.results[0].value == "8"
    assert run.query == "battery sensor nut torque"
    assert FakeRetriever.last_filters == filters
    assert index_state == {"opened": 1, "closed": 1}


def test_query_service_rejects_blank_query_before_opening_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_open(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the index should not open for an empty query")

    monkeypatch.setattr(service_module, "open_index", unexpected_open)

    with pytest.raises(ValueError, match="query cannot be empty"):
        make_service().run("   ")


def test_inference_requests_overlap_after_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both_in_extraction = Barrier(2)
    open_indexes = 0

    @contextmanager
    def fake_open_index(*args: Any, **kwargs: Any) -> Iterator[QdrantVectorStore]:
        nonlocal open_indexes
        open_indexes += 1
        try:
            yield cast(QdrantVectorStore, object())
        finally:
            open_indexes -= 1

    class BatchableExtractor(FakeExtractor):
        def extract(
            self, query: str, hits: Sequence[RetrievalHit]
        ) -> CandidateExtraction:
            both_in_extraction.wait(timeout=5)
            assert open_indexes == 0
            return super().extract(query, hits)

    monkeypatch.setattr(service_module, "open_index", fake_open_index)
    monkeypatch.setattr(service_module, "VehicleSpecRetriever", FakeRetriever)
    service = make_service(BatchableExtractor())

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(service.run, ["battery sensor nut torque"] * 2))

    assert [run.response.status for run in runs] == ["found", "found"]


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_invalid_claim_retries_once_then_returns_only_supported_output(
    monkeypatch: pytest.MonkeyPatch, retry_succeeds: bool
) -> None:
    @contextmanager
    def fake_open_index(*args: Any, **kwargs: Any) -> Iterator[QdrantVectorStore]:
        yield cast(QdrantVectorStore, object())

    class UnsupportedExtractor(FakeExtractor):
        def extract(
            self, query: str, hits: Sequence[RetrievalHit]
        ) -> CandidateExtraction:
            candidate = super().extract(query, hits)
            unsupported = candidate.results[0].model_copy(update={"value": "999"})
            return candidate.model_copy(update={"results": (unsupported,)})

    class RetryExtractor(FakeExtractor):
        prompt_version = "fake-strict-prompt"
        calls = 0

        def extract(
            self, query: str, hits: Sequence[RetrievalHit]
        ) -> CandidateExtraction:
            self.calls += 1
            if retry_succeeds:
                return super().extract(query, hits)
            return UnsupportedExtractor().extract(query, hits)

    monkeypatch.setattr(service_module, "open_index", fake_open_index)
    monkeypatch.setattr(service_module, "VehicleSpecRetriever", FakeRetriever)
    retry = RetryExtractor()
    response = (
        make_service(UnsupportedExtractor(), retry)
        .run("battery sensor nut torque")
        .response
    )

    assert retry.calls == 1
    assert response.prompt_version == retry.prompt_version
    if retry_succeeds:
        assert response.validation == "recovered"
        assert response.results[0].value == "8"
        assert 0 < response.ranking_score < 1
    else:
        assert response.validation == "unverified"
        assert response.status == "unverified"
        assert response.clarification is None
        assert response.results == ()
        assert response.ranking_score == 0
        assert response.retrieved_evidence[0].text == make_hit().text
