"""Reusable assembly and execution of the synchronous query pipeline."""

from pathlib import Path
from threading import Lock

from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from vehicle_specs.config import AppSettings
from vehicle_specs.extraction import (
    StructuredExtractor,
    create_openai_compatible_extractor,
)
from vehicle_specs.indexing import (
    FastEmbedDenseEmbeddings,
    FastEmbedSparseEmbeddings,
    IndexConfig,
    open_index,
)
from vehicle_specs.metrics import IN_FLIGHT, QUERIES, QUERY_SECONDS, VALIDATION
from vehicle_specs.pipeline import PipelineRun, VehicleSpecificationPipeline
from vehicle_specs.retrieval import (
    FastEmbedReranker,
    Reranker,
    RetrievalConfig,
    RetrievalFilters,
    VehicleSpecRetriever,
)


class QueryService:
    """Share retrieval models and allow inference requests to overlap."""

    def __init__(
        self,
        *,
        index_config: IndexConfig,
        retrieval_config: RetrievalConfig,
        extractor: StructuredExtractor,
        dense_embeddings: Embeddings,
        sparse_embeddings: SparseEmbeddings,
        reranker: Reranker | None = None,
        retry_extractor: StructuredExtractor | None = None,
    ) -> None:
        self._index_config = index_config
        self._retrieval_config = retrieval_config
        self._extractor = extractor
        self._retry_extractor = retry_extractor
        self._dense_embeddings = dense_embeddings
        self._sparse_embeddings = sparse_embeddings
        self._reranker = reranker
        self._retrieval_lock = Lock()

    def run(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> PipelineRun:
        """Retrieve evidence and send it to the inference server."""
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty")

        with IN_FLIGHT.track_inprogress(), QUERY_SECONDS.time():
            try:
                run = self._run(query, filters)
            except Exception:
                QUERIES.labels(status="error").inc()
                raise
            QUERIES.labels(status=run.response.status).inc()
            VALIDATION.labels(outcome=run.response.validation).inc()
            return run

    def _run(self, query: str, filters: RetrievalFilters | None) -> PipelineRun:
        # Protect shared FastEmbed models during retrieval and close the index
        # before calling vLLM so other requests can reach inference as well.
        with (
            self._retrieval_lock,
            open_index(
                self._index_config,
                dense_embeddings=self._dense_embeddings,
                sparse_embeddings=self._sparse_embeddings,
            ) as store,
        ):
            retriever = VehicleSpecRetriever(
                store,
                self._retrieval_config,
                reranker=self._reranker,
            )
            hits = retriever.retrieve(query, filters=filters)

        return VehicleSpecificationPipeline(
            retriever, self._extractor, self._retry_extractor
        ).extract(query, hits)


def create_query_service(
    settings: AppSettings | None = None,
    *,
    index_path: Path | None = None,
    manual_id: str | None = None,
    source_pdf: Path | None = None,
    retrieval_config: RetrievalConfig | None = None,
    rerank: bool = True,
) -> QueryService:
    """Build query components from environment settings and explicit overrides."""
    settings = settings or AppSettings()
    cache_dir = str(settings.model_cache_path)
    configured_reranker: Reranker | None = None
    if rerank:
        configured_reranker = FastEmbedReranker(
            model_name=settings.reranker_model,
            batch_size=settings.reranker_batch_size,
            cache_dir=cache_dir,
        )

    if retrieval_config is None:
        retrieval_config = settings.retrieval_config(
            context_k=settings.extraction_context_k,
        )

    extractor, retry_extractor = create_query_extractors(settings)
    return QueryService(
        index_config=settings.index_config(
            path=index_path, manual_id=manual_id, source_pdf=source_pdf
        ),
        retrieval_config=retrieval_config,
        extractor=extractor,
        retry_extractor=retry_extractor,
        dense_embeddings=FastEmbedDenseEmbeddings(
            model_name=settings.dense_model,
            batch_size=settings.embedding_batch_size,
            cache_dir=cache_dir,
        ),
        sparse_embeddings=FastEmbedSparseEmbeddings(
            model_name=settings.sparse_model,
            batch_size=settings.embedding_batch_size,
            cache_dir=cache_dir,
        ),
        reranker=configured_reranker,
    )


def create_query_extractors(
    settings: AppSettings,
) -> tuple[StructuredExtractor, StructuredExtractor]:
    """Build the normal extractor and its single-attempt evidence retry."""

    def create(*, strict_evidence: bool) -> StructuredExtractor:
        return create_openai_compatible_extractor(
            settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            max_output_tokens=settings.llm_max_output_tokens,
            request_timeout_seconds=settings.llm_request_timeout_seconds,
            strict_evidence=strict_evidence,
        )

    return create(strict_evidence=False), create(strict_evidence=True)
