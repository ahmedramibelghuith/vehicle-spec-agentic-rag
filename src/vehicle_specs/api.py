"""HTTP entry point for the shared vehicle specification query service."""

from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from openai import OpenAIError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client.http.exceptions import ApiException

from vehicle_specs.catalog import ManualCatalog, VehicleManual, load_catalog
from vehicle_specs.config import AppSettings
from vehicle_specs.extraction import ExtractionResponse
from vehicle_specs.indexing import (
    IndexCompatibilityError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from vehicle_specs.official_search import (
    OfficialSearchUnavailable,
    SourceSearchRequest,
    SourceSearchResult,
    search_official_sources,
)
from vehicle_specs.query_service import QueryService, create_query_service
from vehicle_specs.retrieval import RetrievalFilters


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=4096)
    manual_id: str | None = Field(default=None, min_length=1)
    filters: RetrievalFilters | None = None


class ManualSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    make: str
    model: str
    year: int
    variant: str | None


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create the API and reuse a query service for each selected manual."""
    settings = settings or AppSettings()
    app = FastAPI(title="Vehicle Specification API")
    services: dict[VehicleManual | None, QueryService] = {}
    service_lock = Lock()

    def catalog() -> ManualCatalog:
        try:
            return load_catalog(settings.catalog_path)
        except (OSError, ValueError) as error:
            raise HTTPException(
                503, "The manual catalog could not be loaded."
            ) from error

    def service_for(manual: VehicleManual | None) -> QueryService:
        with service_lock:
            if manual not in services:
                services[manual] = create_query_service(
                    settings,
                    index_path=manual.index_path(settings.index_path)
                    if manual
                    else None,
                    manual_id=manual.id if manual else None,
                    source_pdf=manual.pdf if manual else None,
                )
            return services[manual]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/manuals")
    def manuals() -> list[ManualSummary]:
        return [ManualSummary.model_validate(manual) for manual in catalog().manuals]

    @app.post("/v1/official-sources")
    def official_sources(request: SourceSearchRequest) -> SourceSearchResult:
        if not settings.research_enabled:
            raise HTTPException(503, "Set OPENAI_API_KEY to enable official search.")
        try:
            return search_official_sources(settings, request)
        except OfficialSearchUnavailable as error:
            raise HTTPException(502, str(error)) from error

    @app.post("/v1/query")
    def query(request: QueryRequest) -> ExtractionResponse:
        available = catalog()
        manual = None
        if request.manual_id is not None:
            try:
                manual = available.get(request.manual_id)
            except ValueError as error:
                raise HTTPException(404, "Unknown manual ID.") from error
        elif available.manuals:
            raise HTTPException(422, "Select a manual ID from /v1/manuals.")

        try:
            return (
                service_for(manual).run(request.query, filters=request.filters).response
            )
        except IndexNotFoundError as error:
            raise HTTPException(
                503, "Index the selected manual before querying."
            ) from error
        except (IndexCompatibilityError, IndexIntegrityError) as error:
            raise HTTPException(503, "Rebuild the selected manual index.") from error
        except (ApiException, OpenAIError) as error:
            raise HTTPException(503, "A query backend is unavailable.") from error

    return app


app = create_app()
