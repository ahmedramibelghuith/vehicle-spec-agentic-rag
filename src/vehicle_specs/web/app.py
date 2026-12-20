"""Streamlit presentation layer for evidence-backed specification queries."""

import logging
from pathlib import Path
from time import perf_counter

import streamlit as st

from vehicle_specs.catalog import VehicleManual, load_catalog
from vehicle_specs.config import AppSettings
from vehicle_specs.extraction import ExtractionResponse, SpecificationResult
from vehicle_specs.indexing import (
    IndexCompatibilityError,
    IndexIntegrityError,
    IndexNotFoundError,
    IndexStaleError,
)
from vehicle_specs.official_search import (
    OfficialSearchUnavailable,
    SourceSearchRequest,
    search_official_sources,
)
from vehicle_specs.pipeline import PipelineRun
from vehicle_specs.query_service import QueryService, create_query_service
from vehicle_specs.retrieval import RetrievalHit

LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _query_service(
    index_path: Path | None = None,
    manual_id: str | None = None,
    source_pdf: Path | None = None,
) -> QueryService:
    """Share heavyweight local models safely across Streamlit reruns."""
    return create_query_service(
        index_path=index_path, manual_id=manual_id, source_pdf=source_pdf, rerank=True
    )


def _value_text(result: SpecificationResult) -> str:
    return " ".join(part for part in (result.value, result.unit) if part)


def _alternate_text(result: SpecificationResult) -> str | None:
    if not result.alternate_values:
        return None
    return ", ".join(
        f"{alternate.value} {alternate.unit}" for alternate in result.alternate_values
    )


def _render_result(result: SpecificationResult) -> None:
    with st.container(border=True):
        st.subheader(result.component)
        value_column, context_column = st.columns([2, 3])
        with value_column:
            st.metric(result.spec_type.replace("_", " ").title(), _value_text(result))
        with context_column:
            alternate = _alternate_text(result)
            if alternate:
                st.write(f"Alternate: {alternate}")
            if result.applicability:
                st.write(f"Applies to: {result.applicability}")

        st.caption(
            f"PDF page {result.source.pdf_page} · "
            f"section {result.source.section_id} · {result.source.chunk_id}"
        )
        st.code(result.source.evidence, language=None, wrap_lines=True)


_EVIDENCE_LABELS = {
    "passed": "Evidence verified",
    "recovered": "Evidence verified after retry",
}


def _render_status(response: ExtractionResponse) -> None:
    if response.status == "found":
        count = len(response.results)
        noun = "specification" if count == 1 else "specifications"
        st.success(f"Found {count} supported {noun}.")
    elif response.status == "ambiguous":
        st.warning(response.clarification or "The manual contains multiple matches.")
    elif response.status == "unverified":
        st.warning(
            "Unverified: no answer could be confirmed against the manual. "
            "Review the passages below."
        )
    else:
        st.info("No supported specification was found in the retrieved manual text.")


def _score_text(hit: RetrievalHit) -> str:
    parts = [f"retrieval {hit.score:.4f}"]
    if hit.rerank_score is not None:
        parts.append(f"rerank {hit.rerank_score:.4f}")
    return " · ".join(parts)


def _render_details(run: PipelineRun, elapsed_seconds: float) -> None:
    with st.expander(f"Retrieval details ({len(run.retrieved)} chunks)"):
        st.caption(
            f"Completed in {elapsed_seconds:.1f}s · model {run.response.model_name} · "
            f"pipeline {run.response.pipeline_version} · "
            f"prompt {run.response.prompt_version}"
        )
        if run.response.results:
            st.caption(
                f"Passage ranking score {run.response.ranking_score:.3f} "
                "(not a probability that the answer is correct)"
            )
        for hit in run.retrieved:
            pages = ", ".join(str(page) for page in hit.pdf_pages)
            section = hit.section_id or "unsectioned"
            st.markdown(f"**{hit.rank}. Section {section} · PDF page {pages}**")
            st.caption(f"{hit.chunk_id} · {_score_text(hit)}")
            st.code(hit.text, language=None, wrap_lines=True)


def _error_message(error: Exception) -> str:
    if isinstance(error, IndexNotFoundError):
        return "The local index is missing. Run the ingest command before querying."
    if isinstance(error, IndexStaleError):
        return (
            "The index does not match the configured PDF. Check the PDF path, then "
            "run the ingest command with --rebuild."
        )
    if isinstance(error, (IndexCompatibilityError, IndexIntegrityError)):
        return "The local index is incompatible or incomplete. Rebuild it, then retry."
    return (
        "The query could not be completed. Check the model service and container logs."
    )


def _run_and_render(
    query: str,
    index_path: Path | None = None,
    manual: VehicleManual | None = None,
) -> None:
    started = perf_counter()
    try:
        with st.spinner("Searching the manual and validating evidence…"):
            service = (
                _query_service()
                if manual is None
                else _query_service(index_path, manual.id, manual.pdf)
            )
            run = service.run(query)
    except Exception as error:
        LOGGER.exception("RAG query failed")
        st.error(_error_message(error))
        st.caption(f"Failure type: {type(error).__name__}")
        return

    elapsed_seconds = perf_counter() - started
    _render_status(run.response)
    if label := _EVIDENCE_LABELS.get(run.response.validation):
        st.caption(label)
    for result in run.response.results:
        _render_result(result)
    if run.response.retrieved_evidence:
        with st.expander("Manual evidence for review", expanded=True):
            for passage in run.response.retrieved_evidence:
                pages = ", ".join(str(page) for page in passage.pdf_pages)
                st.caption(f"{passage.source} · PDF pages {pages}")
                st.code(passage.text, language=None, wrap_lines=True)
    _render_details(run, elapsed_seconds)


def _render_official_search(settings: AppSettings) -> None:
    with st.expander("No manual for your vehicle? Search official sources"):
        with st.form("official-search-form"):
            st.caption("Sends this vehicle and question to OpenAI web search.")
            make = st.text_input("Make", max_chars=100)
            model = st.text_input("Model", max_chars=100)
            year = st.number_input(
                "Model year", min_value=1886, max_value=9999, value=None
            )
            variant = st.text_input("Variant (optional)", max_chars=100)
            market = st.text_input("Market (optional)", max_chars=100)
            question = st.text_input("Question for official sources", max_chars=4096)
            submitted = st.form_submit_button("Search official sources")
        if not submitted:
            return
        if (
            not make.strip()
            or not model.strip()
            or year is None
            or not question.strip()
        ):
            st.warning("Enter the make, model, model year, and question.")
            return
        request = SourceSearchRequest(
            query=question,
            make=make,
            model=model,
            year=year,
            variant=variant.strip() or None,
            market=market.strip() or None,
        )
        try:
            with st.spinner("Looking for official documents…"):
                result = search_official_sources(settings, request)
        except OfficialSearchUnavailable as error:
            st.error(str(error))
            return
        if not result.sources:
            st.info("No official source was found for this request.")
            return
        st.warning("Source leads for review. Specifications have not been verified.")
        if result.notes:
            st.text(result.notes)
        for source in result.sources:
            st.link_button(source.title, source.url)


def render_app() -> None:
    """Render the single-page local query application."""
    st.set_page_config(
        page_title="Vehicle specification search",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.title("Vehicle specification search")
    st.caption(
        "Ask for an exact value from the indexed service manual. "
        "Every returned result is checked against its cited evidence."
    )

    settings = AppSettings()
    try:
        manuals = load_catalog(settings.catalog_path).manuals
    except (OSError, ValueError):
        LOGGER.exception("Could not load vehicle manual catalog")
        st.error("Check the vehicle manual catalog configuration.")
        return

    selected: VehicleManual | None = None
    with st.form("query-form", border=False):
        if manuals:
            selected = st.selectbox(
                "Vehicle manual",
                manuals,
                index=None,
                format_func=lambda manual: manual.label,
                placeholder="Select make, model, year, and variant",
            )
        query = st.text_input(
            "Question",
            placeholder="Torque for front brake caliper guide pin bolts",
            key="query",
        )
        submitted = st.form_submit_button(
            "Search manual",
            type="primary",
            key="submit-query",
        )

    if settings.research_enabled:
        _render_official_search(settings)

    if not submitted:
        st.caption(
            "Example: What is the torque for the front brake caliper guide pin bolts?"
        )
        return
    if not query.strip():
        st.warning("Enter a question before searching.")
        return

    if manuals and selected is None:
        st.warning("Select a vehicle manual before searching.")
        return
    index_path = selected.index_path(settings.index_path) if selected else None
    _run_and_render(query.strip(), index_path, selected)
