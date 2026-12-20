"""An index may only answer for the PDF and settings that produced it."""

import json
import os
from pathlib import Path

import pymupdf
import pytest
from qdrant_client import QdrantClient
from test_ingestion import ConstantDenseEmbeddings, ConstantSparseEmbeddings
from typer.testing import CliRunner

import vehicle_specs.cli as cli
from vehicle_specs.chunking import ChunkingConfig
from vehicle_specs.config import AppSettings
from vehicle_specs.indexing import (
    IndexCompatibilityError,
    IndexConfig,
    IndexStaleError,
    open_index,
    read_index_manifest,
)
from vehicle_specs.ingestion import ingest_pdf

DENSE = ConstantDenseEmbeddings()
SPARSE = ConstantSparseEmbeddings()


def write_pdf(path: Path, value: int) -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=800)
        page.insert_text(
            (50, 80),
            f"SECTION 100-01: Wheel Service\nSPECIFICATIONS\nWheel hub nut: {value} Nm",
        )
        document.save(path)


def make_config(tmp_path: Path, pdf: Path, **updates: object) -> IndexConfig:
    return IndexConfig(
        path=tmp_path / "qdrant",
        collection_name="freshness",
        dense_model=DENSE.model_name,
        sparse_model=SPARSE.model_name,
        source_pdf=pdf,
    ).model_copy(update=updates)


def ingest(pdf: Path, config: IndexConfig, tmp_path: Path, **kwargs: object) -> None:
    embeddings = {"dense_embeddings": DENSE, "sparse_embeddings": SPARSE}
    ingest_pdf(
        pdf,
        index_config=config,
        pages_path=tmp_path / "pages.jsonl",
        chunks_path=tmp_path / "chunks.jsonl",
        page_quality_path=tmp_path / "quality.jsonl",
        **{**embeddings, **kwargs},
    )


def indexed_text(config: IndexConfig) -> str:
    with open_index(config, dense_embeddings=DENSE, sparse_embeddings=SPARSE) as store:
        points, _ = store.client.scroll(store.collection_name, limit=10)
    return " ".join(point.payload["page_content"] for point in points)


def test_replaced_pdf_at_the_same_path_requires_a_rebuild(tmp_path: Path) -> None:
    pdf = tmp_path / "manual.pdf"
    write_pdf(pdf, 250)
    config = make_config(tmp_path, pdf)
    ingest(pdf, config, tmp_path)
    assert "250 Nm" in indexed_text(config)

    before = pdf.stat()
    write_pdf(pdf, 310)
    # Restoring the timestamp must not hide the change.
    os.utime(pdf, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(IndexStaleError, match="--rebuild"):
        indexed_text(config)
    with pytest.raises(IndexStaleError):
        read_index_manifest(config)

    ingest(pdf, config, tmp_path, rebuild=True)
    assert "310 Nm" in indexed_text(config)
    assert "250 Nm" not in indexed_text(config)


def test_other_or_missing_pdf_and_changed_chunking_are_rejected(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "manual.pdf"
    other = tmp_path / "other.pdf"
    write_pdf(pdf, 250)
    write_pdf(other, 310)
    ingest(pdf, make_config(tmp_path, pdf), tmp_path)

    with pytest.raises(IndexStaleError):
        read_index_manifest(make_config(tmp_path, other))
    with pytest.raises(IndexStaleError, match="cannot read"):
        read_index_manifest(make_config(tmp_path, tmp_path / "missing.pdf"))
    with pytest.raises(IndexCompatibilityError, match="chunking"):
        read_index_manifest(
            make_config(tmp_path, pdf, chunking=ChunkingConfig(max_tokens=200))
        )


def test_failed_rebuild_keeps_the_working_index(tmp_path: Path) -> None:
    pdf = tmp_path / "manual.pdf"
    write_pdf(pdf, 250)
    config = make_config(tmp_path, pdf)
    ingest(pdf, config, tmp_path)

    class FailingEmbeddings(ConstantDenseEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding failed")

    with pytest.raises(RuntimeError, match="embedding failed"):
        ingest(
            pdf, config, tmp_path, rebuild=True, dense_embeddings=FailingEmbeddings()
        )

    assert "250 Nm" in indexed_text(config)
    client = QdrantClient(path=str(config.path))
    try:
        assert len(client.get_collections().collections) == 1
    finally:
        client.close()


def test_index_from_before_aliases_is_replaced(tmp_path: Path) -> None:
    pdf = tmp_path / "manual.pdf"
    write_pdf(pdf, 250)
    config = make_config(tmp_path, pdf)
    client = QdrantClient(path=str(config.path))
    client.create_collection("freshness", vectors_config={}, metadata={"old": True})
    client.close()

    with pytest.raises(IndexCompatibilityError):
        read_index_manifest(config)
    ingest(pdf, config, tmp_path, rebuild=True)
    assert "250 Nm" in indexed_text(config)


def test_default_and_catalog_commands_check_their_own_pdf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    default_pdf = tmp_path / "default.pdf"
    manual_pdf = tmp_path / "taos.pdf"
    write_pdf(default_pdf, 250)
    write_pdf(manual_pdf, 250)
    manual = {
        "id": "taos-2023",
        "make": "Volkswagen",
        "model": "Taos",
        "year": 2023,
        "pdf": manual_pdf.name,
    }
    catalog = tmp_path / "manuals.json"
    catalog.write_text(json.dumps({"manuals": [manual]}), encoding="utf-8")
    monkeypatch.setenv("VEHICLE_SPECS_PDF_PATH", str(default_pdf))
    monkeypatch.setenv("VEHICLE_SPECS_CATALOG_PATH", str(catalog))
    monkeypatch.setenv("VEHICLE_SPECS_INDEX_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("VEHICLE_SPECS_DENSE_MODEL", DENSE.model_name)
    monkeypatch.setenv("VEHICLE_SPECS_SPARSE_MODEL", SPARSE.model_name)
    settings = AppSettings()
    manual_index = tmp_path / "qdrant-manuals" / "taos-2023"
    ingest(default_pdf, settings.index_config(), tmp_path)
    ingest(
        manual_pdf,
        settings.index_config(path=manual_index, manual_id="taos-2023"),
        tmp_path,
    )

    for pdf, arguments in (
        (default_pdf, []),
        (manual_pdf, ["--manual", "taos-2023"]),
    ):
        command = ["index-status", *arguments]
        assert CliRunner().invoke(cli.app, command).exit_code == 0
        write_pdf(pdf, 310)
        stale = CliRunner().invoke(cli.app, command)
        assert isinstance(stale.exception, IndexStaleError)
