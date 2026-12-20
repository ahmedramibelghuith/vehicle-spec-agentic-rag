from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

from fastapi.testclient import TestClient
from test_query_service import FakeExtractor, FakeRetriever, make_service

import vehicle_specs.api as api
import vehicle_specs.query_service as service_module
from vehicle_specs.config import AppSettings


def test_query_api_scopes_manual_and_exposes_query_metrics(monkeypatch, tmp_path: Path):
    catalog_path = tmp_path / "manuals.json"
    catalog_path.write_text(
        '{"manuals":[{"id":"taos-2023","make":"Volkswagen",'
        '"model":"Taos","year":2023,"pdf":"taos.pdf"}]}',
        encoding="utf-8",
    )
    settings = AppSettings(catalog_path=catalog_path, index_path=tmp_path / "qdrant")
    selected = []
    concurrent_queries = Barrier(2)

    class ConcurrentExtractor(FakeExtractor):
        def extract(self, query, hits):
            concurrent_queries.wait(timeout=5)
            return super().extract(query, hits)

    @contextmanager
    def fake_open_index(*args, **kwargs):
        yield object()

    def create_service(settings, *, index_path, manual_id, source_pdf):
        selected.append((index_path, manual_id, source_pdf))
        return make_service(ConcurrentExtractor())

    monkeypatch.setattr(api, "create_query_service", create_service)
    monkeypatch.setattr(service_module, "open_index", fake_open_index)
    monkeypatch.setattr(service_module, "VehicleSpecRetriever", FakeRetriever)

    with TestClient(api.create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        manuals = client.get("/v1/manuals").json()
        assert manuals[0]["id"] == "taos-2023"
        assert "pdf" not in manuals[0]
        question = {"query": "battery sensor nut torque"}
        assert client.post("/v1/query", json=question).status_code == 422
        assert (
            client.post(
                "/v1/query", json={**question, "manual_id": "unknown"}
            ).status_code
            == 404
        )

        def send_query():
            return client.post("/v1/query", json={**question, "manual_id": "taos-2023"})

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(send_query) for _ in range(2)]
            responses = [future.result(timeout=10) for future in futures]
        for response in responses:
            assert response.status_code == 200
            assert response.json()["results"][0]["value"] == "8"
            assert 0 < response.json()["ranking_score"] < 1

        metrics = client.get("/metrics").text
        assert 'vehicle_spec_queries_total{status="found"}' in metrics
        assert 'vehicle_spec_validation_total{outcome="passed"}' in metrics
        assert "vehicle_spec_query_seconds_count" in metrics
        assert "battery sensor nut torque" not in metrics

    assert selected == [
        (tmp_path / "qdrant-manuals" / "taos-2023", "taos-2023", tmp_path / "taos.pdf")
    ]
