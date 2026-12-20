"""Exercise the hosted search wire contract without making paid requests."""

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from typer.testing import CliRunner

import vehicle_specs.api as api
import vehicle_specs.official_search as research
from vehicle_specs.cli import app
from vehicle_specs.config import AppSettings

PAYLOAD = {
    "query": "Where is the charging system service bulletin?",
    "make": "Ford",
    "model": "Mustang Mach-E",
    "year": 2023,
}
OFFICIAL = "https://static.nhtsa.gov/documents/test-bulletin.pdf"


def provider_response(urls: list[str], *, ran_search: bool = True) -> dict:
    output = [
        {
            "id": "msg_example",
            "role": "assistant",
            "status": "completed",
            "type": "message",
            "content": [
                {
                    "type": "output_text",
                    "text": "Potential service bulletin for review.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "start_index": 0,
                            "end_index": 9,
                            "title": "Potential service bulletin",
                            "url": url,
                        }
                        for url in urls
                    ],
                }
            ],
        }
    ]
    if ran_search:
        output.insert(
            0,
            {
                "id": "ws_example",
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "query": "Ford service bulletin"},
            },
        )
    return {
        "id": "resp_example",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-5-mini",
        "parallel_tool_calls": True,
        "tool_choice": "required",
        "tools": [{"type": "web_search"}],
        "output": output,
    }


@pytest.mark.parametrize(
    ("urls", "ran_search", "status", "keeps_notes"),
    [
        ([OFFICIAL, OFFICIAL], True, "unverified", True),
        ([OFFICIAL, "https://nhtsa.gov.example.com/spoof"], True, "unverified", False),
        (["https://nhtsa.gov@unofficial.example.com/spoof"], True, "not_found", False),
        (["http://nhtsa.gov/insecure"], True, "not_found", False),
        ([OFFICIAL], False, "not_found", False),
    ],
)
def test_search_checks_tool_citations_and_limits_outbound_data(
    monkeypatch, tmp_path: Path, urls, ran_search, status, keeps_notes
):
    dotenv = tmp_path / ".env"
    dotenv.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VEHICLE_SPECS_RESEARCH_DOMAINS", '["nhtsa.gov"]')

    def request_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert json.loads(body["input"]) == PAYLOAD
        assert body["tools"] == [
            {"type": "web_search", "filters": {"allowed_domains": ["nhtsa.gov"]}}
        ]
        assert body["store"] is False
        return httpx.Response(200, json=provider_response(urls, ran_search=ran_search))

    def make_client(**kwargs):
        http_client = httpx.Client(transport=httpx.MockTransport(request_handler))
        return OpenAI(http_client=http_client, **kwargs)

    monkeypatch.setattr(research, "OpenAI", make_client)
    result = research.search_official_sources(
        AppSettings(_env_file=dotenv), research.SourceSearchRequest(**PAYLOAD)
    )

    assert result.status == status
    assert bool(result.notes) == keeps_notes
    assert [source.url for source in result.sources] == (
        [OFFICIAL] if status == "unverified" else []
    )


def test_api_is_explicit_and_requires_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with TestClient(api.create_app(AppSettings())) as client:
        response = client.post("/v1/official-sources", json=PAYLOAD)
        assert response.status_code == 503
        assert "OPENAI_API_KEY" in response.json()["detail"]

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def fake_search(settings, request):
        assert request.model_dump(exclude_none=True) == PAYLOAD
        return research.SourceSearchResult(status="not_found")

    monkeypatch.setattr(api, "search_official_sources", fake_search)
    with TestClient(api.create_app(AppSettings())) as client:
        response = client.post("/v1/official-sources", json=PAYLOAD)
        assert response.status_code == 200
        assert response.json()["status"] == "not_found"
        assert (
            client.post("/v1/official-sources", json={"query": "test"}).status_code
            == 422
        )


def test_cli_explains_how_to_enable_search(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    result = CliRunner().invoke(
        app,
        [
            "official-sources",
            "Locate bulletin",
            "--make",
            "Ford",
            "--model",
            "Mustang Mach-E",
            "--year",
            "2023",
        ],
    )
    assert result.exit_code == 1
    assert "Set OPENAI_API_KEY" in result.output
