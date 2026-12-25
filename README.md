# Vehicle Specification Extraction

**English** | [Français](README.fr.md)

[![CI](https://github.com/ahmedramibelghuith/vehicle-spec-agentic-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ahmedramibelghuith/vehicle-spec-agentic-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

A local RAG pipeline that extracts torque values, capacities, dimensions,
materials, and part numbers from an automotive service-manual PDF. It uses
PyMuPDF, FastEmbed, Qdrant, LangChain, and an OpenAI-compatible vLLM server to
return structured answers with exact page-level evidence.

The project includes a CLI, a Streamlit UI, a FastAPI service, and a verified
evaluation set.

See [`PIPELINE_DESIGN.md`](PIPELINE_DESIGN.md) for the design and evaluation
method.

## Demo

[![Demo of the Streamlit app answering five questions with cited evidence](docs/demo/vehicle-spec-demo.gif)](docs/demo/vehicle-spec-demo.mp4)

Five live searches in the Streamlit UI: a torque value, a capacity, a part
number, an ambiguous question, and a question the manual does not cover. Select
the preview to open the [full-quality video](docs/demo/vehicle-spec-demo.mp4).

The recording uses the [synthetic manual](#try-the-synthetic-demo), so its values
are invented. It ran `qwen3:4b-instruct` through Ollama on a 4 GB laptop GPU
instead of the default vLLM setup. Answers took 17 to 60 seconds, and the waits
are sped up.

## Architecture

```mermaid
flowchart TB
    accTitle: Vehicle specification retrieval and extraction
    accDescr: Manuals are indexed in Qdrant. CLI, Streamlit, and FastAPI share hybrid search, reranking, extraction, and evidence validation. A failed validation is retried once, then returns passages without an answer.

    PDF["Service manual PDF"] --> Ingest["Parse, chunk, and index"]
    Ingest -->|Store chunks| Qdrant[("Qdrant<br/>One index per manual")]
    Client["CLI / Streamlit / FastAPI"] --> Query["QueryService<br/>Hybrid search and reranking"]
    Qdrant -->|Manual passages| Query
    Query --> LLM["vLLM<br/>Extract structured claims"]
    LLM --> Validate{"Evidence supports<br/>every claim?"}
    Validate -->|Yes| Result["Specification and citation"]
    Validate -->|"No, first attempt"| Retry["One retry with<br/>a stricter prompt"]
    Retry --> Validate
    Validate -->|"No, after retry"| Review["Unverified<br/>Passages for review"]

    classDef neutral fill:#f8fafc,stroke:#64748b,color:#0f172a
    classDef blue fill:#eff6ff,stroke:#64748b,color:#0f172a
    classDef mint fill:#ecfdf5,stroke:#64748b,color:#0f172a
    class PDF,Client,Ingest,LLM,Validate,Retry,Review neutral
    class Qdrant,Query blue
    class Result mint
```

The overview below also shows the optional
[official-source search](#find-official-sources-for-a-missing-manual) for vehicles
without an indexed manual.

![Two paths: a local manual question goes through Qdrant, then vLLM and a validator, to a cited specification; without an indexed manual, OpenAI web search returns official source links for review](docs/architecture-overview.jpg)

See the [design notes](PIPELINE_DESIGN.md) and
[alternative architecture views](docs/architecture-views.md).

## Try the synthetic demo

Generate and search an original fictional manual with the default embedded
Qdrant setup. The demo uses its own index directory. Its values are invented
for software testing.

```bash
uv sync --locked --all-groups
uv run python examples/create_demo_manual.py
uv run vehicle-specs ingest --pdf artifacts/demo/synthetic-workshop.pdf \
  --index-path artifacts/demo/qdrant --rebuild \
  --pages-path artifacts/demo/pages.jsonl \
  --chunks-path artifacts/demo/chunks.jsonl \
  --quality-path artifacts/demo/page_quality.jsonl
uv run vehicle-specs retrieve "Atlas front module fastener torque" \
  --index-path artifacts/demo/qdrant --mode sparse --context-k 1
```

Selected fields from the top retrieval hit, with the text shortened:

```json
{
  "source": "synthetic-workshop.pdf",
  "pdf_pages": [1],
  "section_id": "910-01",
  "text": "Section 910-01: Atlas Front Module\nCategory: SPECIFICATIONS\n\nAtlas front module fastener: 17 Nm"
}
```

To try structured extraction, start vLLM and query the same demo index:

```bash
docker compose up -d --wait vllm
uv run vehicle-specs query "Atlas front module fastener torque" \
  --index-path artifacts/demo/qdrant --output human
```

An abbreviated structured response for the fictional specification looks like this:

```json
{
  "status": "found",
  "validation": "passed",
  "results": [{
    "component": "Atlas front module fastener",
    "spec_type": "torque",
    "value": "17",
    "unit": "Nm",
    "source": {
      "chunk_id": "synthetic-workshop-910-01-a0001-p0001-prose-001",
      "pdf_page": 1,
      "section_id": "910-01",
      "evidence": "Atlas front module fastener: 17 Nm"
    }
  }]
}
```

CI uses the [synthetic gold questions](examples/demo_gold.jsonl) to check that
the expected evidence appears in the first five and ten search results.

### Current scope

The project indexes text-based service manuals. In catalog mode, choose the
vehicle manual explicitly before searching. [Long-term goals](#long-term-goals)
covers automatic routing, OCR, and diagram support.

## Setup

### Prerequisites

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Docker with the Compose plugin
- NVIDIA Container Toolkit for LLM inference
- A text-based PDF service manual for the vehicle you want to query

PDF ingestion and retrieval run on CPU. The LLM-backed query flow and UI require
an NVIDIA GPU; the included vLLM configuration is tuned for an 8 GB RTX 4060.

### Start everything

Obtain a service manual from the manufacturer's service information portal or
an authorized repair information provider. Save the PDF under `docs/`. Copy
`.env.example` to `.env` and set `VEHICLE_SPECS_PDF_PATH` to the file, for example
`docs/service-manual.pdf`. For multiple vehicles, use the manual catalog below.

Verify Docker GPU access once:

```bash
docker run --rm --gpus all \
  nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi
```

Then start the complete application from the repository root:

```bash
docker compose up --build --wait
```

This one command builds the application image, creates or reuses the PDF index,
starts Qdrant and vLLM, and waits until the UI is healthy. The first run takes longer because
it downloads the embedding and LLM models and indexes the manual.

Open [http://localhost:8501](http://localhost:8501) after the command returns.
Use the following commands for logs and shutdown:

```bash
docker compose logs -f
docker compose down
```

Generated files remain under `artifacts/`. Qdrant collections and vLLM model
weights persist in Docker volumes. Compose shares Qdrant across the UI and CLI
containers. vLLM batches requests from concurrent sessions and uses
`VLLM_MAX_NUM_SEQS=4` by default.

### Local CLI workflow

Install the locked Python environment and build the index:

```bash
uv sync --frozen --all-groups
uv run vehicle-specs ingest
uv run vehicle-specs index-status
```

Retrieval does not require vLLM:

```bash
uv run vehicle-specs retrieve \
  "Torque for front brake caliper guide pin bolts" \
  --context-k 3
```

With Compose running, set `VEHICLE_SPECS_QDRANT_URL=http://localhost:6333`
in `.env` to use the same collections from the host. Use the same setting for
host ingestion, retrieval, and evaluation. Then query the full pipeline:

```bash
uv run vehicle-specs query \
  "Torque for front brake caliper guide pin bolts" \
  --output human
```

`query` reranks by default, as the UI and API do. Use `--no-rerank` to skip it.
`retrieve` and `evaluate` rerank only with `--rerank`, so that configurations can be
compared. The entry points share one pipeline and give comparable results when they
use the same settings.

Use `docker compose --profile cli run --rm app <command>` to run the same CLI in
Docker. If the host user is not UID/GID `1000:1000`, set `LOCAL_UID` and
`LOCAL_GID` in `.env`.

### Search a catalog of vehicle manuals

Create `docs/manuals.local.json` and place the PDFs alongside it:

```json
{
  "manuals": [
    {
      "id": "taos-2023",
      "make": "Volkswagen",
      "model": "Taos",
      "year": 2023,
      "pdf": "taos-2023.pdf"
    }
  ]
}
```

Add an optional `variant` for vehicles with different engines or trims. Give each
manual a unique ID and keep that ID tied to the same vehicle and variant. Relative
PDF paths are resolved from the catalog file. The catalog and PDFs remain local.

```bash
uv run vehicle-specs catalog
uv run vehicle-specs ingest --manual taos-2023
uv run vehicle-specs retrieve "brake caliper torque" --manual taos-2023
uv run vehicle-specs query "brake caliper torque" --manual taos-2023
```

Build each manual once. Use `--rebuild` with ingestion after replacing its PDF.
Each index records a SHA-256 fingerprint of its PDF and the chunking settings. Queries
stop with an error when the configured PDF or settings no longer match, for both the
default index and catalog manuals. A rebuild is verified before it replaces the old
index. Keep the PDF available, because it is needed for this check. An index opened
with `--index-path` has no configured PDF, so only its settings are checked. Indexes
built before this check existed must be rebuilt once.

Each manual has its own Qdrant collection on the server or its own embedded
index when running with local storage. In Streamlit, select the vehicle manual before searching. To build an
index in Docker, use `docker compose --profile cli run --rm app ingest --manual
taos-2023`. Compose skips automatic ingestion of the sample PDF when the catalog
exists. Without a catalog, the default single manual workflow still works.

### HTTP API and metrics

Compose serves the API at [localhost:8080/docs](http://localhost:8080/docs).
The API, CLI, and Streamlit use the same Python `QueryService`.

```bash
curl http://localhost:8080/v1/manuals
curl -X POST http://localhost:8080/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Torque for the front brake caliper guide pin bolts"}'
curl http://localhost:8080/metrics
```

Include `"manual_id": "taos-2023"` in the query body when using a catalog. Use
`GET /health` for liveness and scrape `/metrics` for request counts, latency,
in-flight queries, and validation outcomes. Metrics use fixed outcome labels.

If a claim fails evidence validation, the pipeline tries once using a stricter
prompt. A successful retry returns verified results with `validation: recovered`.

| Status | Meaning |
|---|---|
| `found` | One verified specification |
| `ambiguous` | Several verified specifications match the question |
| `not_found` | No supported match in the retrieved passages |
| `unverified` | Claims failed the evidence check twice; passages are returned for review |

`ranking_score` is a diagnostic from 0 to 1 that combines the cited passage's ranking
and repetition on other pages. It is not a probability that the answer is correct.

### Find official sources for a missing manual

Set `OPENAI_API_KEY` in your environment or local `.env` file to enable
this optional search. It uses OpenAI's Responses API with web search and sends
only the vehicle details and question you enter. Local manual queries continue
to use the local pipeline. The default official domains are Ford Motorcraft
Service and NHTSA. Set `VEHICLE_SPECS_RESEARCH_DOMAINS` to a JSON list of
approved hostnames to add other manufacturers.

```bash
uv run vehicle-specs official-sources "Where is the charging system service bulletin?" \
  --make Ford --model "Mustang Mach-E" --year 2023 --market US
```

In Streamlit, open **No manual for your vehicle? Search official sources**.
API clients can call `POST /v1/official-sources` with `query`, `make`, `model`,
`year`, and optional `variant` and `market`. Use this endpoint separately from
`/v1/query` when the selected vehicle has no local manual. For source discovery
alone, start the API directly with `uv run uvicorn vehicle_specs.api:app --port 8080`.

The search returns official-domain document links and research notes for review.
External results use `unverified` or `not_found`. They do not enter the local
catalog or become verified specification answers.

### Rebuild indexes after upgrading

The index format now stores the text contributed by each PDF page. Rebuild each
existing index once with `vehicle-specs ingest --rebuild`. Use `--manual <id>`
for each catalog entry or repeat the original `--pdf` and `--index-path` options
for a standalone index.

### Run the checks

```bash
uv run pytest
uv run ruff format --check src tests examples streamlit_app.py
uv run ruff check src tests examples streamlit_app.py
uv run mypy src
docker compose config --quiet
```

Tests tied to the reference manual run when that exact PDF is available at
`docs/sample-service-manual 1.pdf`. The remaining tests run with repository
fixtures. GitHub Actions runs Ruff, mypy, and pytest on pushes and pull requests.

## Evaluation results

The 852-page reference manual produced 637 structure-aware chunks, including 100
table chunks. The evaluation set contains 30 manually verified questions: 29
answerable cases and one unsupported case.

> **Historical results, pipeline 1.5.0.** The scores below predate the current
> evidence validation, retry, and index format in pipeline 1.7.0. They have not been
> measured again with the current version.

### Retrieval

| Configuration | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| Dense only | 0.897 | 0.931 | 0.868 |
| Sparse BM25 only | 1.000 | 1.000 | 0.836 |
| Dense + sparse RRF | 0.966 | 0.966 | 0.848 |
| RRF + cross-encoder reranking | **1.000** | **1.000** | **0.931** |

### End-to-end extraction

The final run used vLLM `v0.29.0`,
`RedHatAI/Qwen3.5-4B-quantized.w4a16`, reranking, prompt `1.4.0`, and pipeline
`1.5.0`.

| Metric | Result |
|---|---:|
| Evaluated queries | 30 |
| Exact results | 34 / 34 |
| Status accuracy | 1.000 |
| Ambiguity accuracy | 1.000 |
| Abstention accuracy | 1.000 |
| Component accuracy | 1.000 |
| Value accuracy | 1.000 |
| Unit accuracy | 1.000 |
| Citation accuracy | 1.000 |
| Result precision | 1.000 |
| Exact-response accuracy | **1.000** |
| Operational failures | 0 |

Detailed reports are available in
[`eval/retrieval_results.md`](eval/retrieval_results.md),
[`eval/retrieval_results.json`](eval/retrieval_results.json),
[`eval/vllm_results.md`](eval/vllm_results.md), and
[`eval/vllm_results.json`](eval/vllm_results.json).

These results describe the checked-in evaluation set and should not be treated
as a general benchmark for every automotive manual.

## Long-term goals

- **OCR and diagram support.** Extract text from scanned pages and interpret figures
  such as torque-sequence diagrams. Evaluate a layout parser such as Docling or
  Surya, or a vision-language model, using a dedicated set of scans and diagrams.
- **Multi-manual routing.** Build on explicit manual selection by detecting the
  vehicle in the question, routing to the matching index, and comparing
  specifications across vehicles.
- **Cross-reference resolution.** Follow page references and phrases such as
  "same as above" with retrieval that fetches the referenced passage and cites it.
- **Production deployment.** Deploy on Kubernetes or a managed GPU service with
  authentication, rate limiting, and a reindexing workflow with versioned indexes.
- **Feedback loop.** Let users flag incorrect results in the UI. Review that
  feedback before adding cases to the evaluation set or using it to fine-tune the
  reranker.
- **Unit conversion and normalization.** Support conversions between N·m and lb·ft
  and between mm and inches. Show converted values alongside the original printed
  value and unit so the citation remains verifiable.

## License

The project's original code is available under the [MIT License](LICENSE).
Vehicle manuals and third-party material remain subject to their own terms.
The current PDF backend is [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright),
which is available under AGPL or a commercial license. Review those terms before
redistributing a build that bundles it.
