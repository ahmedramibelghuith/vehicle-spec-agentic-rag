# Alternative architecture views

The [README flowchart](../README.md#architecture) follows one manual through
indexing and one question through extraction. These two views focus on
deployment and the validation retry.

## Service map

Use the service map when explaining which parts run together in Docker
Compose. Blue identifies shared services. The Prometheus scraper is optional and is
not part of the Compose project.

```mermaid
flowchart TB
    accTitle: Docker Compose services for vehicle specifications
    accDescr: The indexer ingests PDFs into Qdrant. FastAPI, Streamlit, and the CLI share Qdrant and vLLM. An optional Prometheus scraper outside Compose can read FastAPI metrics.

    Docs["Service manual PDFs"] --> Indexer
    subgraph Compose["Docker Compose"]
        Indexer["Indexer"] -->|Writes collections| Qdrant[("Qdrant")]
        CLI["CLI"] -->|Searches| Qdrant
        FastAPI["FastAPI"] -->|Searches| Qdrant
        Streamlit["Streamlit"] -->|Searches| Qdrant
        CLI -->|Requests extraction| VLLM["vLLM"]
        FastAPI -->|Requests extraction| VLLM
        Streamlit -->|Requests extraction| VLLM
    end
    Monitor["Prometheus scraper<br/>optional, external"] -.->|Reads metrics| FastAPI

    classDef neutral fill:#f8fafc,stroke:#64748b,color:#0f172a
    classDef blue fill:#eff6ff,stroke:#64748b,color:#0f172a
    classDef mint fill:#ecfdf5,stroke:#64748b,color:#0f172a
    class Docs,Indexer,CLI,FastAPI,Streamlit neutral
    class Qdrant,VLLM blue
    class Monitor mint
```

## Query sequence

Use the sequence diagram to explain how an uncertain extraction becomes
either a validated answer or an evidence-only response.

```mermaid
sequenceDiagram
    accTitle: Evidence validation and retry
    accDescr: The API accepts a question and manual ID, searches Qdrant, and sends evidence to vLLM. A failed validation triggers one stricter retry.

    participant Caller
    participant Service as FastAPI / QueryService
    participant Qdrant
    participant vLLM

    Caller->>Service: Question and manual ID
    Service->>Qdrant: Search selected collection
    Qdrant-->>Service: Evidence passages
    Service->>vLLM: Extract claims from evidence
    vLLM-->>Service: Structured draft
    Service->>Service: Validate cited claims
    opt Evidence validation fails
        Service->>vLLM: Retry with stricter evidence prompt
        vLLM-->>Service: Second draft
        Service->>Service: Validate cited claims
    end
    alt Verified claims
        Service-->>Caller: Specifications and citations
    else Retry cannot verify a claim
        Service-->>Caller: Unverified, with passages for review
    else No supported result on the first attempt
        Service-->>Caller: Not found
    end
```

References: [GitHub Mermaid diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams),
[C4 diagram guidance](https://c4model.com/diagrams/notation), and
[Mermaid accessibility](https://mermaid.js.org/intro/syntax-reference.html#accessibility-acctitle-accdescr).
