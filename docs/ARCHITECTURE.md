# Architecture

A local FastAPI service owns a SQLite database and an observation directory. The dashboard, the command-line demo and the read-only MCP bridge use the same HTTP API. The science worker calls Python functions directly. This keeps telescope files on the machine and gives every client the same measurements.

```mermaid
flowchart LR
  UI[Dashboard or CLI] --> API[FastAPI]
  MCP[Read-only MCP over stdio] --> API
  API --> REG[(SQLite job and observation registry)]
  API --> WORK[Bounded worker queue]
  WORK --> SCI[Validate spectra and run turboSETI]
  SCI --> HITS[Candidate records]
  HITS --> GRAPH[Investigation graph]
  GRAPH --> RAG[Scientific passages and citations]
  GRAPH --> TOOLS[Optional hosted follow-up tool]
  GRAPH --> OUT[Evidence report]
  HITS --> MODEL[Optional CPU MitraSETI]
  MODEL --> OUT
  OUT --> REG
```

## From request to evidence

1. The service validates the file type, metadata, logical dimensions and size. It registers one observation per content digest. On upload, a generated filename decouples disk paths from user input.
2. A detection request commits a job and returns HTTP 202. The worker verifies the stored digest, prepares spectral input and invokes turboSETI in a bounded subprocess. Catalog inputs already contain measurements, so their records retain an imported-data label.
3. An investigation names a completed detection and optionally an independent OFF detection. The LangGraph state carries immutable measurements, comparison data and passages through six specialized nodes. Verification checks candidate identity, measurements and citations. Hosted reasoning can select a follow-up. Origin labels come from deterministic comparison rules.
4. For spectral observations the worker can score up to the three highest-SNR candidates with the pinned CPU checkpoint. Scores occupy a separate report field. The API stores the finished JSON transactionally, renders Markdown on demand and generates a PNG from the requested frequency window.

## Reliability and deployment

One service process owns one science worker and eight outstanding slots. Use one Uvicorn worker per data directory. SQLite connections have short transaction lifetimes and use WAL. Restart marks interrupted jobs failed so clients can resubmit. Cancellation makes a job terminal, prevents publication and releases its worker slot after the running operation returns. Active native code can take until its timeout to return. Request IDs, execution times, job IDs and graph traces support investigation of failures.

The demo defaults to local hybrid retrieval and credential-free reporting. Optional PostgreSQL stores 256-dimensional hosted embeddings. SQLite remains the system of record. The Docker image exposes the laptop baseline through a loopback-only Compose port. External deployment needs authentication, per-user data isolation, job quotas, disk retention and isolation of native file parsers. [Operations](LOCAL_OPERATIONS.md) · [Workflow and configuration](INVESTIGATION_WORKFLOW.md)
