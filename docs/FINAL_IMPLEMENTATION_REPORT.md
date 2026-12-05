# Final implementation report

SENTINEL can ingest an observation, search it with turboSETI, investigate the measured hits and export a cited report through a dashboard, HTTP API or read-only MCP tools. A real Windows Voyager run exercised the pipeline through localhost HTTP. A subsequent authorized investigation exercised Groq using the saved detection. The [reference report](results/voyager.md), [full JSON](results/voyager.json), [waterfall](results/voyager-waterfall.png) and [hosted tool trace](results/hosted-investigation.json) are the outputs of those runs.

## Implemented features and repository map

| Area | Source | Working capability |
| --- | --- | --- |
| Observation registry | src/sentinel/observation.py, science.py, storage.py | Revision-pinned download, SHA-256 integrity, bounded HDF5/FIL reads, catalog import, persistent content identity |
| Signal search | src/sentinel/search.py, science.py | CPU turboSETI adapter, finite measurements, drift in Hz/s, candidate-centered waterfalls |
| Scientific inference | src/sentinel/models.py, mitra_arch.py | Verified MitraSETI weights, safe CPU state-dictionary loading, reproducible preprocessing, nine morphology scores |
| Investigation | src/sentinel/workflow.py, providers.py | Typed six-node LangGraph, ON/OFF comparison, evidence checks, structured Groq/OpenRouter tool call and bounded fallback |
| Literature | src/sentinel/knowledge.jsonl, retrieval.py | Scientific passage ingestion, eight bundled passages, topical search, lexical and vector retrieval, reranking, citation provenance |
| Service | src/sentinel/api.py, storage.py | FastAPI/OpenAPI, asynchronous uploads, bounded jobs, progress and cancellation, SQLite restart recovery and reports |
| Clients | src/sentinel/dashboard/, mcp_server.py, demo.py | Browser investigation flow, read-only MCP via stdio, reproducible HTTP demo and artifact export |
| Evaluation | src/sentinel/evaluation.py, workflow_evaluation.py, tests/, docs/results/ | Injected tracks and noise scans, two interference comparisons, real model outputs, guardrail and retrieval regressions, browser and MCP checks |
| Delivery | pyproject.toml, uv.lock, .env.example, Dockerfile, docker-compose.yml, .github/workflows/ | Locked environments, optional extras, container service, optional pgvector profile, CI tests and advisory checks |

The system uses a deterministic detector for measurements. The graph supplies evidence and context. A hosted model selects an allowed follow-up using one supplied citation. Morphology scores remain independent of the finding about origin. The database links each job to its data and search settings. [Architecture and design decisions](ARCHITECTURE.md)

## Install and run

Use Python 3.11 from the repository root. On Windows, the following starts the baseline without cloud credentials.

```powershell
uv sync --locked --extra science --no-build
.\.venv\Scripts\python.exe -m src.main
```

Visit the loopback dashboard on port 8000 or run `.\.venv\Scripts\python.exe -m src.sentinel.demo` in another terminal. For the validated pretrained path include `--extra pretrained` in the sync command and run `.\.venv\Scripts\python.exe -m src.sentinel.models --fetch` before investigation. Selecting an observation twice reuses its identity. An investigation can run again against a completed detection without repeating the search.

No environment variables are required for the default application. Optional cloud reasoning uses `LLM_PROVIDER`, the matching provider key, `PRIMARY_MODEL` and `ROUTER_MODEL`. Hosted retrieval uses the PostgreSQL DSN, embedding model and embedding key. Set credentials outside version control. Start Uvicorn with `--env-file .env` to load local settings. Every supported setting is listed in [.env.example](../.env.example). [Container and client setup](LOCAL_OPERATIONS.md)

## Results and boundaries

- The 50,549,227-byte GBT Voyager reference produced three hits. A single pointing leaves each feature's origin insufficiently constrained.
- The pinned MitraSETI checkpoint ran in PyTorch 2.15.0+cpu on three Voyager snippets. All three had narrowband drifting as their highest-scoring label. DeepSeti was deferred because its legacy runtime and weight licensing could not be established for deployment.
- Three of three synthetic tracks were recovered, with zero additional hits and zero triggers on three noise-only scans. A continued synthetic track in an OFF pointing triggered the interference rule. The noise-only control left the signal unexplained.
- All seven offline workflow scenarios passed the six evaluated checks. Four retrieval probes found the expected passage within the first two results. One live Groq tool call was accepted. A single call establishes connectivity and a valid result on this input. It cannot establish a general hallucination or success rate.
- BLC1 contributed literature evidence. No raw BLC1 measurement was performed. Jina and OpenRouter remain unverified against their live providers. Remote GitHub Actions execution was outside this local delivery.
- The complete local suite passed 33 tests, including real Chrome, stdio MCP, CPU checkpoint inference and a real pgvector database round trip using deterministic embeddings. One additional billable smoke test was skipped. A Linux CPU image with outbound networking disabled ran a second end-to-end Voyager investigation and reported three candidates. The Windows run included optional pretrained inference; the default container used the scientific baseline.

[Full evaluation and verification commands](EVALUATION.md) · [Detailed change log and final test results](IMPLEMENTATION_LOG.md) · [Remaining limitations](KNOWN_LIMITATIONS.md)

## Further evaluation

A measured next step is to search a real multi-scan ON/OFF cadence at matched sensitivity, identify the same features across repeats and compare those decisions with reviewed labels. Expand the injection challenge with weak, intermittently visible and nonlinear tracks, several receiver bands and realistic interference. Those results would support a meaningful detection threshold study and a fair comparison against the optional pretrained classifier.

For a technical interview, trace one candidate from a file hash to a report row. Explain which fields came from telescope headers, which came from turboSETI and what evidence the graph needed to assign its status. Then show the repeated-line control and the failed-citation regression. [Interview guide](INTERVIEW_GUIDE.md)
