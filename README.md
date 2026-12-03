# SENTINEL

SENTINEL searches telescope spectra for narrowband signals that drift in frequency. It measures candidates, compares independent ON/OFF pointings when available, retrieves scientific literature, and exports an investigation report with the evidence for each finding.

**Real-data result.** In a 50.55 MB Green Bank Telescope observation of Voyager 1, turboSETI returned three hits. The strongest was at **8419.297028 MHz** with drift **−0.377557 Hz/s** and **SNR 245.71**. The optional CPU morphology classifier labeled all three features narrowband drifting. Voyager is a human-made transmitter. This single pointing gives insufficient evidence to attribute each hit independently. [Investigation report](docs/results/voyager.md) · [Full measurements and model scores](docs/results/voyager.json)

![Candidate-centered waterfall from the measured Voyager observation](docs/results/voyager-waterfall.png)

## Run locally

From the repository root, use Python 3.11 and uv. The following PowerShell commands install the locked application, audit dependencies and start a single localhost worker. The optional pretrained extra includes a substantial CPU PyTorch wheel. Omit that extra and the checkpoint fetch for the detector-only installation.

```powershell
uv sync --locked --extra science --extra pretrained --no-build
uv audit --locked
.\.venv\Scripts\python.exe -m src.sentinel.models --fetch
.\.venv\Scripts\python.exe -m uvicorn src.sentinel.api:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000/) and load the Voyager reference or upload a supported HDF5, filterbank or event CSV file. Start a detection, select a hit to inspect its waterfall, and create an investigation. Select a comparable off-target detection if you have one. The browser can reopen stored jobs and export Markdown and JSON.

To reproduce the real observation through the HTTP API, keep the server running and execute this in a second terminal. It downloads the small pinned reference on first use and prints the directory containing the report and plot. Once both artifacts and packages are cached, the default workflow runs offline.

```powershell
.\.venv\Scripts\python.exe -m src.sentinel.demo
```

On Linux and macOS use `.venv/bin/python` in place of the Windows interpreter path. Windows x64 is the locally validated platform. Docker Compose setup, the MCP client configuration and headless browser tests are described in [local operations](docs/LOCAL_OPERATIONS.md).

## How it works

```mermaid
flowchart LR
  A[Observation or event catalog] --> B[Validate, hash and register]
  B --> C[Detect or import candidates]
  C --> D[Investigate and compare pointings]
  E[Scientific knowledge base] --> D
  G[Optional hosted follow-up selection] --> D
  C --> F[Optional pretrained morphology]
  D --> H[Persist evidence and report]
  F --> H
  H --> I[Dashboard, HTTP API and MCP]
```

**Configuration.** No credentials are required for the baseline. To enable hosted reasoning, set `LLM_PROVIDER=groq` or `openrouter` and supply the matching API key in the environment. To load a local configuration file, add `--env-file .env` to the Uvicorn command. Keep real keys in the ignored file. Existing configurations can be extended using [.env.example](.env.example). Optional Jina embeddings and PostgreSQL use the `postgres` extra and require explicit indexing. Hosted calls may incur costs. One approved Groq run selected a receiver-log follow-up using a cited passage and consumed 779 tokens. [Hosted execution record](docs/results/hosted-investigation.json)

**HTTP API.** [Interactive OpenAPI documentation](http://127.0.0.1:8000/docs) describes request bodies. `POST /observations` registers the Voyager reference. `POST /observations/upload` accepts a raw file body. `POST /detections` and `POST /investigations` return job IDs. Poll `GET /jobs/{id}`. Completed detections expose `/candidates` and `/waterfall`, and completed investigations expose `/report` and `/report.md`. The service also exposes `/health`, `/models`, `/literature` and `/evaluation`. The default service binds to loopback and assumes one trusted operator.

## Evaluation and documentation

The detector recovered 3/3 seeded injected tracks with no extra hits, and 0/3 noise-only scans triggered. Two ON/OFF comparisons over synthetic spectra produced their expected findings. These small controlled experiments do not estimate the chance of extraterrestrial origin. [Measured evaluation and commands](docs/EVALUATION.md)

- [Delivery report](docs/FINAL_IMPLEMENTATION_REPORT.md) and [implementation history](docs/IMPLEMENTATION_LOG.md)
- [System architecture](docs/ARCHITECTURE.md), [observation pipeline](docs/DATA_PIPELINE.md) and [scientific concepts](docs/SCIENTIFIC_CONCEPTS.md)
- [Pretrained model integration](docs/MODEL_INTEGRATION.md) and [investigation workflow](docs/INVESTIGATION_WORKFLOW.md)
- [Known limitations](docs/KNOWN_LIMITATIONS.md) and [technical interview guide](docs/INTERVIEW_GUIDE.md)
