# Dashboard, MCP and containers

## Dashboard

Start the API from the project root with the locked science environment.

```powershell
uv sync --locked --extra science --no-build
.\.venv\Scripts\python.exe -m uvicorn src.sentinel.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. Backend-generated OpenAPI is at `/docs`. Choose an existing observation, import a local HDF5, filterbank or CSV file, or load the verified Voyager reference. Submit a detection. The dashboard polls the job ID and displays its terminal outcome. Choose a candidate to view a frequency-centered waterfall. Event catalogs contain candidate records and omit spectra. A completed off-target detection from a different observation can be selected for comparison. Open an investigation to inspect its evidence and export JSON or Markdown. The run selectors recover stored jobs after a page reload.

## Read-only scientific MCP tools

Run the API first. Configure a local MCP client with the absolute path to the project's Python interpreter as its command, the repository root as the working directory and the arguments below. Use stdio transport. `SENTINEL_API_PORT` can override port 8000. The bridge connects to loopback and sets request timeouts and a 2 MB response cap.

```text
-m src.sentinel.mcp_server
```

| Tool | Inputs | Result |
| --- | --- | --- |
| search_observations | Optional target substring and limit 1–100 | Matching stored observation metadata |
| get_candidates | Detection ID and optional limit 1–100 | Measured candidate records |
| investigation_status | Investigation ID | Job status and progress |
| get_report | Completed investigation ID | Structured evidence report |
| search_literature | Search text of 1–200 characters | Ranked passages with citations |

## Container service

From the repository root, run `docker compose up --build --wait`. Visit the same loopback URL. Compose uses the named volume `sentinel-data` for observations, jobs and results. The container runs as a non-root account and publishes only the loopback port. `docker compose stop` preserves the volume. The image and workflow pin upstream versions or manifest digests; review each pin when updating.

The optional `vector` profile adds PostgreSQL with pgvector on the private Compose network. Set `POSTGRES_PASSWORD`, `SENTINEL_PG_DSN` with host `postgres`, and `EMBEDDING_API_KEY` for Jina in the service environment. For the DSN use database and user `sentinel`; URL-encode password characters when necessary. Start with `docker compose --profile vector up --build --wait`. Indexing uses hosted embeddings and may incur charges. Once that operation is authorized, run `docker compose exec sentinel python -m src.sentinel.retrieval index`. The default workflow uses local retrieval. Keep credentials out of source control and exported reports.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_server.py
node --check src/sentinel/dashboard/static/app.js
docker compose --profile vector config --quiet
```

For opt-in end-to-end browser testing, first cache the reference with `python -m src.sentinel.observation --voyager`. Set `SENTINEL_TEST_BROWSER` to an installed Chromium-based browser executable. Run `python -m pytest -q tests/test_dashboard_browser.py` from the science environment. This launches an isolated local API, temporary database and headless browser profile, uses a copy of the cached observation, and selects offline investigation. The test checks actual candidate rows, waterfall image decoding, report text and JSON export.
