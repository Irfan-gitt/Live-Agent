# Investigating a candidate

Open an investigation report and locate its observation checksum, candidate ID and detector version. Those fields identify the input and measurement. Read the per-candidate finding before the overall status. A report containing different candidate assessments uses **insufficient evidence** at the investigation level and preserves each individual assessment.

## How the graph reaches a finding

| LangGraph node | Input and work | Evidence in the report |
| --- | --- | --- |
| Supervisor | Select provenance fields from the registered observation | Checksum, target, telescope, spectral axis, time and applied search settings where available |
| Signal | Validate finite measured frequency, drift and SNR, check unique candidate IDs and observation ownership | Detector records |
| Interference | Compare an optional independent OFF pointing with the ON measurement | Matched candidate ID, frequency residual in Hz, tolerances and comparison limitations |
| Research | Select a literature query from reference identity and comparison results, then run hybrid retrieval | Source IDs, titles, topical metadata, original project-written summaries and source links |
| Verification | Compare reported measurements against the inputs, resolve citations against the corpus and validate the basis for origin labels | Checked measurements and a categorical follow-up action where hosted reasoning is enabled |
| Report | Assemble per-candidate conclusions, alternatives and follow-ups | JSON report and Markdown export |

The graph runs six nodes with a default ten-step LangGraph limit and an outer 55-second timeout. A trace records elapsed time for each completed node. The API job carries the investigation ID and any terminal failure state.

### What an OFF comparison can establish

The observations must have distinct checksums and target labels, the same telescope identifier, valid resolutions, overlapping bands, equal detector SNR and maximum-drift thresholds, and start times within 30 minutes. For each candidate the graph estimates its OFF frequency from the ON frequency plus measured drift multiplied by elapsed seconds. It allows a frequency tolerance of one channel width from each observation plus the accumulated drift uncertainty. The latter uses one channel per sampled time span from each observation. A bisected lookup finds OFF hits in that interval, then checks drift agreement. A match supports **likely interference**. A covered candidate with no reported OFF match remains **unexplained**. Missing settings or coverage give **insufficient evidence**.

These are screening heuristics. The target names do not measure true angular separation. Spectral channel widths and thresholds do not measure the receiver noise temperature, sidelobe response or effective gain. A telescope can detect a strong celestial source in multiple pointings. Inspect the raw scans and observing logs before attributing an astrophysical origin, a sidelobe response or a local emitter. The BLC1 investigation illustrates how electronic interference survived an initial ON/OFF selection. [Sheikh et al.](https://arxiv.org/abs/2111.06350)

## Scientific knowledge retrieval

The bundled JSONL file contains eight original short summaries of openly readable sources. Each passage keeps its ID, topic, title and source URL. A search computes BM25 scores over token counts and a cosine similarity over seven curated astronomy concept groups. Reciprocal-rank fusion combines those ranks. A small title-coverage bonus reranks results. The offline vectors encode a limited vocabulary, which can miss specialized terms. Run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.sentinel.retrieval search "BLC1 intermodulation"
.\.venv\Scripts\python.exe -m src.sentinel.workflow_evaluation --output docs/results/workflow.json
```

To ingest an additional local document you have permission to use, pass its source metadata and a new output filename. The importer reads UTF-8 text and preserves context with windows of 192 words and 32-word overlap. The extra corpus is loaded alongside the bundled literature. A citation ID must be unique across both.

```powershell
.\.venv\Scripts\python.exe -m src.sentinel.retrieval ingest --source notes.txt --output notes.jsonl --id observing-notes --title "Observing notes" --topic verification --url https://example.org/observing-notes
$env:SENTINEL_KNOWLEDGE_JSONL = "notes.jsonl"
```

For hosted semantic retrieval, install the project's `postgres` extra, configure `SENTINEL_PG_DSN` and `EMBEDDING_API_KEY`, and explicitly run `python -m src.sentinel.retrieval index`. Indexing uses Jina passage embeddings at 256 dimensions and writes the complete corpus in one PostgreSQL transaction. The fingerprint includes passage contents and the embedding model. Searches use Jina query embeddings and pgvector cosine distance for that fingerprint. Each search records the retrieval mode actually used, including any fallback after a missing index, connection or provider failure. Indexing and query embeddings can incur provider charges. The default model is `jina-embeddings-v3`. [Jina embeddings](https://jina.ai/embeddings/) · [pgvector](https://github.com/pgvector/pgvector)

## Hosted tool selection and cost

Set `LLM_PROVIDER` to `groq` or `openrouter` and supply the corresponding API key to enable hosted follow-up selection. The default is `offline`. The first model receives candidate counts, strongest-hit measurements and up to four cited passages truncated to 300 characters each. The input messages must fit within 6,000 UTF-8 bytes. Each provider call allows at most 12 seconds. The default output limit is 256 tokens per call and the hard ceiling is 512. At most two calls occur per investigation. Failures can still consume provider tokens. Usage is recorded when returned. No dollar estimate is inferred for missing usage.

The primary model defaults to `openai/gpt-oss-120b`. A second attempt defaults to `openai/gpt-oss-20b` on the other provider when its key is configured, or the same provider otherwise. Override via `PRIMARY_MODEL` and `ROUTER_MODEL`. The model proposes a structured `recommend_followup` tool call. The validator accepts only a reviewed action and supporting source-ID pair drawn from the supplied passages. Free-form provider text and raw response bodies are discarded. On failure the report records the failure category and uses deterministic follow-up guidance. [Groq tool support](https://console.groq.com/docs/tool-use/overview) · [OpenRouter tool calling](https://openrouter.ai/docs/guides/features/tool-calling)

## Validation scope

Seven labeled synthetic-record scenarios checked measurement preservation, classification rules, citation attribution, graph completion, follow-ups and uncertainty. All six checks passed in each case. Four retrieval queries found the expected item in the first two results. These samples exercise explicit rules. They do not estimate astronomical performance on unknown sources or a hosted model's scientific accuracy. See [the measured workflow benchmark](results/workflow.json).

The provider regression tests exercise mocked HTTP responses, including fabricated citations, invalid actions, unsupported origin claims and fallback. A separate authorized live Voyager investigation accepted a Groq tool call on its first attempt and recorded 779 tokens. No embedding requests were made. `SENTINEL_LIVE_PROVIDER_TEST=1` enables the billable provider smoke test. `SENTINEL_TEST_PG_DSN` enables the database round trip using local deterministic test embeddings. [Live tool result](results/hosted-investigation.json)
