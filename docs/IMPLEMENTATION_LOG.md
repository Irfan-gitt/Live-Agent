# SENTINEL implementation log

## Phase tracker

| Phase | State | Acceptance evidence or next deliverable |
| --- | --- | --- |
| 0 · Feasibility | Implemented and tested on Windows x64 | Verified real Voyager file, bounded ingestion, CPU drift search, seven offline tests |
| 1 · Scientific baseline | Implemented and exercised | HDF5, filterbanks, event catalogs, signed drift recovery, candidate records, waterfall and ON/OFF controls |
| 2 · Pretrained inference | MitraSETI executed on CPU | Three Voyager snippets scored with the pinned checkpoint. DeepSeti remains unavailable |
| 3 · Investigation | Implemented and exercised | Six-node LangGraph, attributed hybrid retrieval and a real hosted Groq follow-up. Jina and OpenRouter have no live measurements |
| 4 · API and persistence | Implemented and exercised | SQLite jobs, HTTP API, tested dashboard, read-only MCP, exports and restart recovery |
| 5 · Evaluation and delivery | Local delivery validated | Detector, model, control, graph, browser, MCP and cloud results below. Remote CI remains unverified |

## 2026-12-03 · Real observation feasibility

The repository root contains the existing Python project and lockfile. The project specification and original blank log template are under `SENTINEL/`. The initial application was a single print statement. Development and demo commands below run from the repository root.

### Implementation and environment

Added the optional science stack to `pyproject.toml` and `uv.lock`. Windows x64, CPython 3.11.9 and uv 0.12.18 successfully imported the science stack and executed the native CPU search. The existing LangChain 1.5.2, LangGraph 1.2.25 and langchain-groq 1.2.1 dependencies remain available. Docker CLI was present but its engine pipe was unavailable. WSL distribution enumeration returned access denied. Neither was necessary for the successful run.

`src/sentinel/observation.py` streams a fixed, revision-pinned reference into a temporary file, checks the upstream Git blob ID and byte count, then publishes the verified file by rename. Reuse verifies the cache. The default transfer limit is 250 decimal MB, configurable with `MAX_DOWNLOAD_MB` or `--max-mb`. The inspector validates dimensions and axis metadata, bounds the size of an individual decompressed HDF5 chunk, reads one power sample and hashes the file. The default chunk budget is 32 MB. The chunk limit governs data reads, not total process memory. Local BL HDF5 files can be inspected with `--file`. Downloaded data and raw search outputs live under ignored `data/`.

| Library | Windows version tested | Upstream license |
| --- | --- | --- |
| [NumPy](https://pypi.org/project/numpy/1.26.4/) | 1.26.4 | BSD-3-Clause, bundled components have additional notices |
| [SciPy](https://pypi.org/project/scipy/1.17.1/) | 1.17.1 | BSD-3-Clause, bundled components have additional notices |
| [h5py](https://pypi.org/project/h5py/3.16.0/) | 3.16.0 | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | 3.10.6 | Matplotlib license, PSF-derived |
| [blimpy](https://github.com/UCBerkeleySETI/blimpy) | 2.1.4 | BSD-3-Clause |
| [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti) | 2.3.2 | MIT |

At inspection, PyPI listed NumPy 2.5.5 and SciPy 1.18.1 as requiring Python 3.12+. The baseline selects NumPy 1.x for legacy library compatibility. blimpy pins pyparsing 2.4.7 and imports deprecated pkg_resources. The environment locks setuptools 80.10.2 below the removal boundary. blimpy emitted a deprecation warning during the successful search.

### Data provenance

Berkeley documents Voyager as a spacecraft calibration target. The GBT tutorial points to a roughly 504 MB filterbank, above the project cap. The legacy small-file HTTPS host failed hostname verification. The historical turboSETI repository includes a complete 50,549,227-byte single-coarse-channel HDF5 file. Its pinned Git tree gives an independently checkable size and blob ID. Berkeley publicly releases observations for analysis. A separate data-specific redistribution license for this file was not established, so the demo retrieves it from upstream. The tutorial repository’s GPL-3.0 and turboSETI's MIT license are software licenses. [Berkeley data release](https://seti.berkeley.edu/listen/data.html) · [Voyager tutorial](https://github.com/UCBerkeleySETI/breakthrough/tree/master/GBT/voyager) · [pinned observation](https://github.com/UCBerkeleySETI/turbo_seti/blob/dbfb5e35edf6a7f384d0da9bc6da14b6bc6e0395/test/Voyager1.single_coarse.fine_res.h5)

| Acquired | Target | Git blob SHA-1 | Local SHA-256 |
| --- | --- | --- | --- |
| 2026-12-03 | Voyager1 | `42a41e5c2564afc8e73dc7b23cece3e3123f15d6` | `c9a9a54f4140e3754ffb2455fae4eeb2eb70c8207123116ee953e4fce15c36ac` |

The reader measured 16 integrations × 1 IF × 1,048,576 channels, telescope ID 6, start MJD 57650.78209490741, and 18.253611008 s per integration. Channel centers descend from 8421.386717353016 to 8418.457032646984 MHz with a signed step of −2.7939677238464355 Hz.

BLC1 is reserved for an interference case study. The publication and the archive search identify the investigation. Raw BLC1 file size, license and local ingestibility remain unverified. No BLC1 observation was downloaded or scored. [Sheikh et al.](https://doi.org/10.1038/s41550-021-01508-8) · [archive search](https://seti.berkeley.edu/opendata/?onLoad=1&paperName=Sheikh21b)

### Model and provider feasibility

GitHub recursive-tree and release API checks located actual model artifacts in both repositories. Neither had release assets. Neither checkpoint was executed. No model was trained and no hosted inference or GPU job was invoked.

- **MitraSETI.** Revision `c956832bc57d941a43978bd3a8034fcdc989a156` includes a 2,971,041-byte PyTorch checkpoint and 4,899,596-byte calibration JSON. The repository declares MIT. Upstream documents a 256-frequency × 64-time spectrogram, per-spectrogram standardization, convolutional spectral features, a temporal Transformer, and nine morphology/interference labels including noise and an upstream ET-candidate label. CPU inference is documented through the pipeline’s model argument. The real sample has only 16 time bins. Phase 2 must reproduce the extraction and shape handling and verify the checkpoint's output before using classifications. The repository license and tree establish availability. Weight-specific provenance, accuracy and calibration still need evaluation. [Pinned model and instructions](https://github.com/samantaba/MitraSETI/tree/c956832bc57d941a43978bd3a8034fcdc989a156)
- **DeepSeti.** Revision `636768e9bbb97052295f69b4c1045dfd3ad49405` includes two encoder HDF5 artifacts of 1,446,072 and 1,427,384 bytes. Upstream shows a TensorFlow 1.x/Keras workflow with an anchor observation and a ranked search output. The model code uses convolutional layers and LSTM/CuDNNLSTM. GitHub returned no recognized repository license and the documented requirements.txt URL returned 404. An exact compatible preprocessing/runtime combination and permission to redistribute the weights remain unresolved. Defer integration. [Pinned DeepSeti repository](https://github.com/PetchMa/DeepSeti/tree/636768e9bbb97052295f69b4c1045dfd3ad49405)
- **Hosted reasoning.** Groq lists tool calling for openai/gpt-oss-120b and openai/gpt-oss-20b. These are candidates for investigation and lower-cost routing respectively. Account-level availability and tool behavior were not exercised. The future workflow will send measured candidate features and citations. This run used zero billable inference calls. [Groq tool support](https://console.groq.com/docs/tool-use/overview)

### Commands, tests and measured results

Environment inspection used `git status --short --branch`, `rg --files --hidden` with environment exclusions, `.\.venv\Scripts\python.exe -VV`, `uv --version`, `wsl -l -q` and `docker version --format '{{.Server.Version}}'`. The initial sandboxed uv inventory hit an inaccessible cache and the GitHub metadata probe hit WinError 10013. Approved network access allowed the package and source checks. The source checks used GitHub's repository, recursive Git tree, releases and contents endpoints, plus PyPI's per-project JSON metadata. The commit IDs and blob ID above identify the results independently of branch changes.

```powershell
uv sync --locked --extra science
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.sentinel.observation --voyager
New-Item -ItemType Directory -Force data/voyager-search | Out-Null
.\.venv\Scripts\turboSETI.exe data/Voyager1.single_coarse.fine_res.h5 -M 2 -s 25 -n 1 -p 1 -o data/voyager-search
Get-Content data/voyager-search/*.dat
```

The clean dependency resolution and install, fresh and cached Voyager ingestion, and turboSETI CPU search all exited 0. The search used one coarse channel, one worker, maximum drift magnitude 2 Hz/s and minimum SNR 25. turboSETI reported 0.10 min search time. Its output file contains these three top-hit rows, sorted here by SNR.

| Uncorrected frequency (MHz) | Drift (Hz/s) | turboSETI SNR |
| ---: | ---: | ---: |
| 8419.297028 | −0.377557 | 245.709610 |
| 8419.274374 | −0.397966 | 31.220858 |
| 8419.319368 | −0.397966 | 30.612333 |

The target is a known human-made transmitter. These are measurements from one pointing. Independent origin attribution for each feature requires comparison evidence. Precision, recall, false-positive rate and peak memory remain unmeasured.

`tests/test_observation.py` returned **7 passed in 0.54s**, exit 0. Small synthetic files isolate signed axis conversion, header mismatch, invalid HDF5, file and chunk limits, download cap and truncated-cache errors. Real telescope measurements above came from the separate end-to-end commands. CI and API endpoints are planned for later phases.

## 2026-12-03 · Dependency and external-source review

The initial installed inventory contained 82 package/version pairs, all present in the project lock. The Windows OSV check found three advisory entries against setuptools 80.10.2 (GHSA-h35f-9h28-mq5c, PYSEC-2026-3447 and GHSA-xmj3-9gf7-h52w). Updated the science dependency and lock to setuptools 84.2.1. The corrected setup and search commands in README supersede the historical commands above. [Setuptools release notes](https://setuptools.pypa.io/en/latest/history.html)

The new search launcher supplies the three legacy imports used by these pinned blimpy and turboSETI releases through Python's standard library while importing the detector. Existing scientific packages and algorithms are untouched. The Voyager downloader now checks the SHA-256 recorded during Phase 0 as well as the upstream Git blob checksum on both download and reuse. This SHA-256 is a local integrity pin. Upstream provenance comes from the pinned Berkeley Git revision.

| Verification command or check | Observed result |
| --- | --- |
| `uv sync --locked --extra science --no-build` | Exit 0, installed patched setuptools from a wheel |
| `uv audit --locked` | Exit 0, 83 packages checked, zero known vulnerabilities or adverse project statuses |
| Lockfile source regression test | External packages use the official HTTPS PyPI registry. All locked artifacts use its HTTPS file host and specify SHA-256 |
| `.\.venv\Scripts\python.exe -m pytest -q` | 9 passed in 0.63 s, including rejection of a mismatched reference SHA-256 |
| README Voyager ingestion and search commands, output under `data/audit-search` | Exit 0. The three-hit candidate file matched the Phase 0 output byte for byte (SHA-256 `e5e9651bb1bf747cfe939fc5a5d4f791786093c881e771476ffb6b8a7a4b70b6`) |

Scope was package provenance, recorded artifact integrity, published Python package advisories and the reference observation. The checks do not certify native library internals or the safety of arbitrary third-party HDF5 files. No external model checkpoint was loaded.

## 2026-12-03 · Scientific baseline and pretrained inference

**Implementation.** Added the bounded file readers, CSV catalog import, turboSETI subprocess adapter, normalized candidate schema and plotting functions in `src/sentinel/science.py`. A successful search now returns reusable records with SHA-256 observation identity, a candidate ID, MHz, Hz/s, SNR and the measuring tool. The adapter prepares a single-IF search segment and bounds the padded search grid, wall time and output record count. This prevents unsupported products from silently exhausting the science worker. Frequency pooling gives an overview of a wide band; a centered plot shows the actual candidate neighborhood.

**Pretrained model.** Added `models.py`, the adapted network in `mitra_arch.py`, and its upstream MIT notice. Verified the 2,971,041-byte checkpoint against a pinned SHA-256. The initial uv attempt let the PyTorch index participate in resolving setuptools, which prevented a compatible solve. Restricted the index to torch and kept general dependencies on PyPI. After authorization for the CPU download, `uv sync --locked --extra science --extra postgres --extra pretrained --no-build` installed torch 2.15.0+cpu. Native Windows inference succeeded on all three Voyager snippets. The adapter checks weights before loading and does not train a model. DeepSeti's legacy dependencies and unresolved license remain documented in [model integration](MODEL_INTEGRATION.md).

**Results.** Six science tests including actual CPU inference passed in the model verification run. The real adapter and plot returned three Voyager hits and a readable PNG. Search plus plot took 16.50 seconds with 682,696,704 bytes maximum sampled summed process-tree RSS. The 50.55 MB input cap and a process memory limit are different quantities. Full scores, versions, timings, checksums and provenance are in [model results](model-results.json) and [resource measurements](real-search-resources.json).

## 2026-12-03 · Retrieval, agents and verification

Implemented `retrieval.py`, `knowledge.jsonl`, `providers.py`, `workflow.py` and `workflow_evaluation.py`. Eight original, attributed summaries support a bounded scientific corpus. Local BM25 and curated concept vectors work offline. Optional Jina embeddings and PostgreSQL/pgvector use a corpus fingerprint to reject stale vectors. The graph carries measured records through supervisor, signal, interference, research, verification and reporting nodes. Each completed node records latency. Comparing an independent OFF pointing requires compatible metadata and detector thresholds. Each origin finding has an explicit evidentiary basis.

A hosted tool can choose a constrained follow-up and cite one of the passages actually returned. Free-form provider responses do not enter the scientific assessment. Mock transport tests exercised fallback, invented citations and unsupported origin claims. `python -m src.sentinel.workflow_evaluation --output docs/results/workflow.json` produced seven completed scenarios and four successful retrieval probes. [Workflow internals and commands](INVESTIGATION_WORKFLOW.md)

A separately authorized API investigation over the real Voyager detection invoked Groq's gpt-oss-120b once. The provider reported 546 prompt and 233 completion tokens. Tool selection took 1051.01 ms, selected an instrument check with a valid morphology citation and left the origin finding at insufficient evidence. No Jina or OpenRouter call was made. Billing amount was not returned. [Sanitized hosted trace](results/hosted-investigation.json)

## 2026-12-03 · Service, dashboard and MCP

Implemented the SQLite WAL registry in `storage.py`, bounded job manager and HTTP interface in `api.py`, read-only MCP bridge in `mcp_server.py`, dashboard under `src/sentinel/dashboard/`, and HTTP export CLI in `demo.py`. SQLite stores observation identity, job parameters, state, progress, terminal errors and JSON results. The service marks work interrupted by a restart as failed. A cancelled worker cannot publish a completed result. The dashboard lists saved runs, supports upload and search, shows candidate-centered waterfalls and morphology output, and exports Markdown and JSON. The local entry point is `python -m src.main`.

Starting Uvicorn, then running `python -m src.sentinel.demo`, produced investigation `24d71f14b94149c082e3ecba30028d23` from three candidates. The report preserves each measured hit, cited background, missing controls and next observations. The service tests also exercised malformed uploads, byte caps, a duplicated upload, cross-origin request rejection, terminal job states, persisted reports after restart and event catalogs without spectra. Output examples are retained in [docs/results](results/voyager.md).

During final validation the managed browser renderer initially crashed. Running headless Chrome with the normal desktop permissions exposed a separate MCP issue: the legacy unparameterized dictionary return annotation emitted report text without the structured JSON field. Updating the tool return type to `dict[str, Any]` fixed the protocol response. The final browser test uses actual stdio MCP initialization, lists tools, calls the report tool and checks its structured payload against the HTTP export.

## 2026-12-03 · Evaluation and delivery

Added the detector benchmark and paired-control benchmark to `evaluation.py`. Ran `python -m src.sentinel.evaluation --output docs/evaluation-results.json` and `python -m src.sentinel.evaluation --controls --output docs/results/controls.json`. The first benchmark recovered all three labeled tracks, emitted zero extra hits and had zero triggered noise-only scans across three negatives. The second used actual detector output on three synthetic spectra. A continuing track was correctly matched after a 128 s separation; a noise-only control retained the ON candidate for follow-up. Two of two decisions matched the constructed ground truth. [Evaluation details](EVALUATION.md)

Added Docker/Compose, GitHub Actions, example configuration, operational instructions and a technical interview guide. The CI workflow installs locked wheels, audits dependencies, runs Ruff and pytest with an isolated pgvector service and builds the Linux container. Checking the pytest console entry point revealed that the repository root was absent from its import path. Explicit pytest project configuration fixed discovery for both invocation styles. No CI workflow was submitted or claimed as remotely executed.

The final lock audit returned zero known vulnerabilities or adverse project statuses in 115 checked packages. The source test restricts torch to its official CPU index and the other dependencies to PyPI and validates per-artifact hashes. Docker Desktop was initially stopped. Starting its existing WSL2 engine made live container validation possible. PostgreSQL 16 with pgvector was run in a dedicated disposable database with loopback networking and a temporary password. Indexing twice and querying that database passed using deterministic test embeddings. Those SQL results verify persistence and retrieval independently of the hosted embedding API.

The full local suite with Chrome, CPU PyTorch and pgvector enabled returned **33 passed, 1 skipped, 1 warning in 53.00 s**. The skipped test would issue another billable provider request; the authorized live investigation above exercised that path separately. The warning was upstream pyparsing's deprecated sre_constants import. Ruff, JavaScript syntax checking and Compose configuration checks succeeded. See [delivery report](FINAL_IMPLEMENTATION_REPORT.md) for setup and artifacts.

Docker engine 29.6.2 built the default Linux image with Python 3.11.18 and 98 installed packages. A disposable non-root container mounted only the verified Voyager file read-only and ran with outbound networking disabled. The first smoke harness queried the service before it was ready and PowerShell treated stderr as a terminating error. After readiness polling, `python -m src.sentinel.demo` inside the container exited 0, returning three hits and insufficient evidence for investigation `b289c6173aed4e32b23d6234ee6d1d5c`. Both temporary test containers were stopped; the local validation image was retained.

## 2026-12-03 · Live radio monitor

Added /live, the background e-CALLISTO and SatNOGS acquisition loop, receiver FITS uploads, bounded raw evidence retention and timestamped SQLite history. The monitor computes transient and persistent-line screening scores from actual spectral power. Human spacecraft observations are displayed using SatNOGS catalog evidence. A flag in a solar spectrum retains an unverified origin. Added an optional RTL-SDR IQ-to-FITS adapter and documented its timing assumptions. See [live monitor operation](LIVE_MONITOR.md).

Verified a published NORWAY-EGERSUND file from 16:15:03 to 16:30:03 UTC, 193 distinct channels and 3,600 measurements per channel. Screening retained a brightening at 18.933 MHz near 16:17:00 UTC. Original compressed input SHA-256 was `35e003cc2f3991f937f7242a2045268dd6d0490a54f7c6f5bb39c80074dc8287`. SatNOGS independently reported CANVAS (NORAD 68635), station EU1AEM, tuned to 437.25 MHz, with one demodulated record. The two observations refer to different receivers and times. [Spacecraft observation](https://network.satnogs.org/observations/15568115/)

Ran `python -m pytest -q -rs` in the science environment: 34 passed, 3 opt-in checks skipped and one upstream warning in 34.10 s. New tests cover flagging, quiet data, signed spectral ordering, evidence retrieval and restart, oversized/malformed input, catalog selection and a known IQ tone. Ruff and JavaScript syntax checks passed. A separate real Chrome check decoded a 480-column waterfall and rendered the saved alert and 20 spacecraft records from the running API. The initial browser probe ran before the DOM was ready; waiting for the rendered data resolved it. The public continuous Radio Jove audio endpoint timed out, so the service uses published spectra and reports publication latency. No RTL-SDR hardware run or cloud inference was performed.

## 2026-12-04 — Unidentified live signal archive

Added a filesystem export in `live.Monitor` so an operator can browse flagged measurements without opening SQLite. New public and uploaded scans share the same save path. Each flagged scan writes provenance, measured events and origin to JSON, plus its original FITS bytes and preview. Stable scan directories prevent duplicate exports, and each file is published by atomic replacement. On startup existing flags are reconciled from the database. Missing historical bytes stay unavailable. The filesystem copy survives database eviction and consumes additional disk space.

Backfilled the default data directory and verified the original SHA-256 against the stored digest for all 13 exported scans. Extended the live integration test to check duplicate and quiet submissions, file contents and restoration after restart. Offline suite: 34 passed, 3 opt-in integrations skipped, 1 upstream deprecation warning in 23.89 s. Ruff passed for both changed Python files.
