# Evaluation

| Experiment | Measured result | Interpretation |
| --- | --- | --- |
| Real GBT Voyager observation | Three hits at SNR ≥25. Strongest at 8419.297028 MHz, −0.377557 Hz/s, SNR 245.709610 | Demonstrates recovery of a drifting feature from telescope data. Independent truth labels for each hit are unavailable |
| Seeded detector benchmark | 3 true positives, 0 extra hits, 0 misses. Precision, recall and F1 each 1.0. Zero of three noise-only scans triggered | Three high-amplitude injected tracks and three Gaussian noise scans, 32 × 4096 cells each. Matching tolerances were 4.1 Hz and 0.07 Hz/s |
| Synthetic interference controls | Both expected decisions recovered across two pairs sharing one ON scan | A line continuing into OFF produced likely interference. A noise-only OFF left the ON hit unexplained. The two pairs share input and are too few to estimate real-world rejection rates |
| CPU MitraSETI | Three Voyager snippets scored narrowband_drifting as the leading label | Pretrained inference on 256 × 16 measurements resized to 256 × 64. Classifier accuracy and calibration remain unmeasured |
| Offline investigation graph | All seven labeled scenarios preserved measurements, passed citation attribution, completed the graph and produced the expected status, caveats and follow-up. Four of four retrieval probes found the intended passage in the top two | These rule and retrieval regressions do not measure scientific accuracy on unseen observations |
| Hosted Groq investigation | One accepted recommend_followup call using gpt-oss-120b, 546 input and 233 output tokens. It selected a receiver-log comparison citing the morphology passage | One credentialed request through the actual API investigation path. It preserved all three hits and the insufficient-evidence assessment |
| Resource sample | 16.50 s wall time and 682,696,704 bytes peak summed process-tree RSS in a Windows run of search and strongest-hit plot | Startup included, memory sampled every 0.1 s. Summed RSS may double-count shared pages. Different hardware and input shapes change resource needs |

The hosted provider returned token usage. Billing amount was unavailable. Provider fallback, invalid tool calls and injected unsupported assertions also have deterministic tests with mocked HTTP responses. The BLC1 literature case supplies historical context. Its original raw scans were not part of these benchmarks.

With a disposable PostgreSQL 16/pgvector instance, a real Chromium browser and CPU PyTorch enabled, pytest reported 33 passed, 1 skipped and one upstream deprecation warning in 53.00 s. The skipped test requires separate opt-in to a billable call. The approved live investigation already exercised Groq. The headless test verified the exported JSON against the actual report returned over MCP stdio. Linux container investigation `b289c6173aed4e32b23d6234ee6d1d5c` returned three Voyager hits with outbound networking disabled.

## Reproduce

Run from the repository root with the science environment active. The first two commands execute actual CPU detector searches. The third exercises the offline graph and retrieval cases.

```powershell
python -m src.sentinel.evaluation --output data/evaluation.json
python -m src.sentinel.evaluation --controls --output data/controls.json
python -m src.sentinel.workflow_evaluation --output data/workflow-evaluation.json
python -m pytest -q -rs
```

The API exposes saved results through GET /evaluation with kind equal to detector, controls, model, workflow, resources or hosted. Each artifact identifies its evidence type. [Detector runs](evaluation-results.json) · [ON/OFF runs](results/controls.json) · [Model scores](model-results.json) · [Workflow cases](results/workflow.json) · [Hosted trace](results/hosted-investigation.json) · [Resource measurement](real-search-resources.json)
