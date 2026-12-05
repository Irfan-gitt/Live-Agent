# Model integration

## Inference path

turboSETI 2.3.2 measures candidate frequencies, drift and SNR. MitraSETI supplies an optional morphology opinion for candidates with spectral samples. Its inputs are power snippets and its nine outputs are normalized model scores. The final origin assessment uses observational evidence. An event CSV contains externally reported measurements and lacks the power matrix required by this model.

SENTINEL uses upstream revision `c956832bc57d941a43978bd3a8034fcdc989a156`. The pinned checkpoint is 2,971,041 bytes, Git blob `ad1e82804a7f85c789eac5ce105df9c6818cb4fc` and SHA-256 `d006cefac02bb0fd57c33dc82c5f0e2b525b4f5ba7db464fd18092102fdd8452`. The downloader checks length and SHA-256, installs by rename and verifies cached content. Every inference checks the same file handle before passing it to PyTorch. The repository declares MIT and includes the checkpoint in its tree. The adapted network definition is shipped with its upstream MIT notice. Dataset-level rights and the upstream weights' detailed training lineage have not been independently established. [Pinned checkpoint and repository](https://github.com/samantaba/MitraSETI/tree/c956832bc57d941a43978bd3a8034fcdc989a156)

The adapter reproduces upstream candidate extraction by selecting 256 frequency channels around the measured frequency, clipping the window near band edges and retaining available times. It transposes to frequency × time, linearly resizes to 256 × 64 using SciPy and standardizes each snippet. Resampling 16 times to 64 in Voyager interpolates the measurements. The model applies a per-time spectral CNN, sinusoidal positional encoding, a two-layer, four-head Transformer, time averaging and a classification head. We use CPU, weights-only loading and strict state-dictionary validation. Failed loading cannot silently produce scores from a randomly initialized network. [Classifier implementation](https://github.com/samantaba/MitraSETI/blob/c956832bc57d941a43978bd3a8034fcdc989a156/inference/signal_classifier.py) · [Candidate extraction](https://github.com/samantaba/MitraSETI/blob/c956832bc57d941a43978bd3a8034fcdc989a156/pipeline.py)

The output order is narrowband drifting, narrowband stationary, broadband, pulsed, chirp, terrestrial interference, satellite interference, noise and the upstream label `candidate_et`. These are experimental model labels. The training script synthesizes example spectrograms. The repository's general claims about real training data do not independently establish which samples trained this artifact. SENTINEL treats the scores as uncalibrated and makes no source-origin inference from them. [Training code](https://github.com/samantaba/MitraSETI/blob/c956832bc57d941a43978bd3a8034fcdc989a156/scripts/train_model.py)

## Reproduce CPU inference

From the repository root, with the optional CPU runtime installed, the model fetch is 2.97 MB. Set `MODEL_CHECKPOINT_PATH` to change the default location under `data/models/`. The acquisition step is explicit.

```powershell
uv sync --locked --extra science --extra pretrained --no-build
.\.venv\Scripts\python.exe -m src.sentinel.models --fetch
.\.venv\Scripts\python.exe -m src.sentinel.observation --voyager
.\.venv\Scripts\python.exe -m pytest -q tests/test_science.py -k pinned_model_real_inference
```

On Windows, PyTorch 2.15.0+cpu loaded the actual state dictionary. The three strongest measured Voyager hits all produced `narrowband_drifting` as their highest-scoring morphology. The bundle records all nine scores per candidate and the snippet dimensions. Measured single-hit latencies were 0.124, 0.139 and 0.058 s after imports, inclusive of extraction, checkpoint verification, model construction and forward pass. These three correlated snippets supply no classifier precision, recall, calibration or ET-origin ground truth. [Measured inference outputs](model-results.json)

## DeepSeti decision

Revision `636768e9bbb97052295f69b4c1045dfd3ad49405` contains two HDF5 encoder artifacts. The upstream example uses an anchor observation, legacy Keras, TensorFlow 1.x and CuDNNLSTM layers. Its output ranks representations relative to the anchor. The repository has no recognized license and the documented requirements file returned HTTP 404 during feasibility checks. Deployment and checkpoint execution remain unresolved. The model-availability endpoint returns the reason. No weights were trained or substituted. No verified public hosted scientific inference endpoint was identified for either model. [DeepSeti source](https://github.com/PetchMa/DeepSeti/tree/636768e9bbb97052295f69b4c1045dfd3ad49405)
