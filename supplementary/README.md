# ABC2027 UWB fall localization: reproducible supplementary material

This archive contains **code, all six selected checkpoints, configuration, and instructions**.
No radar recordings, ground-truth dataset, Google credentials, or Drive access are required from the authors.
Obtain the official challenge dataset separately (see `DATA_SETUP.md`).

## 1. What is reproduced?

The frozen system is four base CNN-TCN models plus two context CNN-TCN models,
75/25 probability blending, E35 anchor decoding, and D08 dual-context event rescue.
Its **development mean event F1 is 0.8320413436692506**, averaged over tIoU 0.1, 0.3, and 0.5.
This is not accuracy, not an independent test score, and not a claim of online detection.
Validation was used repeatedly for checkpoint/model selection.

Two different workflows are provided:

* **Reproduce with included weights:** rerun raw validation CIR through the six saved networks;
  verify per-member probabilities, event boundaries/order, and official counts against the historical artifacts.
* **Train from scratch:** train six new networks with the fixed recipe and report their actual score.
  Random seeds alone cannot guarantee bit-identical weights or the exact historical score across hardware/software.
  Historical best checkpoints are not loaded by `train.py`.

## 2. Install on a clean machine

Use Python **3.13** (tested with 3.13.7), a recent NVIDIA driver supporting CUDA 13.0,
and an NVIDIA GPU. The frozen validation replay was tested on Windows with an RTX 3050 **6 GB**.
CPU inference is supported but slower. Full training requires CUDA.
Other operating systems/hardware have not been independently certified by this package.

From the extracted archive directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS shell, instead:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements-lock.txt
python run.py verify
python tests/smoke.py
```

`requirements-torch.txt` selects PyTorch 2.11.0 from the CUDA 13.0 index.
`requirements-lock.txt` pins the remaining tested packages from PyPI. Install these in two separate commands
to avoid conflicting package versions across the two indexes.
The CUDA runtime is supplied by PyTorch; the system NVIDIA driver must still be compatible.
If activation is restricted, invoke `.venv\Scripts\python.exe` directly instead of changing system policy.
For CPU-only use, install the same PyTorch version from its CPU index and install the remaining dependencies;
use `--device cpu`. This alternate environment is not the recorded GPU reference environment.

Reserve approximately **40 GB free disk space beyond the dataset** for full training caches and outputs.
Inference processes one stream at a time and needs temporary disk space for continuous features.
Do not interpret this disk recommendation as a measured minimum RAM/VRAM requirement for scratch training.

## 3. Reproduce the reported result

```bash
python run.py validate --data-root /path/to/official/data --output results/validation
```

The data root contains `streams/val/stream_00.h5` through `stream_04.h5`,
`streams_events.csv`, and `src/abc2027/evaluate.py`.
Use quotes around paths containing spaces. No Drive mounting or previous notebook is necessary.

Expected official event-level results:

| tIoU | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| 0.1 | 58 | 4 | 9 | 0.8992248062 |
| 0.3 | 55 | 7 | 12 | 0.8527131783 |
| 0.5 | 48 | 14 | 19 | 0.7441860465 |

The evaluator greedily matches predictions one-to-one in descending score order.
Ignored zones are handled by the official `ignore_flagged=True` policy, including the 2 s margin.
Counts are pooled across streams, not averaged per stream.

```text
F1(theta) = 2*TP(theta) / [2*TP(theta) + FP(theta) + FN(theta)]
mean F1 = [F1(0.1) + F1(0.3) + F1(0.5)] / 3
        = 0.8320413436692506
```

The replay must produce `validation_verification.json` with `status: PASS`.
It checks raw-H5 inference against saved probabilities (`rtol=1e-5`, `atol=2e-6`),
event intervals/order, and official TP/FP/FN at all four reported thresholds.
No fallback to cached historical probabilities is allowed. Completed streams from this new run may be resumed
only under an identical model/code/runtime/input checksum contract.
On a mismatch, use a new output directory and investigate; do not retune thresholds to force the reference score.

## 4. Train from scratch

```bash
python train.py --data-root /path/to/official/data --output results/scratch --check-only
python train.py --data-root /path/to/official/data --output results/scratch --run-tag repeat_01
```

The program executes eleven readable `training_steps/*.py` files in order:
data audit; continuous signal cache and train RMS; backbone; evaluation; four base runs;
base export; context features/scaler; context architecture; temporal inference definitions;
two context runs; final fusion/export. `configs/training.json` documents the fixed recipe.
The step files are authoritative executable configuration; no new hyperparameter search is performed.

* 2048 sampled windows/epoch, batch 8, float32, 50% evaluable-event centered + 50% uniform.
* Train-only RMS and context mean/std; ignored frames and margins masked from direct loss.
* AdamW, LR 3e-4 to 3e-5, 2 warmup epochs, weight decay 1e-4, gradient norm clip 5.
* Four base runs: seeds/positive weights `(3407,1), (2027,1.5), (3407,2), (2027,1)`; dropout 0.15.
  At most 30 epochs, minimum 10, early-stopping patience 8. Four fixed checkpoint-selection decoders.
* Two context runs: seeds 2027/3407, 30 epochs, fixed D08 checkpoint selection.
* Architecture metadata contains a 1024-window smoke-test default; the **training fit config overrides it to 2048**.

After interruption, rerun exactly the same command/tag/code/data. Completed-epoch `last.pt`
restores optimizer and RNG; `best.pt` is for inference, not optimizer resume. The unfinished epoch is rerun.
Do not run two processes against the same output/tag. A new tag creates an independent run.
Time and scratch convergence depend on hardware: a complete six-model retraining was **not** rerun as part of
packaging. Small real optimization/resume tests and full saved-checkpoint validation replay are recorded separately.

The final bundle is under `results/scratch/training_studies/latest_event_rescue_*/selected_pipeline/`.
Validate that new bundle against its own saved predictions/report, not the historical score:

```bash
python run.py validate --bundle /path/to/new/selected_pipeline --bundle-kind trained --data-root /path/to/official/data --output results/new_validation
```

`notebooks/` provides thin wrappers for both workflows. Install dependencies first and edit `DATA_ROOT`.
The historical restore notebooks inside `checkpoints/` are preserved evidence, not the portable entry points.

## 5. Predict the official test streams

Extract the organizer's test archive separately; the final folder must be named `test`.
After successful validation:

```bash
python run.py predict --streams /path/to/streams/test --output results/test
```

Submit `results/test/test_submission.csv`: one CSV for all five streams, with columns
`stream_id,t_start,t_end,score,t_alarm`. Each stream is processed independently.
Empty detections need no artificial rows. The official validator checks the exported file.
`score` is an anchor-priority ranking score, not a calibrated fall probability.
`t_alarm=t_start` is the documented **offline convention**, not measured online alarm latency.
No test labels, test-driven fitting, cross-stream content matching, or automatic submission are used.

## 6. Scientific and implementation details

Published input is `[3,T,368]` at 50 Hz. The 368 stored components encode 184 complex bins in I/Q blocks;
they must not be reinterpreted/reordered when using these checkpoints. Continuous EMA residual (tau 3 s)
and frame difference are RMS-scaled using six frozen train values, then transformed by `asinh`.
Eight-second windows (400 frames) retain only the central four-second core (200 frames).
Input overlap is 50%; retained cores cover each frame exactly once.

The shared per-radar CNN is followed by radar fusion and a TCN. Context models additionally use 129
label-free descriptors at past/future horizons 1/2/4 seconds. Future context makes the system noncausal.
The original four groups of 92 stored components in context features are retained as implemented,
not presented as four physical range bands.

E35: high/low 0.80/0.30, merge gap 0.40 s, minimum duration 0.20 s.
D08: high/low 0.35/0.20, merge gap 0.20 s, minimum duration 0.60 s.
Each context model must exceed 0.35 on at least 20% of a proposal's frames (not necessarily identical frames).
Accepted proposals cannot overlap anchors or previously accepted proposals; anchor boundaries remain unchanged.

## 7. Files, provenance, and limitations

* `checkpoints/best_083204/`: immutable historical artifact tree, six weights and saved preprocessing.
* `src/inference.py`: readable standalone library generated from the tested submission implementation.
* `training_steps/`, `train.py`: portable scratch recipe; path/Colab adaptation only, except documented metadata fixes.
* `reference/`: historical result, checkpoint/config inventory and fresh-machine verification evidence.
* `third_party/`: official evaluator with its original license/attribution; no dataset.
* `MANIFEST.sha256`: final archive file hashes; `verify_package.py` checks all entries.

Preserved historical manifests seal one Python bytecode file. It is retained solely for integrity;
portable entry points execute source and disable bytecode writing. Do not delete sealed files or rebuild
historical notebooks in place. See `THIRD_PARTY_NOTICES.md` and `reference/PACKAGING_NOTES.md`.

Fresh-machine reproduction demonstrates that the *saved* model is runnable, not that development reuse,
dataset biases, uncertainty of annotated boundaries, or generalization to real-world falls have been resolved.
