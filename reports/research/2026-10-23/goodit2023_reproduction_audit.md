# GoodIT 2023: code availability and reproduction audit

## Status

Independent reconstruction started; no training on real data, no reproduced accuracy, no official author code obtained. Do not describe the first notebook cell as a completed reproduction or as an implementation verified against the authors.

Paper: Thomas Imbeault-Nepton, Julien Maître, Kévin Bouchard, Sébastien Gaboury, *Fall Detection from UWB Radars: A Comparative Analysis of Deep Learning and Classical Machine Learning Techniques*, GoodIT 2023, pp.197–204. DOI: https://doi.org/10.1145/3582515.3609535. Local full text: `docs/FallDetectionfromUWBRadarsAComparativeAnalysisofDeepLearningandClassicalMachineLearningTechniques.pdf`.

## Code search, 2026-10-23

- Read the eight-page PDF and extracted its embedded links: no official implementation/repository or supplementary-code link found.
- Searched exact title/DOI with code/github/repository, author name, LIARA UWB and GoodIT radar. No attributable implementation found; unrelated projects are not substitutes.
- GitHub public repository search API returned zero repositories for each of `"UWB" "LIARA"`, `"Fall Detection from UWB Radars"`, `"GoodIT" radar`. Repository search is not authenticated code search and does not prove no code exists.
- Author research page checked: https://kevinbouchard122764662.wordpress.com/projets-de-recherche/ . No relevant code link found in retrieved page.
- ACM landing page returned HTTP 403 in this environment; supplementary material on ACM could not be exhaustively checked: https://dl.acm.org/doi/10.1145/3582515.3609535 .
- Official dataset page lists the paper, but its starter/baseline code is for the challenge, not evidence of author code for this article: https://sites.google.com/view/abc2027-uwbfalltrack-challenge/dataset-and-tutorial .

Conclusion: **official public code not found/verified**, not a claim that the authors have no code. No authors were contacted and no external source data or weights were downloaded.

## What the paper supports

- Three radar inputs, 50 Hz, 184 bins, windows of 750 frames (15 seconds), overlap 95%; LOSO evaluated by position.
- Separate source recordings, balanced instances per participant/position. The non-fall acquisition described is 60 minutes, unlike the present challenge's long concatenated ADL/fall streams.
- Bandpass 1–5 Hz; second-order Butterworth explicitly specified, Chebyshev I also compared. First 50 frames removed to address filter startup transient.
- Figure 4: six Conv2D/ReLU/BatchNorm blocks, channels 32/64/64/128/128/128, kernels 7/5/5/3/3/3, stride 2, SAME padding; dense 200/100/2 and softmax.
- Tables 4–6 have a row labeled “Max average”; up to 0.998 is reported. This is window classification accuracy, not continuous event F1.

## Unresolved details and inconsistencies

1. **184 vs 368 bins:** no verified mapping from the challenge's 368 values to paper's 184. Do not silently select half, resize, average pairs, or assume I/Q.
2. **CNN shapes:** following Figure 4 with SAME and stride 2 yields (time,range): (375,92),(188,46),(94,23),(47,12),(24,6),(12,3). Flatten is 12×3×128=4608, while figure/text report 3072 / 12×2×128. The prose also gives third width 32 and calls padding “0s”. Those are not internally consistent. Reconstruction follows Figure 4 operations; this is an explicit interpretation, not proof of authors' actual code.
3. **Filtering:** Chebyshev order/ripple, causal vs forward-backward filtering, initial state, exact filter coefficients not confirmed. Need confirmation before declaring exact preprocessing. Filter order convention for bandpass also needs clarification.
4. **Windows:** 95% overlap of 750 frames means stride 37.5 frames; rounding/alternation unspecified. Paper reports seven windows from a 20-second fall recording, while trimming 50 frames first affects count under common sliding-window rules. Do not choose an unreported convention and hide it.
5. **Training:** optimizer, LR/schedule, epochs, batch size, initialization, normalization, class-label/window construction details, internal validation split and checkpoint selection not specified sufficiently for exact reconstruction. BN defaults likewise unspecified.
6. **Table precision:** e.g. the displayed ten Chebyshev participant values in Table 5 average 0.9965, while “Max average” is 0.998. The aggregation or reporting needs explanation; do not silently relabel the 0.998 as a verified arithmetic grand mean or tune toward it.
7. **Data permission and split:** challenge README prohibits source LIARA recordings (or external copies) for training/inference. Challenge train/val streams and masked event labels are not the paper's original LOSO dataset. There is no common person identifier across fall and ADL corpora in challenge README. Do not reconstruct original LOSO by mixing official validation into train or inventing person mappings. Exact standalone reproduction with original source data requires a separately clarified scope/permission and must not contaminate challenge models.

## Implemented first step

`notebooks/04_GoodIT_Reproduction_Colab.ipynb`, one executable cell, source `notebooks/cells/goodit01_reproduction_audit.py`.

- Independent CNN reconstruction following Figure 4, explicitly chosen TF-style asymmetric SAME padding.
- Input strictly (B,3,750,184), no automatic adaptation to 368.
- Synthetic forward/backward check only; output logits, softmax deferred to inference; cross-entropy used only to check differentiability, not asserted as authors' loss setup.
- BN epsilon 0.001 and PyTorch momentum 0.01, default PyTorch initialization seed 2027 are explicit assumptions, not paper facts.
- Reads only shape headers of train/val HDF5 and hashes metadata; no CIR payload reads, no source data downloads, no optimizer, no model save or baseline edits.
- Stores audit JSON and shape tables in new Drive directory `ABC2027/goodit_reproduction/audit_<timestamp>`.

Next: obtain author implementation or clarify missing details. A challenge adaptation is possible but must be named as such rather than a reproduced 99.8% result. Preserve stepwise Colab workflow: inspect first-cell output before building data/filter/training stages.

Local validation: `python -X utf8 notebooks/cells/test_goodit_reproduction_audit.py` PASS. Full audit cell executed with synthetic tensor and mocked HDF5 header handles; gradients finite/nonzero, shape trace verified, 368-bin tensor rejected, global Torch RNG preserved, report JSON generated. No real CIR or Colab GPU execution was performed. Notebook source matches the separate cell file.

## Questions to ask authors (draft only, not sent)

Could you share the preprocessing/training code and LOSO split manifest for DOI 10.1145/3582515.3609535? In particular: the representation producing 184 bins; Chebyshev order/ripple and filtering direction; window stride and startup trimming; actual CNN output shapes/padding and dense input; normalization/optimizer/epochs/internal validation/checkpoint policy; and the definition of “Max average” in Tables 4–6. We wish to independently reproduce the classification protocol and keep it separate from the ABC2027 continuous-stream challenge protocol.
