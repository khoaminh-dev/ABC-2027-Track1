# ABC2027 manuscript — IEEE-formatted research draft

**Title:** Context-Augmented Temporal Ensembles with Anchor-Preserving Event Rescue for Continuous UWB Fall Localization

This is a complete English manuscript draft grounded in executed project notebooks. It is not a confirmation that the UWB challenge accepts IEEE submissions. Read `AUTHOR_CHECKLIST.md` before uploading anything. Author identities and organizer-specific required references await confirmation; test scores are unavailable.

## Build

Upload `main.tex`, `references.bib`, `figures/`, and `tables/` to Overleaf and set `main.tex` as the main file. The standard pdfLaTeX + BibTeX workflow is supported by the source. The locally checked build uses Tectonic 0.17.0:

```text
tectonic main.tex --keep-logs
```

For a conventional TeX installation:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Do not change margins, font size, or line spacing to meet page limits. The IEEE class uses US Letter by default; switch to A4 only if the confirmed venue requests it. The draft is anonymous for double-blind review. The AI-assistance paragraph must remain truthful after human editing.

## Scientific content

- Continuous EMA residual/difference preprocessing and train-only normalization.
- Actual shared CNN encoder, residual TCN, and 129-dimensional context branch with tensor dimensions and equations.
- Training, sampling, seed/positive-weight/dropout search and explicit development-selection boundary.
- Six-member probability fusion, exact E35/D08 decoders and anchor-preserving dual-support rescue.
- Pooled metrics, paired-seed controls, all nine event-fusion variants, subtype recall and unsuccessful experiments.
- Offline limitations, I/Q component-group caveat, frozen test export, reproducibility and AI disclosure.
- Five scientific figures and five numbered tables. Figure 5 is real signal, not a generated illustration or a predicted-probability plot.

## Evidence and regeneration (repository only)

From the ABC2027 repository root:

```text
python scripts/paper_extract_evidence.py
python scripts/paper_build_assets.py
python scripts/paper_verify.py
```

The first script reads saved notebook outputs, not live Colab sessions. The second regenerates vector figures/tables, instantiates the actual network definitions to count parameters, and reads the local real-signal diagnostic crop. It requires NumPy, Matplotlib, PyTorch and the repository's context-model helper dependencies. No training is performed. The exported compile-only ZIP does not contain private raw signals or model checkpoints and is not a standalone training package.

Evidence hashes identify the notebook snapshot used for this paper. If outputs change, regenerate and review before claiming the paper represents the latest result. Full validation metrics were not recomputed from remote Drive checkpoints during manuscript writing; the executed submission notebook records that replay.

## Literature access and claim scope

- Maître et al., JBHI: publisher DOI and UQAC institutional abstract verified; full article unavailable at the institutional page. Claims restricted to its documented CNN–LSTM, three-radar binary-recognition setup and evaluation description.
- Imbeault-Nepton et al., GoodIT: bibliographic identity/title verified from organizer-linked material and author records; publisher full text unavailable. No unverified numerical result or architecture detail asserted.
- Abudalfa & Bouchard, transfer learning: author preprint read at <https://easychair.org/publications/preprint/hK22/open>; journal identity/DOI checked. Its binary protocol is not our event-localization benchmark.
- Abudalfa & Bouchard, hybrid ViT/residual: publisher abstract/preview checked at <https://link.springer.com/article/10.1007/s10489-024-06156-9>; no claim of reproducing its complete implementation or exact “99.8%” result.
- TCN and AdamW references: original arXiv papers. They support architectural/optimization motivation, not an external comparison against this challenge.

The earlier source studies are not presented as using identical assembled challenge streams. Organizer-required challenge-summary/evaluation references remain an explicit author action, not fabricated BibTeX entries.
