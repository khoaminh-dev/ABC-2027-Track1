# Paper 165: correction revision, 14 November 2026

## Scope and evidence

The latest correction email supplied by the user requests IJABC format,
10--15 pages (and separately says fewer than eight are unacceptable), six
named sections, at least 15 references, anonymous files named by paper ID,
and a mandatory supplementary upload through CMT.
This revision targets the stricter 10--15 total-page range, counting references.
It does not submit to CMT or change the author list.

The attachment was read in full. Its proposed outline was used as editorial
guidance; unsupported generalizations and incomplete references were not copied.

## Editorial changes

- Restored a standalone Related Works section under the new organizer requirement.
- Added the fall-monitoring motivation and contactless visual-privacy context.
- Organized prior work by radar representations, continuous recognition, and
  positioning of explicit context plus selective event augmentation.
- Correctly describes Thipprachak et al. as continuous human-state classification,
  rather than using that paper to claim all earlier UWB work is isolated-window.
- Includes Yang and Ye's CNN--TCN continuous detector as a close precedent.
- Retains novelty at explicit context and anchor-preserving dual-support fusion.
- Separates Results from Discussion, and moves data/training/evaluation into
  Methodology. All section cross-references use LaTeX labels.
- Places GELU, dilation, layer-normalization, dropout, AdamW, TCN, and ensemble
  citations at the corresponding implemented technique.
- Retains all three figure PDFs and all three result-table payloads unchanged.
- Preserves the frozen model, thresholds, normalization rules, and development
  numbers. No new experiments or hidden-test score are claimed.

## Reference verification

All 24 entries are cited in the source. New technical sources were verified
against arXiv, JMLR, the authors' Johns Hopkins publication record, and DOI
registration metadata. New radar sources were checked against publisher pages
or author-hosted papers. An ABC2026 TCN/BLE paper is cited for related temporal
modeling in the ABC community, not for a directly comparable fall score.

- GELU: https://arxiv.org/abs/1606.08415
- Dilated convolutions: https://arxiv.org/abs/1511.07122
- Dropout: https://jmlr.org/papers/v15/srivastava14a.html
- Layer normalization: https://arxiv.org/abs/1607.06450
- AdamW: https://arxiv.org/abs/1711.05101
- TCN: https://doi.org/10.1109/CVPR.2017.113
  (IEEE DOI metadata and the Johns Hopkins author record give 1003--1012;
  CVF's displayed proceedings pagination differs.)
- Deep ensembles: https://arxiv.org/abs/1612.01474
  Cited for probability averaging, without claiming measured uncertainty or
  calibrated ranking scores in this system.
- Wu et al.: https://doi.org/10.1049/iet-rsn.2014.0250
- Amin et al.: https://doi.org/10.1109/MSP.2015.2502784
- Ma et al.: https://doi.org/10.3390/s20041105
- Hruby et al.: https://doi.org/10.3390/s26041192
- Seflek and Barstugan: https://doi.org/10.3390/s26092650
- Thipprachak et al.: https://doi.org/10.1109/ACCESS.2024.3457571
- Yang and Ye: https://doi.org/10.1109/JSEN.2024.3458068
- MS-TCN: https://doi.org/10.1109/CVPR.2019.00369
  (IEEE DOI metadata gives 3570--3579; CVF pagination differs.)
- ABC TCN/BLE: https://doi.org/10.60401/ijabc.154

The incomplete Tseng/Khan/Lakhdari/Arnaoutoglou references in the pasted outline
were not added without their exact source documents. Nguyen and Pyun's backup
tracking citation was not needed for the implemented method; it is not used to
assert an evaluated fall-detection result. The outline blog is not scientific
evidence and is not cited in the paper. No unauthorized full-text mirror was used.

## Supplementary integrity and anonymity

The existing runnable archive contains 70 entries, including its package
manifest, and six .pt checkpoints. All 69 manifest-listed payloads matched
SHA-256 in the archive. The new `165.zip` changes only its external filename
and common enclosing folder to `165/`; internal payload bytes and nested
manifests remain unchanged. The main paper source archive is a separate artifact.

Scans covered text, notebook metadata, checkpoint pickle metadata (read as
bytes, not unpickled), and sealed bytecode for known submitting-author names,
affiliation, and local user paths. No matches were found. Published third-party
attribution remains intact. This is not a check of the unseen CMT author list.

Raw-stream replay was not repeated because executable payloads and checkpoint
bytes are unchanged. Included verification reports record the earlier successful
raw-H5 and clean-environment replay at mean F1 0.8320413436692506.

## Topic-based Related Works expansion

The follow-up revision develops Related Works into four thematic subsections:
radar representations for fall recognition; continuous recognition and event
localization; temporal convolutions and multiscale context; ensemble prediction
and event acceptance. Each subsection contains three paragraphs connecting
published methods, their differences, and the specific role of the present design.
Close continuous-radar precedents remain explicit; the text does not claim that
CNN--TCN processing or use of preceding activity context is itself new.

Only Related Works changed in main.tex relative to backup_related_topics_20261114.
The 24 bibliography entries, three figures, result tables, and method are unchanged.
The final compile produces 15 pages including normal single-column references,
with no final-pass LaTeX warnings. The PDF author metadata is empty. The main PDF
and editable source archive were refreshed; the runnable releases/165.zip remains
byte-identical to the previously verified supplementary package.

## Figure 2 footer and Training Protocol typography

Removed the two embedded footer notes below the architecture diagram; their
technical content is already described in the backbone/context text. The figure
generator now produces a tightly bounded 504 x 135 pt vector PDF, and main.tex no
longer applies image trimming. Diagram topology, labels, and tensor dimensions
are unchanged. Figure 1 and Figure 3 are unchanged.

Changed the three monospaced annotation field names into ordinary prose in the
Training Protocol. The W in AdamW was verified as LMRoman10-Regular, the same
regular face as the paragraph; it was not bold. No model name or mathematical
weight notation was altered. All result tables, scientific settings, citations,
and the four-topic Related Works text are unchanged. The final PDF has 15 pages,
empty author metadata, and no final-pass LaTeX warnings. PDF/source ZIP outputs
were refreshed; releases/165.zip remains byte-identical.

## Displayed result precision

Rounded the replay F1 in Scope and Reproducibility from 0.8320413436692506 to
0.83204, matching the primary score in the abstract, results, and conclusion.
Tables retain four decimal places. No remaining number in main.tex has six or
more decimal places. Full-precision experimental records and releases/165.zip
are unchanged. The PDF still has 15 pages and no final-pass LaTeX warnings.
