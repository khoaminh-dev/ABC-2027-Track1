# Official data setup (recordings and annotations are not included)

Obtain the ABC2027 UWB fall-localization challenge distribution through the organizer's authorized channel:
https://sites.google.com/view/abc2027-uwbfalltrack-challenge
Use the same published stream/annotation release and official evaluator as the selected pipeline.
Do not substitute original source recordings, other datasets, or external copies.

```text
data_root/
  README.md
  sample_submission.csv
  streams_events.csv
  streams_composition.csv
  src/abc2027/evaluate.py
  streams/
    train/stream_00.h5 ... stream_12.h5
    val/stream_00.h5 ... stream_04.h5
    test/stream_00.h5 ... stream_04.h5   # separate test release, for prediction only
```

Validation-only reproduction needs the five validation H5 files, events CSV, and evaluator.
Training additionally needs all train streams and the metadata/sample submission listed above.
Composition metadata is used for audit/fingerprints, never as model input or sampling based on source identity.
Test inference needs only the five test H5 files and the included model bundle.

HDF5: embedded `cir` float32 `[3,T,368]`, `t` equal to `arange(T)/50`,
`radar_serials` in order `[29171,29444,30722]`. No external HDF5 links or virtual storage are followed.
The public evaluator file is checksum-checked against the frozen bundle on validation.
Ground truth is loaded with `ignore_flagged=True`.

Do not place raw data inside the supplementary ZIP. Edit `--data-root`/`--streams` to point to its external location.
