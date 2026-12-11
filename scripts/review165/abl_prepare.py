"""Build the shared cache for the paper-165 ablations (run once per machine).

Outputs in --cache:
  {sid}_xnorm.npy   float32 (T,3,2,368)  asinh(feature / train_rms)   [concat / iq4 input]
  {sid}_xmag.npy    float32 (T,3,2,184)  asinh(|feature_I + j feature_Q| / train_rms_mag)
  {sid}_y.npy       int8    (T,)         frame targets (1 / 0 / -1 ignored)
  {sid}_ctx.npy     float32 (T,129)      standardized context descriptors
  manifest.json     stream table, train RMS, context scaler/names, checks vs. reference

xnorm is elementwise identical to the original on-the-fly
np.arcsinh(features / float32(train_rms)) of training_steps/03_backbone.py.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abl_common as C


def stream_paths(data_root):
    rows = []
    for split, n in [("train", 13), ("val", 5)]:
        for i in range(n):
            path = Path(data_root) / "streams" / split / f"stream_{i:02d}.h5"
            with h5py.File(path, "r") as h:
                frames = int(h["cir"].shape[1])
            rows.append({"stream_id": f"{split}_{i:02d}", "split": split, "path": str(path), "frames": frames})
    return rows


def pass1_sumsq(row):
    """Per-stream sum of squares of the features and of their I/Q magnitude."""
    sumsq = np.zeros((3, 2), np.float64)
    sumsq_mag = np.zeros((3, 2), np.float64)
    state = prev = None
    with h5py.File(row["path"], "r") as h:
        n = row["frames"]
        for start in range(0, n, C.CHUNK_FRAMES):
            stop = min(n, start + C.CHUNK_FRAMES)
            block, state, prev = C.feature_chunk(h["cir"][:, start:stop, :], state, prev)
            sumsq += np.square(block, dtype=np.float64).sum(axis=(0, 3))
            mag = np.sqrt(block[..., :184] ** 2 + block[..., 184:] ** 2)
            sumsq_mag += np.square(mag, dtype=np.float64).sum(axis=(0, 3))
    return row["stream_id"], sumsq, sumsq_mag


def pass2_write(args):
    row, rms, rms_mag, gt, cache = args
    sid, n = row["stream_id"], row["frames"]
    cache = Path(cache)
    scales32 = np.asarray(rms, dtype=np.float32)
    scales_mag32 = np.asarray(rms_mag, dtype=np.float32)
    xnorm = np.lib.format.open_memmap(cache / f"{sid}_xnorm.partial.npy", mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
    xmag = np.lib.format.open_memmap(cache / f"{sid}_xmag.partial.npy", mode="w+", dtype=np.float32, shape=(n, 3, 2, 184))
    bands = np.empty((n, 3, 4), np.float64)
    energies = np.empty((n, 3, 2, 4), np.float64)
    state = prev = None
    with h5py.File(row["path"], "r") as h:
        t = np.asarray(h["t"], np.float64).reshape(-1)
        if t.shape != (n,) or not np.allclose(t, np.arange(n) / C.RATE_HZ, rtol=0, atol=1e-5):
            raise ValueError(f"time grid {sid}")
        for start in range(0, n, C.CHUNK_FRAMES):
            stop = min(n, start + C.CHUNK_FRAMES)
            raw = h["cir"][:, start:stop, :]
            block, state, prev = C.feature_chunk(raw, state, prev)
            xnorm[start:stop] = np.arcsinh(block / scales32[None, :, :, None])
            mag = np.sqrt(block[..., :184] ** 2 + block[..., 184:] ** 2)
            xmag[start:stop] = np.arcsinh(mag / scales_mag32[None, :, :, None])
            bands[start:stop], energies[start:stop] = C.ctx_reduce(raw, block, rms)
    xnorm.flush(); xmag.flush()
    del xnorm, xmag
    (cache / f"{sid}_xnorm.partial.npy").replace(cache / f"{sid}_xnorm.npy")
    (cache / f"{sid}_xmag.partial.npy").replace(cache / f"{sid}_xmag.npy")
    np.save(cache / f"{sid}_y.npy", C.frame_targets(n, [g for g in gt if g["stream_id"] == sid]), allow_pickle=False)
    descriptor, names = C.ctx_descriptors(bands, energies, C.RATE_HZ, (1, 2, 4))
    np.save(cache / f"{sid}_ctxraw.npy", descriptor, allow_pickle=False)
    return sid, names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--reference-pipeline", type=Path, help="pipeline.json with train_rms/context_scaler to check against")
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    if (a.cache / "manifest.json").is_file():
        print("Cache already complete:", a.cache)
        return
    ev = C.load_evaluator(a.data_root)
    gt = ev.load_ground_truth(a.data_root / "streams_events.csv", ignore_flagged=True)
    rows = stream_paths(a.data_root)
    train_rows = [r for r in rows if r["split"] == "train"]
    with ProcessPoolExecutor(a.workers) as pool:
        results = dict((sid, (s, m)) for sid, s, m in pool.map(pass1_sumsq, train_rows))
    # same accumulation order as training_steps/02 (sorted train stream ids)
    sumsq = np.zeros((3, 2)); sumsq_mag = np.zeros((3, 2)); count = 0
    for r in sorted(train_rows, key=lambda r: r["stream_id"]):
        sumsq += results[r["stream_id"]][0]; sumsq_mag += results[r["stream_id"]][1]; count += r["frames"]
    rms = np.sqrt(sumsq / (count * 368))
    rms_mag = np.sqrt(sumsq_mag / (count * 184))
    print("TRAIN_RMS", rms.tolist(), "frames", count, flush=True)
    jobs = [(r, rms, rms_mag, gt, str(a.cache)) for r in rows]
    with ProcessPoolExecutor(a.workers) as pool:
        names_all = dict(pool.map(pass2_write, jobs))
    names = names_all[rows[0]["stream_id"]]
    assert all(v == names for v in names_all.values()) and len(names) == 129
    train_ids = sorted(r["stream_id"] for r in train_rows)
    scaler = C.ctx_fit_scaler(np.load(a.cache / f"{sid}_ctxraw.npy") for sid in train_ids)
    for r in rows:
        raw_path = a.cache / f"{r['stream_id']}_ctxraw.npy"
        np.save(a.cache / f"{r['stream_id']}_ctx.npy", C.ctx_standardize(np.load(raw_path), scaler), allow_pickle=False)
        raw_path.unlink()
    checks = {}
    if a.reference_pipeline:
        ref = json.loads(a.reference_pipeline.read_text())
        checks = {"train_rms_max_rel_diff": float(np.max(np.abs(rms - np.asarray(ref["train_rms"])) / np.asarray(ref["train_rms"]))),
                  "scaler_mean_max_abs_diff": float(np.max(np.abs(np.asarray(scaler["mean"]) - np.asarray(ref["context_scaler"]["mean"])))),
                  "scaler_std_max_rel_diff": float(np.max(np.abs(np.asarray(scaler["std"]) - np.asarray(ref["context_scaler"]["std"])) / np.asarray(ref["context_scaler"]["std"]))),
                  "names_equal": names == ref["context_names"]}
        print("Reference check:", checks, flush=True)
        if not (checks["names_equal"] and checks["train_rms_max_rel_diff"] < 1e-9 and checks["scaler_std_max_rel_diff"] < 1e-6):
            raise RuntimeError("Cache does not match the reference preprocessing")
    manifest = {"streams": rows, "train_rms": rms.tolist(), "train_rms_mag": rms_mag.tolist(),
                "fit_train_frames": count, "context_names": names, "context_scaler": scaler,
                "reference_checks": checks,
                "abl_common_sha256": hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()}
    (a.cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("Cache ready:", a.cache)


if __name__ == "__main__":
    main()
