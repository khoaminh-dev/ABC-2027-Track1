"""Submission-only IO, integrity, resume and validation. No training or tuning."""
import os
import re
import stat
import shutil
import zipfile
import platform
from pathlib import PurePosixPath

SUB_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
SUB_CANDIDATE = "blend_rescue_dual_moderate"


def sub_json(value, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def sub_verify_manifest(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("sha256"):
        raise ValueError("Empty artifact manifest")
    for name, digest in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or ign_file_sha(path) != digest:
            raise ValueError(f"Artifact missing/changed: {name}")
    return manifest


def sub_load(root, device):
    root = Path(root)
    manifest = sub_verify_manifest(root)
    required = {"selected_policy.json", "validation_predictions.csv", "evaluate.py",
                "base_models/pipeline.json", "base_models/artifact_manifest.json", "export_verification.json"}
    if not required.issubset(manifest["sha256"]):
        raise ValueError("Incomplete event-fusion bundle")
    rule = json.loads((root / "selected_policy.json").read_text(encoding="utf-8"))
    verification = json.loads((root / "export_verification.json").read_text(encoding="utf-8"))
    expected_policy = next(p for p in ef_plan() if p["id"] == SUB_CANDIDATE)
    if (rule["version"] != "event_fusion_rescue_v1" or rule["candidate"] != SUB_CANDIDATE
            or rule["policy"] != expected_policy or verification["status"] != "PASS"
            or abs(rule["report"]["ranking_score"]["f1_mean"] - 0.8320413436692506) > 1e-7):
        raise ValueError("Not the historical selected 0.83204 bundle; no automatic fallback")
    bundle = ctx_load_bundle(root / "base_models", device)
    if ign_file_sha(root / "evaluate.py") != ign_file_sha(root / "base_models/evaluate.py"):
        raise ValueError("Evaluator copies differ")
    kinds = [net.use_context for net, _ in bundle["networks"]]
    if len(kinds) != 6 or sum(kinds) != 2:
        raise ValueError("Expected four old + two context models")
    for (net, weight), member in zip(bundle["networks"], bundle["pipeline"]["members"]):
        if weight != (.125 if net.use_context else .1875):
            raise ValueError("Unexpected blend weight")
        if "base_models/" + member["checkpoint"] not in manifest["sha256"]:
            raise ValueError("Unsealed checkpoint")
    # In-memory only: never modify the original bundle or its pipeline.json.
    bundle["pipeline"] = copy.deepcopy(bundle["pipeline"])
    bundle["pipeline"]["event_fusion"] = rule
    spec = importlib.util.spec_from_file_location("submission_official", root / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return bundle, rule, evaluator


def sub_schema(path):
    with h5py.File(path, "r") as handle:
        # Only embedded datasets; never follow external HDF5 links/storage.
        for key in ["cir", "t", "radar_serials"]:
            if not isinstance(handle.get(key, getlink=True), h5py.HardLink):
                raise ValueError(f"Missing/external HDF5 dataset: {key}")
            if not isinstance(handle[key], h5py.Dataset) or handle[key].is_virtual or handle[key].external:
                raise ValueError("Unsupported HDF5 storage")
        shape = handle["cir"].shape
        if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1 or handle["cir"].dtype != np.dtype("float32"):
            raise ValueError(f"Invalid CIR shape/dtype: {path}")
        n = int(shape[1])
        if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
            raise ValueError("Radar order mismatch")
        t = np.asarray(handle["t"], np.float64).reshape(-1)
        if t.shape != (n,) or not np.allclose(t, np.arange(n)/50, rtol=0, atol=1e-5):
            raise ValueError("Invalid 50 Hz grid")
    return n


def sub_find_zip(project, data_root, explicit=None):
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = set()
    for parent in [Path(data_root), Path(project)]:
        for folder in [parent, parent / "streams", parent / "stream"]:
            p = folder / "abc2027_uwb_test_v1.zip"
            if p.is_file():
                candidates.add(p.resolve())
    if len(candidates) != 1:
        raise FileNotFoundError(f"Cần đặt ZIP_PATH chính xác trong cell 1. Tìm thấy: {sorted(map(str, candidates))}")
    return candidates.pop()


def sub_extract(archive, cache_root):
    """Extract only five official H5s. ZIP digest is integrity, not activity matching."""
    archive, cache_root = Path(archive), Path(cache_root)
    print("Kiểm tra ZIP và chuẩn bị giải nén…", flush=True)
    digest = ign_file_sha(archive)
    root = cache_root / digest
    target = root / "test"
    target.mkdir(parents=True, exist_ok=True)
    done = root / "extraction.json"
    expected = {f"stream_{i:02d}.h5" for i in range(5)}
    with zipfile.ZipFile(archive) as z:
        entries = {}
        for entry in z.infolist():
            name = PurePosixPath(entry.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or ":" in str(name) or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                raise ValueError(f"Unsafe ZIP entry: {entry.filename}")
            if entry.is_dir():
                continue
            if name.suffix.lower() == ".h5":
                if name.name not in expected or name.name in entries:
                    raise ValueError(f"Unexpected/duplicate H5: {entry.filename}")
                entries[name.name] = entry
        if set(entries) != expected:
            raise ValueError(f"ZIP must contain exactly five stream_00…04.h5: {sorted(entries)}")
        if done.exists():
            saved = json.loads(done.read_text(encoding="utf-8"))
            if saved["zip_sha256"] != digest or set(saved["files"]) != expected:
                raise ValueError("Invalid extraction manifest")
            for name, info in saved["files"].items():
                if ign_file_sha(target / name) != info["sha256"] or sub_schema(target / name) != info["frames"]:
                    raise ValueError("Extracted data changed; do not reuse")
            print("Đã có 5 H5 hợp lệ trên Drive; không giải nén lại.")
            return target, saved
        required = sum(e.file_size for e in entries.values())
        if shutil.disk_usage(root).free < required + 1024**3:
            raise OSError("Không đủ chỗ giải nén (cần thêm 1 GiB dự phòng)")
        records = {}
        for name, entry in sorted(entries.items()):
            final = target / name
            marker = root / (name + ".json")
            if final.exists():
                if not marker.exists():
                    raise FileExistsError(f"Unverified file at {final}; use a different EXTRACT_ROOT")
                record = json.loads(marker.read_text(encoding="utf-8"))
                if (record["zip_sha256"] != digest or record["file"]["zip_member"] != entry.filename
                        or final.stat().st_size != entry.file_size
                        or ign_file_sha(final) != record["file"]["sha256"]
                        or sub_schema(final) != record["file"]["frames"]):
                    raise ValueError(f"Incomplete extraction checksum mismatch: {name}")
                records[name] = record["file"]
                print(f"Giữ H5 đã giải nén hợp lệ: {name}", flush=True)
                continue
            pending = final.with_suffix(".h5.pending")
            print(f"Giải nén {name}: {entry.file_size / 1024**3:.2f} GiB", flush=True)
            with z.open(entry) as source, pending.open("wb") as out:
                shutil.copyfileobj(source, out, length=8*1024**2)  # ZIP CRC checked on EOF
            if pending.stat().st_size != entry.file_size:
                raise IOError("ZIP size mismatch")
            frames = sub_schema(pending)
            file_hash = ign_file_sha(pending)
            record = {"frames": frames, "sha256": file_hash, "zip_member": entry.filename}
            sub_json({"zip_sha256": digest, "file": record}, marker)
            pending.replace(final)
            records[name] = record
        saved = {"zip_sha256": digest, "files": records}
        sub_json(saved, done)
    return target, saved


def sub_predict_resume(bundle, paths, destination, contract):
    """Only reuses this stream's result with the identical file/model/code/runtime contract."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    all_members = [dict() for _ in range(6)]
    durations, frames_rows = {}, []
    for path in paths:
        path = Path(path)
        sid = f"{path.parent.name}_{int(path.stem.split('_')[1]):02d}"
        n = sub_schema(path)
        identity = {"contract": contract, "input_sha256": ign_file_sha(path), "frames": n, "sid": sid}
        complete = destination / (sid + ".json")
        probs = destination / (sid + ".members.npz")
        if complete.exists():
            saved = json.loads(complete.read_text(encoding="utf-8"))
            if saved["identity"] != identity or ign_file_sha(probs) != saved["probabilities_sha256"]:
                raise ValueError(f"Resume mismatch: {sid}; use a new RUN_TAG")
            with np.load(probs, allow_pickle=False) as data:
                values = [data[f"member_{i}"] for i in range(6)]
            print(f"{sid}: dùng lại inference đã kiểm tra trên Drive", flush=True)
        else:
            # Incomplete intermediate CSVs never replace a previous completed result.
            with tempfile.TemporaryDirectory(prefix="submission_csv_") as tmp:
                _, _, _, _, per_member = sub_infer_folder(bundle, path.parent, Path(tmp) / "events.csv", 8, [path])
                values = [p[sid] for p in per_member]
            pending = probs.with_suffix(".pending.npz")
            np.savez_compressed(pending, **{f"member_{i}": p for i, p in enumerate(values)})
            pending.replace(probs)
            sub_json({"identity": identity, "probabilities_sha256": ign_file_sha(probs), "coverage_exactly_once": True}, complete)
        for i, value in enumerate(values):
            if value.shape != (n,) or not np.isfinite(value).all() or ((value < 0) | (value > 1)).any():
                raise ValueError("Invalid saved member probabilities")
            all_members[i][sid] = value
        durations[sid] = n / 50
        frames_rows.append({"stream_id": sid, "frames": n, "hours": n/50/3600})
    return all_members, durations, frames_rows


def sub_fuse(bundle, per_member):
    old = [i for i, (m, _) in enumerate(bundle["networks"]) if not m.use_context]
    ctx = [i for i, (m, _) in enumerate(bundle["networks"]) if m.use_context]
    def avg(indexes, weights):
        return {sid: sum(w * per_member[i][sid].astype(np.float64) for i, w in zip(indexes, weights)).astype(np.float32)
                for sid in sorted(per_member[0])}
    families = {"old": avg(old, [.25]*4), "context": avg(ctx, [.5]*2),
                "blend": avg(range(6), [w for _, w in bundle["networks"]])}
    return ef_apply_selected(families, [per_member[i] for i in ctx], SUB_CANDIDATE)


def sub_csv(predictions, path, durations, evaluator):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pd.DataFrame(predictions, columns=SUB_COLUMNS).to_csv(pending, index=False)
    records = evaluator.validate_predictions(pending, durations)
    if path.exists() and ign_file_sha(path) != ign_file_sha(pending):
        raise FileExistsError(f"Refusing to replace a different submission: {path}")
    pending.replace(path)
    return records


def sub_verify_validation(bundle, rule, root, per_member, durations, output, evaluator, data_root):
    errors = []
    for i, member in enumerate(bundle["pipeline"]["members"]):
        ckpt = torch.load(bundle["directory"] / member["checkpoint"], map_location="cpu", weights_only=True)
        reference = ckpt["probabilities"]
        if set(reference) != set(durations):
            raise ValueError("Validation stream set mismatch")
        for sid, p in per_member[i].items():
            saved = reference[sid].numpy()
            np.testing.assert_allclose(p, saved, rtol=1e-5, atol=2e-6,
                                       err_msg=f"member {i}, {sid}: raw-H5 inference differs")
            errors.append({"member": i, "stream_id": sid, "max_abs_error": float(np.max(np.abs(p-saved)))})
        del ckpt
    predictions, decisions = sub_fuse(bundle, per_member)
    actual = sub_csv(predictions, output / "validation_recomputed.csv", durations, evaluator)
    expected = evaluator.validate_predictions(root / "validation_predictions.csv", durations)
    if len(actual) != len(expected):
        raise AssertionError("Validation event count changed; stop before test")
    for a, b in zip(actual, expected):
        if any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"]):
            raise AssertionError("Validation event order/bounds changed")
        np.testing.assert_allclose(a["score"], b["score"], rtol=1e-5, atol=2e-6)
    gt = [g for g in evaluator.load_ground_truth(data_root / "streams_events.csv", ignore_flagged=True)
          if g["stream_id"] in durations]
    report = evaluator.evaluate(gt, actual, durations)
    for theta in ["0.1", "0.3", "0.5", "0.7"]:
        for key in ["tp", "fp", "fn"]:
            if report["by_theta"][theta][key] != rule["report"]["by_theta"][theta][key]:
                raise AssertionError("Official validation counts changed")
    np.testing.assert_allclose(report["ranking_score"]["f1_mean"], rule["report"]["ranking_score"]["f1_mean"], atol=1e-12, rtol=0)
    pd.DataFrame(errors).to_csv(output / "validation_probability_errors.csv", index=False)
    sub_json({"status": "PASS", "raw_h5_reinference": True, "report": report}, output / "validation_verification.json")
    print(f"Validation PASS | mean event F1={report['ranking_score']['f1_mean']:.8f} | optimizer steps: 0")
