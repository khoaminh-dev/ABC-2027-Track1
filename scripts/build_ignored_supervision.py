"""Build a standalone, train-only ignored-label ablation notebook."""
import ast
import hashlib
import json
from pathlib import Path

from build_baseline_notebook import sources as baseline_sources

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def trainer_source():
    source = read("training06_baseline_fit.py").split("\nif BASELINE_RESUME_FROM is None:")[0]
    source = replace(source, "def fit_baseline(config, decoders, destination, resume_from=None):",
        "def fit_ignored(config, decoders, destination, resume_from=None):\n"
        "    if decoders != [IGN_DECODER]:\n"
        "        raise ValueError('Only fixed D08 is allowed.')")
    source = replace(source,
        'train_data = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS,\n'
        '                                    samples_per_epoch=config["samples_per_epoch"], seed=config["seed"])',
        'train_data = IgnoredTrainDataset(IGN_TRAIN_INDEX, IGN_TRAIN_GT, "train", TRAIN_RMS,\n'
        '                                    samples_per_epoch=config["samples_per_epoch"], seed=config["seed"],\n'
        '                                    ignored_weight=config["ignored_weight"])')
    source = replace(source, '"source_sha256": {name:',
        '"cache_source_sha256": IGN_RAW_HASHES, "implementation_sha256": IGN_IMPLEMENTATION_SHA256,\n'
        '        "source_sha256": {name:')
    source = source.replace('"abc2027_baseline_resume_v1"', '"abc2027_ignored_resume_v1"')
    source = source.replace('"abc2027_baseline_best_v1"', '"abc2027_ignored_best_v1"')
    source = replace(source, '"fixed_decoder_mean_f1": epoch_rows[1]["mean_event_f1"]',
        '"fixed_decoder_mean_f1": epoch_rows[0]["mean_event_f1"]')
    source = replace(source, 'valid_frames = int((y >= 0).sum().item())',
        'weights = batch["loss_weight"].to(DEVICE, non_blocking=True)\n'
        '                valid_frames = float(weights.sum().item())')
    source = replace(source, 'loss = masked_core_bce(network(x), y)',
        'loss = ignored_core_bce(network(x), y, weights)')
    source = replace(source, 'loss_sum, valid_count, positives, negatives, masked = 0.0, 0, 0, 0, 0',
        'loss_sum, valid_count, positives, negatives, masked = 0.0, 0, 0, 0, 0\n'
        '            ignored_frames = 0\n'
        '            sample_digest = hashlib.sha256()')
    source = replace(source, 'sampled_streams.update(batch["stream_id"])',
        'sampled_streams.update(batch["stream_id"])\n'
        '                ignored_frames += int(batch["ignored_core"].sum().item())\n'
        '                for sid, start in zip(batch["stream_id"], batch["core_start"].tolist()):\n'
        '                    sample_digest.update(f"{sid}:{start};".encode())')
    source = replace(source, '"positive_pct_of_valid_sampled": 100 * positives / valid_count,',
        '"positive_pct_of_valid_sampled": 100 * positives / max(1, positives + negatives),\n'
        '                "effective_weight_sum": valid_count, "ignored_frames_sampled": ignored_frames,\n'
        '                "ignored_weight_sum": ignored_frames * config["ignored_weight"],\n'
        '                "sampling_sha256": sample_digest.hexdigest(),')
    source = replace(source, 'del x, y, loss, gradient_norm', 'del x, y, weights, loss, gradient_norm')
    source = replace(source,
        '                if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):\n'
        '                    print(f"Epoch {epoch:02d}/{config[\'epochs\']} | train {batch_index}/{len(train_batches)} | loss={loss_sum / valid_count:.4f}", flush=True)\n', '')
    source = replace(source, '            print(f"Epoch {epoch:02d} | validation toàn bộ stream...", flush=True)\n', '')
    source = replace(source, 'print(f"Epoch {epoch:02d} | mean F1=',
        'print(f"s{config[\'seed\']}/w{config[\'ignored_weight\']:g} | E{epoch:02d} | loss={loss_sum / valid_count:.4f} | mean F1=')
    source = replace(source, '"model_state": cpu_model_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),',
        '"fit_config": copy.deepcopy(config),\n'
        '                    "model_state": cpu_model_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),')
    source = replace(source, '"sampler": "50% event-centered, 50% uniform; new windows each epoch",',
        '"sampler": "50% evaluable-centered + 50% uniform; identical windows across weights",\n'
        '                        "ignored_supervision": "exact train interval only; padding remains masked",\n'
        '                        "loss_normalization": "sum(weight * BCE) / sum(weight)",')
    return source


def sources():
    original = baseline_sources()
    setup = replace(original[0], ' / "baseline_reproduction" / RUN_ID',
                    ' / "training_studies" / "ignored_supervision_sessions" / RUN_ID')
    setup += '\nIGN_SEEDS = [2027, 3407]\nIGN_WEIGHTS = [0.0, 0.25, 0.5, 1.0]\nIGN_EPOCHS = 30\nIGN_STUDY_TAG = "v1"\n'
    setup += 'if DEVICE.type != "cuda":\n    raise RuntimeError("Chọn GPU runtime trước khi Run all.")\n'
    cache_defs = read("training02_prepare_cache.py")
    feature_defs = cache_defs[cache_defs.index("def feature_chunk("):cache_defs.index("\ntrain_sumsq =")]
    preprocess = cache_defs[cache_defs.index("PREPROCESS ="):cache_defs.index("CACHE_PARENT =")]
    feature_digest = hashlib.sha256((preprocess + feature_defs).encode()).hexdigest()
    cache = f'IGN_FEATURE_IMPLEMENTATION_SHA256 = "{feature_digest}"\n'
    cache += 'import math\nimport shutil\nimport tempfile\nfrom scipy.signal import lfilter\n' + preprocess + feature_defs + '\n' + read("ignored_supervision_cache.py")
    model = original[2] + '\ndel model, batch\nif DEVICE.type == "cuda":\n    torch.cuda.empty_cache()\n'
    # Evaluation setup only needs a model reference; no inference is performed here.
    model += 'model = None\n'
    code = [setup, cache, model, original[3],
            read("ignored_supervision_common.py") + '\n' + trainer_source() + '\n' + read("ignored_supervision_prepare.py"),
            read("ignored_supervision_run.py"), read("ignored_supervision_report.py")]
    digest = hashlib.sha256('\n'.join(code).encode()).hexdigest()
    code[0] = f'IGN_IMPLEMENTATION_SHA256 = "{digest}"\n' + code[0]
    reproduction = '\n\n'.join(code)
    code[0] = f'IGN_REPRODUCTION_SOURCE = {reproduction!r}\n' + code[0]
    return code


def main():
    code = sources()
    titles = ["Thiết lập và audit split", "Cache có kiểm tra checksum; RMS chỉ fit train",
              "Kiến trúc baseline và kiểm tra gradient", "Evaluator chính thức và decoder",
              "Audit nhãn ignored, kiểm tra loss và kế hoạch đối chứng", "Train 4 trọng số × 2 seed, tự resume",
              "Đối chiếu checkpoint, phân tích từng loại té và tổng hợp"]
    intro = """# Train-only ignored supervision — CNN–TCN, D08 cố định

Chọn GPU rồi **Run all**. Notebook độc lập, không cần chạy main/baseline, không ghi đè checkpoint cũ.
Chỉ thêm giám sát trong **khoảng event ignored của train**. Không dùng validation trong loss, sampling,
fit chuẩn hóa hoặc bổ sung nhãn train. Validation chỉ chọn checkpoint và đánh giá development, không phải test độc lập.

Thiết kế: hai seed 2027/3407 × trọng số ignored 0/0.25/0.5/1; khởi tạo từ đầu, 30 epoch mỗi run,
2048 windows/epoch, batch 8. Không early stopping để giữ số update bằng nhau. D08 cố định
(high .35, low .20, merge .20 s, min duration .60 s); không sweep decoder/ensemble trong thí nghiệm này.
Đây là đối chứng D08 mới, không ép tái tạo điểm .72000 hay ensemble .81771 cũ.

Giữ nguyên sampling cũ ở mọi nhánh: 50% quanh **evaluable train**, 50% uniform.
Ignored được học khi rơi vào core các cửa sổ này; **không bảo đảm tất cả ignored đều được lấy mẫu mỗi epoch**.
Bảng exposure ghi độ phủ từng event để tránh kết luận sai nếu sampling chưa đủ.
Trọng số 0 giữ target/loss cũ; trọng số >0 chỉ mở phần ignored chính xác, evaluable ưu tiên,
đệm ±2 giây vẫn masked. Loss = tổng BCE có trọng số / tổng trọng số frame.
Trọng số ignored nhỏ giảm đóng góp nhưng không sửa độ chính xác của biên nhãn.

Mọi checkpoint, optimizer/RNG, probability, bảng và hình nằm trong
`MyDrive/ABC2027/training_studies/ignored_supervision_<signature>/`.
Cache ~12.2 GiB được giữ trên Drive và sao chép vào runtime để train nhanh; kiểm tra SHA-256 khi dùng lại.
**Mất runtime: Run all lại, không đổi cấu hình**. Run hoàn tất không train lại; run dở tiếp tục từ epoch hoàn tất,
epoch bị ngắt sẽ chạy lại. Không chạy đồng thời hai phiên ghi cùng study. Đổi cấu hình/code/data tạo study khác.
Không cần checkpoint lịch sử. Dự trù vài giờ GPU cho tám run, phụ thuộc runtime và tốc độ Drive.

So sánh từng seed với trọng số 0, xem mean event F1, F1@0.5, FP/giờ và recall theo loại té/dataset.
Hai seed chỉ là kiểm tra ban đầu, không đủ để tuyên bố ý nghĩa thống kê. Không chọn phương án chỉ vì Chute04 tăng.
"""
    cells = [dict(cell_type="markdown", id="ignored-intro", metadata={}, source=intro.splitlines(True))]
    for i, (title, source) in enumerate(zip(titles, code), 1):
        ast.parse(source)
        cells += [dict(cell_type="markdown", id=f"ignored-title-{i}", metadata={}, source=[f"## {i}. {title}\n"]),
                  dict(cell_type="code", id=f"ignored-code-{i}", metadata={}, source=source.splitlines(True), outputs=[], execution_count=None)]
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU", "ignored_supervision": "v1"})
    destination = ROOT / "notebooks/experiments/02_ignored_supervision.ipynb"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing.get("metadata", {}).get("ignored_supervision") != "v1" or any(c.get("outputs") or c.get("execution_count") is not None for c in existing["cells"]):
            raise RuntimeError("Refusing to overwrite a user/executed notebook.")
    destination.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding="utf-8")
    print(f"Created {destination}: {len(code)} executable cells")


if __name__ == "__main__":
    main()
