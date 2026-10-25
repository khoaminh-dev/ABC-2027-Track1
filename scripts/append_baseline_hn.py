"""Append D1 experiment without replacing user code or captured outputs."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def trainer_source():
    source = read("training06_baseline_fit.py")
    source = source[source.index("def fit_baseline("):source.index("\nif BASELINE_RESUME_FROM is None:")]
    source = replace_once(source, "def fit_baseline(config, decoders, destination, resume_from=None):",
                          "def fit_hn_experiment(config, decoders, destination, resume_from=None, pool=None):\n"
                          "    pool = list(pool or [])\n"
                          "    if config['pool_sha256'] != hn_digest(pool):\n"
                          "        raise ValueError('Hard pool khác config.')\n"
                          "    if decoders != [HN_DECODER]:\n"
                          "        raise ValueError('D1 yêu cầu đúng một decoder D08 cố định.')")
    source = replace_once(source,
        'train_data = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS,\n'
        '                                    samples_per_epoch=config["samples_per_epoch"], seed=config["seed"])',
        'train_data = HardNegativeDataset(cache_index, gt_records, "train", TRAIN_RMS,\n'
        '                                    samples_per_epoch=config["samples_per_epoch"], seed=config["seed"],\n'
        '                                    hard_pool=pool, max_repeats=config["max_hard_repeats"])')
    source = source.replace('"abc2027_baseline_resume_v1"', '"abc2027_hard_negative_resume_v1"')
    source = replace_once(source, '"sampler": "50% event-centered, 50% uniform; new windows each epoch"',
        '"sampler": "50% event; up to 25% hard negative; remaining uniform", "hard_pool_sha256": hn_digest(pool)')
    source = replace_once(source, "event_windows = uniform_windows = 0", "event_windows = uniform_windows = hard_windows = 0")
    source = replace_once(source, 'uniform_windows += batch["sampling"].count("uniform")',
                          'uniform_windows += batch["sampling"].count("uniform")\n'
                          '                hard_windows += batch["sampling"].count("hard_negative")')
    source = replace_once(source, '"event_windows": event_windows, "uniform_windows": uniform_windows,',
        '"event_windows": event_windows, "uniform_windows": uniform_windows, "hard_windows": hard_windows,')
    source = replace_once(source, '"fixed_decoder_mean_f1": epoch_rows[1]["mean_event_f1"]',
                          '"fixed_decoder_mean_f1": epoch_rows[0]["mean_event_f1"]')
    source = replace_once(source,
        '                if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):\n'
        '                    print(f"Epoch {epoch:02d}/{config[\'epochs\']} | train {batch_index}/{len(train_batches)} | loss={loss_sum / valid_count:.4f}", flush=True)\n', '')
    source = replace_once(source, '            print(f"Epoch {epoch:02d} | validation toàn bộ stream...", flush=True)\n', '')
    source = replace_once(source, 'print(f"Epoch {epoch:02d} | mean F1=',
                          'print(f"Epoch {epoch:02d} | loss={loss_sum / valid_count:.4f} | hard={hard_windows} | mean F1=')
    return source


def new_sources():
    common = read("baseline_hn_common.py") + "\n" + trainer_source() + "\n" + read("baseline_hn_control.py")
    sources = [common, read("baseline_hn_mine.py"), read("baseline_hn_train.py"), read("baseline_hn_compare.py")]
    digest = hashlib.sha256("\n".join(sources).encode()).hexdigest()
    sources[0] = f'HN_IMPLEMENTATION_SHA256 = "{digest}"\n' + sources[0]
    return sources


def main():
    path = ROOT / "notebooks/baselines/01_historical_072_train.ipynb"
    main_before = (ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb").read_bytes()
    raw = path.read_bytes()
    notebook = json.loads(raw)
    prefix = []
    for cell in notebook["cells"]:
        if cell.get("id", "").startswith("baseline-hn-"):
            break
        prefix.append(cell)
    if len(prefix) != len(notebook["cells"]) and any(c.get("outputs") for c in notebook["cells"][len(prefix):]):
        raise RuntimeError("D1 has captured outputs; preserve manually before replacing its cells.")
    backup = ROOT / "tmp/notebook_backups" / ("baseline_before_d1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".ipynb")
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)
    # Only an empty unexecuted trailing placeholder may be replaced.
    if prefix and prefix[-1]["cell_type"] == "code" and not "".join(prefix[-1]["source"]).strip() and not prefix[-1].get("outputs") and prefix[-1].get("execution_count") is None:
        prefix.pop()
    intro = """## Thí nghiệm D1 — hard-negative sampling, đối chứng D08 cố định

Phần baseline lịch sử phía trên giữ nguyên. Bốn cell dưới chạy **hai run mới**: R0 (sampling gốc) và D1 (sampling hard-negative); cùng seed 2027, kiến trúc, loss, ngân sách và **chọn checkpoint bằng D08 cố định**. Mốc baseline cũ chỉ là tham chiếu vì cách chọn checkpoint khác.

Nếu đã chạy xong 1–6 trong runtime hiện tại, chỉ chạy tiếp 7–10. Mất runtime thì đặt `BASELINE_RESUME_FROM` ở cell 1 về **last.pt của baseline cũ**, rồi Run all: baseline hoàn tất không train lại; R0/D1 tự resume theo study signature. Nếu để None, phần baseline sẽ tạo run mới như trước. Các output hiện trên màn hình không thay thế trạng thái runtime.

Mỗi run mới tối đa 30 epoch, có early stopping; dự trù khoảng một giờ tổng cộng ở tốc độ baseline hiện tại, chưa kể tạo cache. D1 không fine-tune R0: khởi tạo ngẫu nhiên lại cùng seed. Pool chỉ từ prediction trên train, loại cả cửa sổ input 8 giây chạm evaluable/ignored ±2 s; label 0 nghĩa là ngoài nhãn fall, không chứng minh nền đã được gán nhãn hoàn hảo.

Sampling giữ 50% event, tối đa 25% hard-negative, còn lại uniform. Giới hạn 32 cửa sổ/stream, không chồng cửa sổ đã chọn, tối đa 4 lần/mẫu/epoch; pool nhỏ thì tự giảm phần hard. Không có pool hợp lệ thì bỏ qua D1. Teacher được chọn trên development val nhưng **không khai thác FP hay tín hiệu val làm mẫu train**; đây không phải đánh giá độc lập.

Artifacts nằm trong `ABC2027/training_studies/baseline_d1_<signature>/`, không ghi đè baseline. Giữ `model` và `VAL_PROBABILITIES` của baseline; tên biến thí nghiệm tách riêng. Chưa triển khai các hướng A/B/C/E/F ở vòng này.
"""
    new = [{"cell_type": "markdown", "id": "baseline-hn-intro", "metadata": {}, "source": intro.splitlines(True)}]
    titles = ["7. R0 — đối chứng D08 và bộ chạy thí nghiệm", "8. Tạo hard-negative pool chỉ từ train",
              "9. D1 — train mới với hard-negative sampling", "10. Đối chiếu R0 / D1 và phân tích lỗi"]
    for i, (title, source) in enumerate(zip(titles, new_sources()), 7):
        ast.parse(source)
        new.append({"cell_type": "markdown", "id": f"baseline-hn-title-{i}", "metadata": {}, "source": [f"## {title}\n"]})
        new.append({"cell_type": "code", "id": f"baseline-hn-code-{i}", "metadata": {}, "source": source.splitlines(True), "outputs": [], "execution_count": None})
    notebook["cells"] = prefix + new
    notebook["metadata"]["hard_negative_experiment"] = {"version": "v1", "cells": 4}
    if path.read_bytes() != raw:
        raise RuntimeError("Notebook changed while assembling; retry against latest save.")
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    check = json.loads(path.read_text(encoding="utf-8"))
    assert check["cells"][:len(prefix)] == prefix
    assert (ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb").read_bytes() == main_before
    print(f"PASS: preserved {len(prefix)} existing cells including outputs; appended 4 executable cells")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
