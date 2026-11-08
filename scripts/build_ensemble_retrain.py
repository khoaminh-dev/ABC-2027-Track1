"""Standalone scratch retraining of the four frozen ensemble35 members, no new search."""
import ast
import hashlib
import json
from pathlib import Path

from build_baseline_notebook import sources as baseline_sources
from build_ignored_supervision import sources as ignored_sources

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/baselines/03_ensemble_08177_train.ipynb"


def read(name):
    return (ROOT / "notebooks/cells" / name).read_text(encoding="utf-8")


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def definitions(name, names):
    nodes = [n for n in ast.parse(read(name)).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    return '\n\n'.join(ast.unparse(n) for n in nodes) + '\n'


def trainer_source():
    source = baseline_sources()[4].split('\nif BASELINE_RESUME_FROM is None:')[0]
    source = replace(source, '"minimum_epochs": 10,', '"minimum_epochs": 10,\n    "positive_weight": 1.0,')
    source = replace(source, 'loss = masked_core_bce(network(x), y)', '''logits = network(x)[:, CONTEXT:CONTEXT + CORE_FRAMES]
                valid = y >= 0
                element_loss = F.binary_cross_entropy_with_logits(
                    logits.float(), y.clamp_min(0).float(), reduction="none",
                    pos_weight=torch.tensor(config["positive_weight"], device=DEVICE),
                )
                loss = (element_loss * valid).sum() / valid.sum().clamp_min(1)''')
    source = replace(source, 'del x, y, loss, gradient_norm', 'del x, y, loss, gradient_norm, logits, valid, element_loss')
    source = replace(source, '"source_sha256": {name:',
                     '"raw_sha256": IGN_RAW_HASHES, "implementation": RETRAIN_IMPLEMENTATION_SHA256,\n        "source_sha256": {name:')
    return source


def inference_library():
    header = '''from pathlib import Path
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import re
import shutil
import time
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import lfilter
'''
    helpers = definitions('ignored_supervision_cache.py', ['ign_file_sha', 'ign_json_save'])
    helpers = helpers.replace('ign_file_sha', 'latest_sha').replace('ign_json_save', 'latest_json')
    return (header + helpers
            + definitions('training03_model_smoke.py', ['ChannelLayerNorm', 'TemporalBlock', 'FallTemporalNet'])
            + definitions('training02_prepare_cache.py', ['feature_chunk'])
            + definitions('training04_evaluation_pipeline.py', ['decode_probabilities', 'state_fingerprint'])
            + definitions('baseline_latest_inference.py', ['latest_cache_h5', 'LatestInferenceWindows', 'latest_predict_h5'])
            + definitions('baseline_latest_export.py', ['latest_predict_folder'])
            + read('ensemble_retrain_restore.py'))


def sources():
    base = baseline_sources()
    setup = replace(base[0], ' / "baseline_reproduction" / RUN_ID', ' / "training_studies" / "ensemble35_retrain_sessions" / RUN_ID')
    setup += '''
# Same tag/code/data resumes this new training study. Change tag to start a fresh repeat.
RETRAIN_TAG = "repeat_01"
if DEVICE.type != "cuda":
    raise RuntimeError("Chọn GPU trước khi Run all.")
'''
    code = [setup, ignored_sources()[1], base[2], base[3],
            'import gc\n' + trainer_source() + '\n' + read('ensemble_retrain_run.py'),
            read('ensemble_retrain_export.py')]
    code[0] += f'\nRETRAIN_INFERENCE_SOURCE = {inference_library()!r}\n'
    digest = hashlib.sha256('\n'.join(code).encode()).hexdigest()
    code[0] = f'RETRAIN_IMPLEMENTATION_SHA256 = {digest!r}\n' + code[0]
    bundle = list(code)
    bootstrap = 'RETRAIN_REPRODUCTION_SOURCE = "RETRAIN_CODE_BUNDLE = " + repr(RETRAIN_CODE_BUNDLE) + "\\nRETRAIN_BOOTSTRAP = " + repr(RETRAIN_BOOTSTRAP) + "\\n" + RETRAIN_BOOTSTRAP + "\\n\\n" + "\\n\\n".join(RETRAIN_CODE_BUNDLE)\n'
    code[0] = f'RETRAIN_CODE_BUNDLE = {bundle!r}\nRETRAIN_BOOTSTRAP = {bootstrap!r}\n' + bootstrap + code[0]
    return code


INTRO = """# Train lại từ đầu — recipe ensemble đã đạt development F1 0,81771

**Đây là notebook TRAIN, không phải restore.** Một file độc lập: GPU → kiểm tra `DATA_ROOT` → Run all.
Không cần main, notebook khác, `selected_pipeline` hay bất kỳ checkpoint lịch sử nào.
Bốn mô hình bắt đầu bằng trọng số ngẫu nhiên theo seed; chỉ resume `last.pt` của chính study mới nếu bị ngắt.

## Khóa đúng cấu hình đã thắng

| Thứ tự ensemble | Seed | Trọng số positive trong BCE | Dropout | Trọng số ensemble |
|---|---:|---:|---:|---:|
| 1 | 3407 | 1.0 | 0.15 | 0.25 |
| 2 | 2027 | 1.5 | 0.15 | 0.25 |
| 3 | 3407 | 2.0 | 0.15 | 0.25 |
| 4 | 2027 | 1.0 | 0.15 | 0.25 |

"Trọng số positive" là hệ số phạt loss cho frame té, **không phải weights đã học**.
Weights của CNN–TCN được optimizer học lại từ đầu, không sao chép từ bộ 0,81771.

Cùng shared CNN–TCN 327.213 tham số/mô hình, EMA tau 3 s + frame difference,
RMS fit chỉ train, asinh, input 8 s/core 4 s/context 2 s mỗi phía.
Không thêm nhánh context mới, radar permutation hay ignored supervision.
Train: 2048 windows/epoch, batch 8, 50% quanh evaluable train + 50% uniform; jitter ±1 s;
AdamW LR 3e-4→3e-5, warmup 2, weight decay 1e-4, gradient clip 5, float32.
Tối đa 30 epoch/run, minimum 10, patience 8, min delta 1e-4 — **giữ early stopping của study gốc**.

Chọn checkpoint mỗi member bằng đúng 4 decoder của lần train cũ:
high/low .35/.20, .50/.30, .65/.40 (gap .20 s, min .20 s), và D08 (.35/.20, gap .20, min .60).
Không dùng final decoder để thay đổi cách chọn epoch; không ép epoch bằng lần cũ.
Sau train: trung bình probability theo thứ tự trên bằng float64 rồi cast float32;
**final decoder cố định high .80 / low .30 / gap .40 s / min .20 s**.
Không chạy lại sweep 12 models hoặc tìm decoder/ensemble mới.

## Đánh giá trung thực

BTC: mean event F1 @tIoU .1/.3/.5, `ignore_flagged=True`, tie-break median absolute start error rồi FA/h @.3.
Mốc lịch sử là **0.81770833**, F1 .875/.828125/.75; @.3 TP53/FP8/FN14.
Notebook tính điểm mới thật từ prediction; không gán sẵn điểm hay dừng khi "đạt 0.81".
Cùng recipe/seed không bảo đảm weights hoặc điểm hoàn toàn giống khi GPU/PyTorch/CUDA khác,
đặc biệt adaptive pooling CUDA có cảnh báo nondeterministic. Đây là tái huấn luyện recipe đã chọn,
không phải tái chạy toàn bộ quá trình khám phá 12 models. Validation vẫn là development, không phải test độc lập.
Runtime tham chiếu trước đây: Python 3.13.15, PyTorch 2.11.0+cu130, Tesla T4; không tự cài đè môi trường.

Chỉ dùng published challenge streams; không dùng source LIARA/external copy.
Validation không vào loss/sampler/RMS. Ignored ±2 s được mask, evaluable ưu tiên khi chồng vùng.
Input có ngữ cảnh tương lai: offline/noncausal, không coi start offset là độ trễ cảnh báo online đo thực tế.

## Drive và chạy lại

Cache ~12.2 GiB giữ trên Drive và có bản runtime. Checkpoint best/last, optimizer/RNG, lịch sử,
probability, CSV, code backup và bundle cuối đều vào `ABC2027/training_studies/ensemble35_retrain_<signature>/`.
**Mất runtime: Run all cùng code và `RETRAIN_TAG`**; resume từ epoch hoàn tất, epoch dở chạy lại.
Run đã xong không cập nhật weights nữa; vẫn kiểm tra lại inference. Không chạy hai runtime ghi cùng study.
Muốn train mới hoàn toàn lần khác: đổi `RETRAIN_TAG` (không đổi seed/config nếu muốn tái lập recipe).
Dự trù vài giờ GPU cho tối đa 120 epoch; log một dòng/epoch. Không sửa các notebook/checkpoint cũ.

Cuối notebook xuất `trained_pipeline/RESTORE_TRAINED_ENSEMBLE.ipynb` để lần sau chỉ nạp mô hình.
Hàm inference H5 không cần nhãn có sẵn trong bundle; không tự chạy hoặc gửi test submission.
"""


def main():
    titles = ['Thiết lập dữ liệu và lần tái huấn luyện', 'Cache và chuẩn hóa chỉ trên train',
              'CNN–TCN đúng kiến trúc cũ', 'Evaluator BTC và kiểm tra decoder',
              'Train bốn mô hình từ đầu, tự resume', 'Ensemble cố định, chấm điểm mới và lưu toàn bộ lên Drive']
    code = sources()
    cells = [{"cell_type": "markdown", "id": "retrain-intro", "metadata": {}, "source": INTRO.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, code)):
        ast.parse(source)
        cells.extend([{"cell_type": "markdown", "id": f"title-{i}", "metadata": {}, "source": [f"## {i+1}. {title}\n"]},
                      {"cell_type": "code", "id": f"code-{i}", "metadata": {}, "outputs": [], "execution_count": None,
                       "source": source.splitlines(True)}])
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "ensemble35_retrain": "v1", "accelerator": "GPU", "language_info": {"name": "python"},
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}}}
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if old.get("metadata", {}).get("ensemble35_retrain") != 'v1' or any(c.get("outputs") or c.get("execution_count") is not None for c in old['cells']):
            raise RuntimeError("Refusing to overwrite executed/user notebook")
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f"Created {DESTINATION}: 6 code cells; no historical weights required")


if __name__ == '__main__':
    main()
