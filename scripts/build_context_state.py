"""Build the standalone controlled context/state-fusion experiment; preserve old runs."""
import ast
import hashlib
import json
from pathlib import Path

from build_baseline_notebook import sources as baseline_sources
from build_ignored_supervision import sources as ignored_sources

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"
DESTINATION = ROOT / "notebooks/experiments/03_context_state_fusion.ipynb"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def trainer_source():
    code = baseline_sources()[4].split("\nif BASELINE_RESUME_FROM is None:")[0]
    code = replace(code, "def fit_baseline(", "def fit_context(")
    code = replace(code, '"fixed_decoder_mean_f1": epoch_rows[1]', '"fixed_decoder_mean_f1": epoch_rows[0]')
    code = replace(code, '"source_sha256": {name:',
        '"context_scaler": CTX_SCALER, "context_spec": CTX_FEATURE_SPEC,\n'
        '        "implementation": CTX_IMPLEMENTATION_SHA256, "raw_hashes": IGN_RAW_HASHES,\n'
        '        "source_sha256": {name:')
    code = replace(code, 'train_data = StreamWindowDataset(cache_index, gt_records, "train", TRAIN_RMS,',
        'train_data = StreamWindowDataset(cache_index.loc[cache_index["split"].eq("train")],\n'
        '                                    [g for g in gt_records if g["stream_id"] in set(cache_index.loc[cache_index["split"].eq("train"), "stream_id"])], "train", TRAIN_RMS,')
    code = replace(code, 'loss = masked_core_bce(network(x), y)',
        'loss = masked_core_bce(network(x, batch["context"].to(DEVICE, non_blocking=True)), y)')
    code = replace(code, 'sampled_streams = set()', 'sampled_streams = set()\n            sample_digest = hashlib.sha256()')
    code = replace(code, 'sampled_streams.update(batch["stream_id"])',
        'sampled_streams.update(batch["stream_id"])\n'
        '                for sid, start in zip(batch["stream_id"], batch["core_start"].tolist()):\n'
        '                    sample_digest.update(f"{sid}:{start};".encode())')
    code = replace(code, '"epoch": epoch, "train_loss":', '"sampling_sha256": sample_digest.hexdigest(), "epoch": epoch, "train_loss":')
    code = replace(code, '"model_state": cpu_model_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),',
        '"model_state": cpu_model_state(network), "model_config": copy.deepcopy(MODEL_CONFIG),\n'
        '                    "context_scaler": copy.deepcopy(CTX_SCALER), "context_spec": CTX_FEATURE_SPEC, "fit_config": copy.deepcopy(config),')
    code = code.replace('abc2027_baseline_resume_v1', 'abc2027_context_resume_v1').replace('abc2027_baseline_best_v1', 'abc2027_context_best_v1')
    code = replace(code, 'print(f"Epoch {epoch:02d} | loss=', 'print(f"{config[\'arm\']}/s{config[\'seed\']} | E{epoch:02d} | loss=')
    return code


def definitions(name, wanted):
    source = read(name)
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    assert {n.name for n in nodes} == set(wanted)
    return '\n\n'.join(ast.unparse(n) for n in nodes) + '\n'


def inference_library():
    header = '''from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.signal import lfilter
'''
    return (header + read('context_state_features.py') + '\n'
            + definitions('training03_model_smoke.py', ['ChannelLayerNorm', 'TemporalBlock', 'FallTemporalNet'])
            + '\nBaseFallTemporalNet = FallTemporalNet\n'
            + definitions('context_state_model.py', ['ContextFallNet'])
            + definitions('training02_prepare_cache.py', ['feature_chunk'])
            + definitions('training04_evaluation_pipeline.py', ['decode_probabilities', 'state_fingerprint'])
            + definitions('ignored_supervision_cache.py', ['ign_file_sha'])
            + definitions('context_state_inference.py', ['ctx_load_bundle', 'ctx_predict_folder']))


def sources():
    base = baseline_sources()
    setup = replace(base[0], ' / "baseline_reproduction" / RUN_ID', ' / "training_studies" / "context_sessions" / RUN_ID')
    setup += '''
CTX_SEEDS = [2027, 3407]
CTX_EPOCHS = 30
# Optional historical winner. Missing folder => new experiment still runs.
CTX_OLD_SELECTED = DATA_ROOT.parent / "training_studies/cnn_tcn_scratch_sweep_v1_7bb23c170d05b8e2/selected_pipeline"
if DEVICE.type != "cuda":
    raise RuntimeError("Chọn GPU runtime trước khi Run all.")
if len(CTX_SEEDS) != 2 or len(set(CTX_SEEDS)) != 2 or CTX_EPOCHS < 1:
    raise ValueError("Thiết kế yêu cầu hai seed khác nhau và epochs > 0")
'''
    cache = ignored_sources()[1]
    model = base[2] + '\nimport copy\nimport tempfile\ndel model, batch\nmodel = None\n'
    evaluation = base[3]
    # Same official decoder/evaluator and exact coverage; only additional model input.
    inference = evaluation[evaluation.index('@torch.inference_mode()'):evaluation.index('\ndef state_fingerprint')]
    inference = replace(inference, 'logits = network(x)', 'logits = network(x, batch["context"].to(device, non_blocking=True))')
    code = [setup, cache, read('context_state_features.py') + '\n' + read('context_state_cache.py'),
            model + '\n' + read('context_state_model.py') + '''
smoke_ds = ContextWindowDataset(cache_index, gt_records, "train", TRAIN_RMS, samples_per_epoch=2, seed=SEED)
smoke_batch = next(iter(DataLoader(smoke_ds, batch_size=2)))
smoke_cfg = {**MODEL_CONFIG, "use_context": True, "context_features": len(CTX_NAMES), "context_width": 32}
smoke_net = ContextFallNet(smoke_cfg).to(DEVICE)
smoke_loss = masked_core_bce(smoke_net(smoke_batch["x"].to(DEVICE), smoke_batch["context"].to(DEVICE)), smoke_batch["y"].to(DEVICE))
smoke_loss.backward()
assert torch.isfinite(smoke_loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in smoke_net.parameters())
assert any(p.grad.abs().sum() > 0 for p in smoke_net.context_encoder.parameters())
print(f"Context model: {sum(p.numel() for p in smoke_net.parameters()):,} parameters | both branches backward PASS | 0 updates")
for mapping in list(smoke_ds.features.values()) + list(smoke_ds.targets.values()):
    mapping._mmap.close()
del smoke_net, smoke_ds, smoke_batch, smoke_loss
torch.cuda.empty_cache()
''', evaluation + '\n' + inference,
            trainer_source() + '\n' + read('context_state_train.py'),
            read('context_state_report.py'), read('context_state_inference.py')]
    code[0] = f'CTX_INFERENCE_LIBRARY = {inference_library()!r}\n' + code[0]
    digest = hashlib.sha256('\n'.join(code).encode()).hexdigest()
    code[0] = f'CTX_IMPLEMENTATION_SHA256 = {digest!r}\n' + code[0]
    bundle = list(code)
    bootstrap = 'CTX_REPRODUCTION_SOURCE = "CTX_CODE_BUNDLE = " + repr(CTX_CODE_BUNDLE) + "\\nCTX_BOOTSTRAP = " + repr(CTX_BOOTSTRAP) + "\\n" + CTX_BOOTSTRAP + "\\n\\n" + "\\n\\n".join(CTX_CODE_BUNDLE)\n'
    code[0] = f'CTX_CODE_BUNDLE = {bundle!r}\nCTX_BOOTSTRAP = {bootstrap!r}\n' + bootstrap + code[0]
    return code


INTRO = """# CNN–TCN + nhánh ngữ cảnh/chuyển trạng thái — train từ đầu

Chọn GPU → sửa `DATA_ROOT` nếu cần → **Run all**. Không cần chạy notebook khác.
Đây là phương pháp cải tiến **cần kiểm nghiệm**, không phải kết quả đã vượt 0,81771.
Notebook không sửa main, baseline, dữ liệu hay checkpoint cũ.

## Ý tưởng

Nhánh cũ nhìn hình dạng chuyển động: CIR → EMA residual + sai phân → train RMS/asinh → shared CNN → TCN.
Nhánh mới nhìn sự thay đổi quanh từng thời điểm: năng lượng theo radar/range band, entropy,
tương quan radar, thay đổi profile và độ ổn định trước/sau ở 1/2/4 s → chuẩn hóa train → TCN nhỏ →
cộng đặc trưng vào nhánh cũ trước TCN → xác suất từng frame → event.
Profile được rút gọn thành 4 dải range cố định; chỉ dùng chênh lệch/variance, không đưa profile tĩnh tuyệt đối vào mô hình.
Không diễn giải các đặc trưng này là tư thế cơ thể hay bằng chứng nhân quả.

Đặc trưng tính tại **mọi frame trên stream liên tục**, không crop theo nhãn, không biết loại té,
dataset nguồn hay điểm nối segment. Đầu stream dùng phần ngữ cảnh có sẵn và cờ độ phủ, không vòng sang stream khác.
Mô hình **offline/noncausal**: descriptors đọc tối đa 4 s trước/sau, rồi được xử lý trong cửa sổ 8 s.
Vì có tích hợp thời gian trong mạng, đây không phải độ trễ online 4 s; không báo start error như alarm latency.
Stream ghép nhân tạo có thể chứa shortcut; phương pháp này không loại trừ hoàn toàn rủi ro đó.

## Đối chứng và ngân sách

Hai seed 2027/3407 × hai nhánh control/context = **4 run, mỗi run 30 epoch**.
Mỗi epoch 2048 windows, batch 8, masked BCE, AdamW 3e-4→3e-5, dropout .15, 50% evaluable-centered/50% uniform.
Không thêm ignored supervision (thí nghiệm trước chưa cho cải thiện nhất quán). Ignored ±2 s được mask, evaluable ưu tiên.
Cùng cửa sổ và số update ở mỗi cặp seed; kiểm tra sampling hash. Khởi tạo backbone cùng seed;
thêm nhánh làm chuỗi RNG/dropout khác nên không tuyên bố training bitwise ghép cặp.
Không early stopping; chọn best epoch bằng D08 cố định. Dự trù **vài giờ GPU**, tùy loại máy/Drive.

Sau train: đối chứng D08 theo seed, từng stream/loại té, gained/lost TP, learning curves.
Sau đó so 4 single + mean hai seed mỗi nhánh với **2 decoder chốt trước**: D08 và decoder ensemble35.
Nếu tìm thấy bộ 0,81771: xác minh artifacts/data/RMS, inference lại bốn member; thêm bộ cũ và hai blend
với context ensemble (25%/50% context). Tối đa 18 cặp model/decoder, không mở rộng sweep theo output.
Hai seed và validation đã dùng nhiều lần **không phải chứng minh thống kê/test độc lập**.
Chọn theo mean event F1 @0.1/0.3/0.5, tie-break đúng BTC; không chọn chỉ vì recall Chute04 tăng.

## Quy tắc và lưu trữ

Chỉ CIR của **published challenge streams**; không dùng LIARA source recordings/external copy.
Validation không vào loss, sampler hoặc scaler; chỉ đánh giá/chọn checkpoint/cấu hình.
Evaluator từ gói BTC, `ignore_flagged=True`; CSV `stream_id,t_start,t_end,score`, không gửi submission tự động.
Official test chưa có trong gói hiện tại. Cell cuối định nghĩa inference cho folder test H5 không cần nhãn;
mặc định không chạy test. Khi BTC cập nhật release/rules cần kiểm tra lại.

Mọi checkpoint best/last, optimizer/RNG, cache, scaler, probability, báo cáo và code backup nằm trên Drive.
Cache lớn có bản runtime để tăng tốc (~12.2 GiB + descriptors); **không chỉ lưu /content**.
Mất runtime: **Run all cùng code/cấu hình**, tự tiếp tục từ epoch đã lưu; epoch dở chạy lại.
Đổi code/config/data tạo study mới. Không chạy hai runtime ghi cùng study.
Bản selected bundle có checksum và notebook restore/inference riêng trên Drive, không cần train lại.
Giữ nguyên bộ 0,81771; nếu ứng viên không tốt hơn, không tuyên bố nâng cấp.
"""


def main():
    code = sources()
    titles = ["Dữ liệu, quy tắc và cấu hình", "Cache CIR và RMS chỉ từ train",
              "Đặc trưng ngữ cảnh liên tục, chuẩn hóa train", "Hai kiến trúc và backbone đối chứng",
              "Decoder/evaluator BTC và kiểm tra hợp đồng", "Train có đối chứng, tự resume trên Drive",
              "Đánh giá, đối chiếu baseline và đóng gói ứng viên", "Inference stream mới, không cần nhãn"]
    cells = [{"cell_type": "markdown", "id": "context-intro", "metadata": {}, "source": INTRO.splitlines(True)}]
    for i, (source, title) in enumerate(zip(code, titles)):
        ast.parse(source)
        cells.extend([{"cell_type": "markdown", "id": f"ctx-title-{i}", "metadata": {}, "source": [f"## {i+1}. {title}\n"]},
                      {"cell_type": "code", "id": f"ctx-code-{i}", "metadata": {}, "source": source.splitlines(True), "outputs": [], "execution_count": None}])
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU", "context_state": "v1"}}
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if old.get("metadata", {}).get("context_state") != "v1" or any(c.get("outputs") or c.get("execution_count") is not None for c in old["cells"]):
            raise RuntimeError("Refusing to overwrite user/executed notebook")
    DESTINATION.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding="utf-8")
    print(f"Created {DESTINATION}: {len(code)} code cells")


if __name__ == "__main__":
    main()
