"""Build notebook 08: deployment-matched six-member train-OOF rescue selector."""
import ast
import hashlib
import json
from pathlib import Path

from build_baseline_notebook import sources as baseline_sources
from build_ignored_supervision import sources as ignored_sources


ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"
DESTINATION = ROOT / "notebooks/experiments/08_six_member_oof_marginal_selector.ipynb"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def sources():
    base = baseline_sources()
    setup = base[0].replace(' / "baseline_reproduction" / RUN_ID',
                            ' / "training_studies" / "six_member_oof_sessions" / RUN_ID')
    setup += '''
import copy
import gc
import io
import joblib
import platform
import sklearn
from contextlib import redirect_stdout

OOF_SOURCE = DATA_ROOT.parent / "training_studies/stream_oof_refiner_5ec9f0b34220f81d7421"
FUSION_SOURCE = DATA_ROOT.parent / "event_fusion_experiments/20261026T044204_246985Z"
ANCHOR_BUNDLE = FUSION_SOURCE / "selected_event_pipeline"
required_s6 = [OOF_SOURCE / "completion.json", OOF_SOURCE / "output_manifest.json",
               OOF_SOURCE / "protocol.json", ANCHOR_BUNDLE / "artifact_manifest.json",
               ANCHOR_BUNDLE / "selected_policy.json", ANCHOR_BUNDLE / "validation_predictions.csv",
               ANCHOR_BUNDLE / "base_models/pipeline.json"]
missing_s6 = [str(path) for path in required_s6 if not path.is_file()]
if missing_s6:
    raise FileNotFoundError("Thiếu artifact nguồn: " + str(missing_s6))
if DEVICE.type != "cuda":
    raise RuntimeError("Chọn GPU runtime trước khi Run all.")
'''
    # ContextWindowDataset resolves ctx_standardize at iteration time.  Embed the
    # complete label-free feature library before the dataset class so a standalone
    # Colab runtime never depends on definitions from notebook 03/05.
    model = (base[2] + "\nimport copy\n" + read("context_state_features.py") + "\n" +
             read("context_state_model.py"))
    evaluation = base[3]
    inference = evaluation[evaluation.index("@torch.inference_mode()"):evaluation.index("\ndef state_fingerprint")]
    if inference.count('logits = network(x)') != 1:
        raise AssertionError("Inference template changed")
    inference = inference.replace('logits = network(x)', 'logits = network(x, batch["context"].to(device))')
    libraries = (evaluation + "\n" + inference + "\n" + read("event_fusion_core.py") + "\n" +
                 read("oof_refiner_core.py") + "\n" + read("marginal_rescue_core.py") + "\n" +
                 read("six_oof_core.py"))
    code = [setup, ignored_sources()[1], model, libraries,
            read("oof_refiner_train.py") + "\n" + read("six_oof_setup.py"),
            read("six_oof_build.py"), read("six_oof_fit.py"),
            read("six_oof_validate.py"), read("six_oof_report.py")]
    digest = hashlib.sha256("\n\n".join(code).encode()).hexdigest()
    code[0] += f"\nS6_IMPLEMENTATION_SHA256 = {digest!r}\nS6_CORE_SOURCE = {read('six_oof_core.py')!r}\n"
    bundle = list(code)
    maker = '''def make_s6_backup(bundle):
    first = "S6_CODE_BUNDLE = " + repr(bundle) + "\\nS6_BACKUP_MAKER = " + repr(S6_BACKUP_MAKER) + "\\n" + S6_BACKUP_MAKER + "\\nS6_NOTEBOOK_BACKUP = make_s6_backup(S6_CODE_BUNDLE)\\n" + bundle[0]
    cells = [dict(cell_type='code', id=f's6-backup-{i}', metadata={}, execution_count=None,
                  outputs=[], source=source.splitlines(True)) for i, source in enumerate([first] + bundle[1:])]
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'}},
                cells=cells)
'''
    code[0] = (f"S6_CODE_BUNDLE = {bundle!r}\nS6_BACKUP_MAKER = {maker!r}\n" + maker +
               "\nS6_NOTEBOOK_BACKUP = make_s6_backup(S6_CODE_BUNDLE)\n" + code[0])
    return code


INTRO = '''# 08 — Six-member OOF marginal selector

**Notebook độc lập, GPU → Run all.** Notebook không sửa các run cũ và không tự gửi submission.

## Mục tiêu

Hệ tốt nhất hiện tại đạt **mean event F1 development 0,83204134** với bốn CNN–TCN cũ,
hai CNN–TCN context, blend 75/25 và event-level context rescue. Notebook 07 đã cứu thêm TP nhưng
không vượt anchor vì selector học trên proposal OOF hai mô hình trong khi triển khai trên sáu mô hình.

Notebook này loại bỏ hai sai khác chính:

1. Mỗi fold train có đúng **4 old + 2 context member**. Hai member đã có từ notebook 05 được kiểm tra
   và tái sử dụng; train thêm bốn member/fold, tổng cộng 12 model mới.
2. Anchor train OOF được dựng bằng đúng rule `blend_rescue_dual_moderate`, không còn dùng blend E35 đơn.

Selector nhận thêm đặc trưng đồng thuận/bất đồng giữa sáu member: số member cùng vượt ngưỡng,
phân tán xác suất, support theo old/context, pre/post support và khoảng cách hai family. Các feature
đều bất biến khi đổi thứ tự model; không dùng subtype, source, stream ID, timestamp tuyệt đối hay nhãn validation.

## Protocol khóa trước

- Ba stream-fold giống notebook 05; preprocessing/RMS/scaler chỉ fit trên stream của phần train mỗi fold.
- Sáu recipe/fold dùng 20 epoch cố định; không chọn checkpoint bằng held fold hoặc validation.
- Proposal/anchor trên held stream là OOF. Target là thay đổi TP/FP/ignored chính thức khi thêm riêng
  từng rescue sau exact anchor.
- Cross-fit selector theo ba fold; grid nhỏ multiplier/FP penalty/threshold chỉ dùng train OOF.
- Policy và model được serialize, checksum và freeze trước khi nạp probability validation.
- Khi đánh giá, giữ nguyên mọi anchor event; rescue xếp sau anchor nên không được phép làm mất TP cũ.
- Điểm được tính bằng evaluator BTC với ignore-flagged và mean event F1 @0.1/0.3/0.5.

## Chi phí và resume

Train thêm **12 × 20 epoch × 256 batch = 61.440 optimizer step**. Trên T4 có thể mất vài giờ.
Log một dòng/epoch. Checkpoint, optimizer, RNG, held probabilities, feature, selector, CSV và báo cáo
đều lưu trong `MyDrive/ABC2027/training_studies/six_member_oof_marginal_<signature>/`.
Nếu runtime mất, chạy lại Run all: epoch hoàn tất được resume; epoch đang dở chạy lại.

## Giới hạn cần báo cáo

- Stream OOF chưa source-disjoint; source recording lặp có thể xuất hiện ở fit và held stream.
- OOF dùng epoch 20 cố định, còn các member lịch sử từng được chọn epoch trên development; vì vậy vẫn còn
  sai khác nhỏ so với deployment, nhưng cấu trúc ensemble/proposal/anchor đã khớp.
- Validation đã được xem nhiều vòng và chỉ có 67 evaluable events: kết quả là development, không phải test độc lập.
- Mô hình offline/noncausal; sai lệch biên không phải độ trễ cảnh báo online.
- Kết quả âm vẫn được lưu và báo cáo; chỉ promote nếu thật sự vượt anchor theo evaluator chính thức.
'''


def main():
    code = sources()
    titles = ["Drive, dữ liệu và nguồn artifact", "Cache CIR/RMS", "CNN–TCN và nhánh context",
              "Evaluator, event fusion và feature sáu member", "Protocol, resume và trainer",
              "Train/reuse 18 fold-model và dựng OOF", "Cross-fit selector và freeze",
              "Nạp validation sau freeze", "Chấm điểm và lưu báo cáo"]
    cells = [{"cell_type": "markdown", "id": "s6-intro", "metadata": {},
              "source": INTRO.splitlines(True)}]
    for index, (title, source) in enumerate(zip(titles, code), 1):
        ast.parse(source)
        cells.extend([
            {"cell_type": "markdown", "id": f"s6-title-{index}", "metadata": {},
             "source": [f"## {index}. {title}\n"]},
            {"cell_type": "code", "id": f"s6-code-{index}", "metadata": {},
             "execution_count": None, "outputs": [], "source": source.splitlines(True)},
        ])
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"six_member_oof": "v1", "accelerator": "GPU",
                             "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if old.get("metadata", {}).get("six_member_oof") != "v1" or any(
                cell.get("outputs") or cell.get("execution_count") is not None for cell in old["cells"]):
            raise RuntimeError("Refusing to overwrite an executed/user notebook")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Created", DESTINATION, "|", len(code), "code cells")


if __name__ == "__main__":
    main()
