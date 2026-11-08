import shutil
import platform

EF_EXPORT_DIR = AUDIT_DIR / "selected_event_pipeline"
EF_EXPORT_DIR.mkdir(exist_ok=False)
base_copy = EF_EXPORT_DIR / "base_models"
base_copy.mkdir()
# Copy exactly the verified source manifest, not arbitrary sibling runs/files.
for name, digest in manifest["sha256"].items():
    source = audit_child(BUNDLE_DIR, name)
    if audit_sha(source) != digest:
        raise IOError(f"Source changed during experiment: {name}")
    target = audit_child(base_copy, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if audit_sha(target) != digest:
        raise IOError(f"Copy verification failed: {name}")
shutil.copy2(BUNDLE_DIR / "artifact_manifest.json", base_copy / "artifact_manifest.json")
shutil.copy2(DATA_ROOT / "src/abc2027/evaluate.py", EF_EXPORT_DIR / "evaluate.py")
(EF_EXPORT_DIR / "event_fusion.py").write_text(EF_POSTPROCESSING_LIBRARY, encoding="utf-8")
shutil.copy2(AUDIT_DIR / (EF_SELECTED + ".csv"), EF_EXPORT_DIR / "validation_predictions.csv")
selected_policy = {
    "version": "event_fusion_rescue_v1", "candidate": EF_SELECTED,
    "policy": next((p for p in EF_PLAN if p["id"] == EF_SELECTED), None),
    "control_decoder": CANDIDATES[EF_SELECTED]["decoder"] if EF_SELECTED in NATIVE else None,
    "controls_allowed_to_win": True, "score_semantics": "control: mean p; fusion: anchor-priority ranking, NOT calibrated p",
    "report": EF_REPORTS[EF_SELECTED], "source_study": str(STUDY_DIR),
    "source_manifest_sha256": audit_sha(BUNDLE_DIR / "artifact_manifest.json"),
    "implementation_sha256": EF_IMPLEMENTATION_SHA256, "selection_scope": "development, not independent test",
    "raw_h5_inference_in_this_notebook": False, "optimizer_steps": 0,
    "new_data_interface": "ef_apply_selected(families, two_context_members, candidate); aligned 50Hz probabilities; no GT",
}
audit_json(selected_policy, EF_EXPORT_DIR / "selected_policy.json")
restore_code = '''from pathlib import Path
from datetime import datetime, timezone
import importlib.util
from google.colab import drive
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
BUNDLE = Path(__BUNDLE__)
# Only import your own trusted bundle. Replay does not need GT or the training notebook.
spec = importlib.util.spec_from_file_location('event_fusion', BUNDLE / 'event_fusion.py')
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)
output = BUNDLE.parent / ('replayed_validation_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.csv')
predictions, decisions = fusion.ef_replay(BUNDLE, output)
print('Replayed cached validation only:', output, '| events:', len(predictions))
print('No training, no new test inference, no automatic submission.')
'''.replace("__BUNDLE__", repr(str(EF_EXPORT_DIR)))
restore_nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": [
        "# Khôi phục event-fusion đã chọn\nChỉ tái tạo CSV validation từ xác suất đã lưu. Không train; không inference test mới. Bundle lưu đủ sáu checkpoint và postprocessor.\n"]},
        {"cell_type": "code", "id": "replay", "metadata": {}, "execution_count": None, "outputs": [], "source": restore_code.splitlines(True)}]}
audit_json(restore_nb, EF_EXPORT_DIR / "restore_cached_validation.ipynb")
def ef_seal_export():
    audit_json({"sha256": {p.relative_to(EF_EXPORT_DIR).as_posix(): audit_sha(p) for p in sorted(EF_EXPORT_DIR.rglob("*"))
                           if p.is_file() and p != EF_EXPORT_DIR / "artifact_manifest.json"}}, EF_EXPORT_DIR / "artifact_manifest.json")
ef_seal_export()
# Execute the exported independent module; verify CSV and official metrics,
# rather than merely trusting that serializing the configuration was sufficient.
spec = importlib.util.spec_from_file_location("event_fusion_exported", EF_EXPORT_DIR / "event_fusion.py")
exported = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exported)
replay_csv = AUDIT_DIR / "export_replayed_validation.csv"
exported.ef_replay(EF_EXPORT_DIR, replay_csv)
replayed = official_evaluator.validate_predictions(replay_csv, VAL_DURATIONS)
expected = EF_PREDICTIONS[EF_SELECTED]
if len(replayed) != len(expected) or any(any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end", "score"]) for a, b in zip(replayed, expected)):
    raise AssertionError("Export replay changed prediction bounds/order/scores")
replayed_report = official_evaluator.evaluate(VAL_GT, replayed, VAL_DURATIONS)
if replayed_report != EF_REPORTS[EF_SELECTED]:
    raise AssertionError("Export replay changed official evaluation")
audit_json({"status": "PASS", "cached_probability_replay": True, "raw_h5_reinference": False,
            "report": replayed_report}, EF_EXPORT_DIR / "export_verification.json")
ef_seal_export()

def ef_md_table(frame):
    # Avoid optional tabulate dependency in a clean Colab runtime.
    data = frame.copy()
    def cell(v):
        if isinstance(v, float):
            return "N/A" if not math.isfinite(v) else f"{v:.5f}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, data.columns)) + " |", "| " + " | ".join(["---"]*len(data.columns)) + " |"] +
                     ["| " + " | ".join(cell(v) for v in row) + " |" for row in data.itertuples(index=False, name=None)])

winner = EF_REPORTS[EF_SELECTED]["ranking_score"]["f1_mean"]
control = EF_REPORTS["blend__E35"]["ranking_score"]["f1_mean"]
best_fusion_name = next(c for c in EF_RESULTS.candidate if c not in NATIVE)
fusion_delta = 100 * (EF_REPORTS[best_fusion_name]["ranking_score"]["f1_mean"] - control)
verdict = ("Một cấu hình event fusion được chọn; mức tăng chỉ được quan sát trên development."
           if EF_SELECTED not in NATIVE else "Một control được giữ lại; thí nghiệm không buộc phải chọn event fusion.")
negative_findings = EF_RESULTS.loc[EF_RESULTS.kind.eq("event_fusion") & EF_RESULTS.delta_vs_blend_pp.lt(0), ["candidate", "mean_event_f1", "delta_vs_blend_pp"]]
version_info = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "pytorch": str(torch.__version__), "h5py": h5py.__version__, "optimizer_steps": 0,
                "new_network_inference": False, "implementation_sha256": EF_IMPLEMENTATION_SHA256}
audit_json(version_info, AUDIT_DIR / "runtime_versions.json")
report_text = f'''# Event-level rescue — báo cáo thí nghiệm

Run: `{RUN_ID}`. Study nguồn: `{STUDY_DIR}`.
Đã chạy: 3 control + 6 policy chốt trước; không optimizer, không thay trọng số/scaler/biên anchor.
Protocol được ghi trước khi chấm fusion, nhưng giả thuyết xuất phát từ audit validation đã xem — **không phải blind preregistration**.

## Kết luận tự động

Selected: **{EF_SELECTED}**, mean event F1 **{winner:.8f}**; delta so với blend E35: **{100*(winner-control):+.5f} pp**.
Best fusion riêng: `{best_fusion_name}`, delta vs blend **{fusion_delta:+.5f} pp**.
{verdict}
Không kết luận tăng khả năng tổng quát hóa, không tuyên bố đạt điểm test. Không tune thêm ngưỡng trong notebook này.

## Tất cả kết quả (không giấu kết quả âm)

{ef_md_table(EF_RESULTS[["rank", "candidate", "mean_event_f1", "delta_vs_blend_pp", "f1@0.5", "tp@0.3", "fp@0.3", "fn@0.3", "fa_per_hour@0.3"]])}

### Fusion kém hơn blend tham chiếu

{ef_md_table(negative_findings)}

### Đề xuất được thêm: kết quả matching chính thức @.3

{ef_md_table(EF_ADDED_COUNTS.loc[EF_ADDED_COUNTS.tiou.eq(.3)])}

### Recall tất cả kiểu té — control và cấu hình được chọn

{ef_md_table(EF_RECALL.loc[EF_RECALL.candidate.isin(NATIVE + [EF_SELECTED]) & EF_RECALL.tiou.isin([.3, .5])])}

## Diễn giải đúng

- Score fusion là **thứ tự ưu tiên**, không phải xác suất được hiệu chỉnh. Anchor giữ thứ tự score cũ và đứng trước context.
- PASS kiểm tra cùng GT vẫn được match bởi đúng interval anchor tại .1/.3/.5/.7. Không có boundary refinement; sai số biên trên các TP anchor giữ lại không đổi.
- Có thêm TP chưa chắc F1 tăng: vẫn có thể thêm nhiều FP. Phương pháp không xóa FP anchor và từ chối context chồng anchor, kể cả khi context có biên tốt hơn.
- Gate `single_strong`: ít nhất một context member ≥.8 trong ≥20% proposal. `dual_moderate`: mỗi member ≥.35 trong ≥20%, không yêu cầu đồng thời.
- Tất cả gate tính trong **proposal dự đoán**, không dùng GT/loại té/ignore/source boundary. GT chỉ dùng chấm và phân tích sau khi sinh prediction.
- Rejected proposal có `status_in_full_ungated_policy` là kết quả chính thức của **toàn bộ** policy không gate, không phải oracle từng proposal riêng.
- Hình là xác suất model thật ở lần chạy người dùng, không phải CIR/SNR. Hình chọn có chủ đích; xem bảng toàn bộ để kết luận.

## Giới hạn / điều kiện báo cáo

Development đã dùng chọn model, decoder, ensemble nhiều lần; 67 GT ở release hiện tại là mẫu nhỏ. Không có holdout mới.
Leave-one-stream-out là phân tích độ nhạy của cấu hình cố định, **không phải cross-validation độc lập**.
Streams là chuỗi ghép; không suy diễn kết quả này thành hiệu quả triển khai thực địa. Mô hình dùng ngữ cảnh tương lai, không phải detector causal online.
Không gọi start offset là latency online. Không dùng source LIARA hoặc dữ liệu ngoài; giữ split và ignore-flagged của BTC.

## Bằng chứng có thể truy vết

- `protocol_before_fusion_evaluation.json`: giả thuyết, plan, metric, quy tắc.
- `provenance.json`, `member_audit.csv`, `runtime_versions.json`: dữ liệu/evaluator/hash model, phiên bản.
- `all_9_candidates.csv`, `*_report.json`, `*.csv`: toàn bộ điểm và prediction.
- `every_context_proposal_decision.csv`, `proposal_outcomes_and_ungated_counterfactual.csv`: chấp nhận/loại và lý do từng proposal.
- `all_gt_matches.csv`, `all_gt_transitions.csv`, `transition_counts.csv`: GT cứu/mất/giữ, toàn bộ loại té.
- `matched_boundaries.csv`, `all_prediction_statuses.csv`, `per_stream_metrics.csv`, `recall_all_fall_types.csv`: phân tích đầy đủ.
- `leave_one_stream_out_sensitivity_NOT_CV.csv`: độ nhạy khi bỏ từng stream, không chọn lại mô hình.
- `research_protocol.md`, `notebook_source.py`: ghi chú trước thí nghiệm và source archive (không phải entry point chạy độc lập).
- `selected_event_pipeline/`: bản sao sáu checkpoint + provenance gốc, rule, CSV, module, notebook replay và checksum.

## Khôi phục / bước sau

Sau ngắt runtime: mở `selected_event_pipeline/restore_cached_validation.ipynb` trên Drive để tái tạo CSV **validation đã lưu**.
Đã kiểm thử module xuất độc lập và đối chiếu prediction/score/report. **Không chạy inference lại từ H5** trong notebook này.
Đối với dữ liệu mới, `ef_apply_selected` là postprocessor nhận xác suất aligned 50 Hz; cần kết nối đầu ra từng member của bộ inference trước khi dùng test. Không nhầm replay validation với inference test.
Nếu rescue cải thiện, xác nhận ở dữ liệu độc lập khi có. Nếu gate mất ca hữu ích hoặc thêm FP, giữ kết quả âm và thiết kế bước lọc/biên với train/OOF; không fit bộ lọc lên lỗi validation này.
Không tự gửi submission; không sửa baseline hiện có.

## Hình minh họa

''' + "\n".join(f"![{name}]({name})" for name in EF_FIGURES)
(AUDIT_DIR / "REPORT.md").write_text(report_text, encoding="utf-8")
(AUDIT_DIR / "research_protocol.md").write_text(EF_RESEARCH_NOTES, encoding="utf-8")
# Re-check source artifacts at completion. Raw H5 hashes were checked at load;
# no code in this experiment writes source data.
for name, digest in manifest["sha256"].items():
    if audit_sha(audit_child(BUNDLE_DIR, name)) != digest:
        raise IOError("Source bundle changed during experiment")
for name, digest in study["source_sha256"].items():
    if audit_sha(audit_child(DATA_ROOT, name)) != digest:
        raise IOError("Metadata/evaluator changed during experiment")
audit_json({"status": "COMPLETE", "source_bundle_unchanged": True, "anchor_match_preservation_all_thresholds": True,
            "independent_cached_replay": "PASS", "raw_h5_reinference": False, "candidate_count": len(EF_REPORTS),
            "selected": EF_SELECTED, "optimizer_steps": 0}, AUDIT_DIR / "completion.json")
audit_json({"sha256": {p.relative_to(AUDIT_DIR).as_posix(): audit_sha(p) for p in sorted(AUDIT_DIR.rglob("*"))
                       if p.is_file() and p != AUDIT_DIR / "output_manifest.json"}}, AUDIT_DIR / "output_manifest.json")
print("COMPLETE | 9 candidates | source unchanged | export replay PASS | optimizer steps: 0")
print(f"Selected: {EF_SELECTED} | mean event F1={winner:.5f} | development only")
print("Báo cáo và mọi bằng chứng:", AUDIT_DIR / "REPORT.md")
print("Lần sau mở:", EF_EXPORT_DIR / "restore_cached_validation.ipynb")
