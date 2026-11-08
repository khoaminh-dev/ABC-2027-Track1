chute04_row = ERROR_BY_TYPE.loc[ERROR_BY_TYPE.fall_type.eq("Chute04")]
chute04_recall = float(chute04_row.recall_at_03.iloc[0]) if not chute04_row.empty else np.nan
no_overlap_low = int((gt03.reason == "no_overlap_low_probability").sum())
boundary_low = int((gt03.reason == "prediction_overlap_low_tiou").sum())
lost_05 = int(gt03.boundary_failure_03_to_05.sum())
fp_total = int((PRED_AUDIT_03.status == "FP").sum())

EXPERIMENTS = pd.DataFrame([
    {
        "priority": 1,
        "experiment": "Boundary-aware auxiliary head",
        "evidence": f"{lost_05} GT là TP@0.3 nhưng mất tại 0.5; {boundary_low} FN có prediction chồng nhưng tIoU thấp.",
        "protocol": "Train-only onset/offset or center-duration targets; giữ evaluator và split; so paired seeds.",
        "success_measure": "F1@0.5 tăng mà F1@0.1 và FP/h không giảm đáng kể.",
    },
    {
        "priority": 2,
        "experiment": "Hard-negative mining chỉ từ train",
        "evidence": f"Còn {fp_total} FP@0.3; bảng false_alarm_actions chỉ ra nhóm segment cần kiểm tra.",
        "protocol": "Mine prediction trên train/OOF, loại mọi vùng evaluable và ignored ±2 s; không dùng val để lấy mẫu.",
        "success_measure": "FP/h giảm với recall@0.3 không giảm quá ngưỡng đã định trước.",
    },
    {
        "priority": 3,
        "experiment": "Radar ablation và reliability gating",
        "evidence": "Radar dominant/weak thay đổi theo event và loại té; correlation không đồng nhất.",
        "protocol": "Train lại cùng recipe với từng radar bị bỏ/mask; thêm gating chỉ nếu ablation OOF chứng minh bổ sung.",
        "success_measure": "Cải thiện ổn định qua seed và held-stream, không chỉ development gộp.",
    },
    {
        "priority": 4,
        "experiment": "Representation đa tỉ lệ cho FN xác suất thấp",
        "evidence": f"{no_overlap_low} GT không có overlap và xác suất thấp; Chute04 recall@0.3={chute04_recall:.4f}.",
        "protocol": "Thử temporal/range multi-scale hoặc contrastive pretraining trên train; không thay decoder trong vòng đầu.",
        "success_measure": "Giảm FN low-probability theo loại té, paired với baseline cùng decoder.",
    },
    {
        "priority": 5,
        "experiment": "Đánh giá chọn cấu hình ít thiên lệch",
        "evidence": "Development đã được dùng nhiều lần để chọn checkpoint, decoder và fusion.",
        "protocol": "Nested held-stream hoặc OOF trên train; khóa recipe trước khi xem development/test.",
        "success_measure": "Thứ hạng phương pháp ổn định ngoài stream dùng để chọn cấu hình.",
    },
])
EXPERIMENTS.to_csv(AUDIT_DIR / "evidence_based_experiments.csv", index=False)

report_lines = [
    "# Phân tích input và lỗi của baseline tốt nhất", "",
    f"- Notebook nguồn: `{TRAINING_NOTEBOOK}`.",
    f"- Run nguồn: `{SOURCE_RUN}`.",
    f"- Development mean event F1: **{BEST_SCORE:.8f}**.",
    f"- TP/FP/FN @ tIoU 0.3: **{FINAL_REPORT['by_theta']['0.3']['tp']}/{FINAL_REPORT['by_theta']['0.3']['fp']}/{FINAL_REPORT['by_theta']['0.3']['fn']}**.",
    "- Audit không train, không tune threshold và không thay prediction.", "",
    "## 1. Input", "",
    "Tensor `[B,3,2,400,368]`: 3 radar, 2 kênh EMA residual/frame difference, 400 frame = 8 s, 368 thành phần I/Q.",
    "Model tạo 400 logits; chỉ frame 100:300 tương ứng core 4 s được tính loss và giữ ở inference.", "",
    "## 2. Pattern tín hiệu", "",
    "Xem `pattern_summary_by_status_radar.csv` và `02_patterns_pre_during_post.png`.",
    "Tỷ lệ trong/pre và post/pre là mô tả định lượng; không tự chứng minh quan hệ nhân quả.", "",
    "## 3. Ba radar", "",
    "Xem `radar_by_fall_type.csv`, `radar_pair_correlation_summary.csv` và `03_radar_complementarity.png`.",
    "Radar energy/dominance là proxy tín hiệu. Kết luận đóng góp model cần ablation train/OOF.", "",
    "## 4. Kiến trúc", "",
    "CNN shared giữ trục time 400, nén trục signal 368→92→23→12→4; concat thành 384×400; TCN width 96; head 400 logits.",
    "Ensemble có 4 base model và 2 context model, tổng 2,003,408 tham số.", "",
    "## 5. Lỗi", "",
    f"FN low-probability không overlap: **{no_overlap_low}**; FN overlap nhưng tIoU thấp: **{boundary_low}**; TP@0.3 mất tại 0.5: **{lost_05}**; FP@0.3: **{fp_total}**.",
    f"Recall Chute04 @0.3: **{chute04_recall:.4f}**.",
    "Mỗi case plot tách bằng chứng (GT/prediction/probability/tIoU/radar activation) khỏi giả thuyết chưa kiểm chứng.", "",
    "## 6. Thí nghiệm có căn cứ", "",
]
for row in EXPERIMENTS.sort_values("priority").itertuples(index=False):
    report_lines.extend([
        f"### {row.priority}. {row.experiment}", "",
        f"- Bằng chứng: {row.evidence}",
        f"- Protocol: {row.protocol}",
        f"- Tiêu chí: {row.success_measure}", "",
    ])
report_lines.extend([
    "## Giới hạn", "",
    "Validation là development đã được dùng nhiều lần, không phải test độc lập. Metadata composition chỉ dùng audit.",
    "Các tương quan mô tả không chứng minh cơ chế vật lý hoặc causal importance của radar.",
])
(AUDIT_DIR / "REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

hashes = {}
for path in sorted(AUDIT_DIR.rglob("*")):
    if path.is_file() and path.name not in {"artifact_manifest.json", "completion.json"}:
        hashes[str(path.relative_to(AUDIT_DIR))] = {"bytes": path.stat().st_size, "sha256": a83_sha(path)}
a83_json({"sha256": hashes}, AUDIT_DIR / "artifact_manifest.json")
a83_json({
    "status": "COMPLETE",
    "source_training_notebook": TRAINING_NOTEBOOK,
    "source_run": str(SOURCE_RUN),
    "development_mean_event_f1": BEST_SCORE,
    "optimizer_steps": 0,
    "new_model_selection": False,
    "report": str(AUDIT_DIR / "REPORT.md"),
}, AUDIT_DIR / "completion.json")

print("=== TỔNG KẾT ĐIỂM YẾU VÀ THÍ NGHIỆM TIẾP THEO ===")
display(EXPERIMENTS)
print("COMPLETE | optimizer steps: 0 | không sửa baseline, không tune trên validation")
print("Report:", AUDIT_DIR / "REPORT.md")
print("Case figures:", AUDIT_DIR / "cases")
print("Manifest:", AUDIT_DIR / "artifact_manifest.json")
