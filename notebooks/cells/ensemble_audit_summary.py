summary_lines = ["# Audit ensemble cũ / context / blend", "", "## Kết quả chính", ""]
for candidate in NATIVE:
    r = REPORTS[candidate]
    p = r["primary"]
    summary_lines.append(f"- {candidate}: mean F1={r['ranking_score']['f1_mean']:.6f}; F1@.5={r['by_theta']['0.5']['f1']:.6f}; TP/FP/FN={p['tp']}/{p['fp']}/{p['fn']} @.3.")
for candidate in ["context__D08", "blend__E35"]:
    delta = REPORTS[candidate]["ranking_score"]["f1_mean"] - REPORTS["old__E35"]["ranking_score"]["f1_mean"]
    summary_lines.append(f"- {candidate} so với old__E35: {100 * delta:+.3f} điểm phần trăm F1.")
summary_lines += ["", "## Cách đọc kết quả", "",
    "- gt_transitions.csv: event nào được cứu/mất theo matching chính thức; có cả so cùng decoder và so operating point thực tế.",
    "- boundary_errors_common_matched_gt.csv: biên chỉ so trên cùng GT cả hai bộ đều match, tránh so hai tập TP khác nhau.",
    "- old_fp_overlap_correspondence_not_one_to_one.csv: đối chiếu hình học nhiều-đối-nhiều; không phải tracking danh tính event giữa mô hình.",
    "- no_overlap_and_no_high_inside_gt: xác suất chưa vượt high trong GT, không chứng minh radar không có tín hiệu.",
    "- no_overlap_despite_high_inside_gt: cần xem độ dài hỗ trợ/ngưỡng/biên, không tự kết luận do min-duration.",
    "- weighted_member_peak_minus_ensemble_peak và supporting_peak_spread_s chỉ gợi ý peak không đồng bộ; không chứng minh nguyên nhân vật lý.",
    "- FP không chồng evaluable không tự chứng minh nhầm ADL. RMS/train RMS không phải SNR.",
    "- Recall theo Chute là tỷ lệ phát hiện từng nhóm GT, không phải accuracy phân loại Chute.",
    "- Leave-one-stream-out chỉ kiểm tra độ nhạy trên validation đã dùng chọn mô hình; không phải cross-validation độc lập.",
    "- Đây là audit probability đã lưu, không chạy lại network. Checksum/fingerprint không thay thế kiểm chứng tín hiệu vật lý.",
    "- Không thay đổi checkpoint, decoder, train data hoặc submission. Không chọn thêm cấu hình mới trong notebook này.",
    "", "## Hình minh họa có chủ đích", ""]
for note in figure_notes:
    summary_lines += [f"### {note['case_id']} — {note['selection']}", "", note["note"], "", f"![{note['case_id']}]({note['file']})", ""]
summary_lines += ["## Hướng kiểm tra tiếp theo (chưa triển khai)", "",
    "1. Các ca context cứu nhưng blend mất: đối chiếu model disagreement/peak dilution với decoder trước khi đề xuất fusion khác.",
    "2. Các ca có prediction nhưng tIoU thấp: kiểm tra cùng GT, hình dạng xác suất và sai lệch biên; chưa giả định chỉ cần tăng/giảm duration.",
    "3. Các ca mọi member đều thấp: xem tín hiệu nhiều radar và khác biệt miền; không dùng nhãn validation để bổ sung train.",
    "4. Giữ cả operating point ít báo động giả và operating point recall cao; đánh giá bằng tiêu chí BTC, không gán ý nghĩa an toàn lâm sàng.",
    "", "Tất cả số liệu là development, không phải test độc lập."]
(AUDIT_DIR / "README.md").write_text("\n".join(summary_lines), encoding="utf-8")
audit_json(figure_notes, AUDIT_DIR / "figure_notes.json")
audit_json({"files": {p.name: {"bytes": p.stat().st_size, "sha256": audit_sha(p)} for p in sorted(AUDIT_DIR.iterdir()) if p.is_file() and p.name != "artifact_manifest.json"},
            "source_study": str(STUDY_DIR), "source_bundle_unchanged": all(audit_sha(audit_child(BUNDLE_DIR, name)) == digest for name, digest in manifest["sha256"].items()),
            "optimizer_steps": 0, "new_decoder_search": False}, AUDIT_DIR / "artifact_manifest.json")
print("Audit hoàn tất. Xem README.md, các bảng CSV và hình riêng tại:", AUDIT_DIR)
print("Nguồn/checkpoints/notebook train không bị ghi đè; không tạo submission mới để nộp.")
