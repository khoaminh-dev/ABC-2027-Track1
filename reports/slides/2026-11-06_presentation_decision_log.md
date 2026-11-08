# Nội dung trình bày tối 06/11/2026

## Quy ước

- `CHỜ DUYỆT`: đang thảo luận, chưa được xem là kết luận cuối.
- `ĐÃ DUYỆT`: người dùng đã xác nhận có thể đưa vào slide.
- Không đổi trạng thái sang `ĐÃ DUYỆT` nếu chưa có xác nhận trực tiếp.

## CHỜ DUYỆT — Khái quát baseline tốt nhất hiện tại

Baseline tốt nhất hiện tại không phải một CNN đơn lẻ. Đây là pipeline phát hiện event té ngã ngoại tuyến trên stream UWB liên tục, gồm bốn CNN–TCN cơ sở, hai CNN–TCN có nhánh context và bộ hợp nhất event có quy tắc.

1. Input mỗi cửa sổ: `[B, 3, 2, 400, 368]`.
2. Ba radar: 29171, 29444 và 30722.
3. Hai kênh tiền xử lý: EMA residual và frame difference; chuẩn hóa bằng RMS chỉ fit trên train, sau đó `asinh`.
4. Cửa sổ dài 8 giây ở 50 Hz. Mô hình nhìn 2 giây trước + 4 giây core + 2 giây sau; chỉ 4 giây core được tính loss và giữ ở inference.
5. Shared CNN mã hóa từng radar, sau đó ghép ba radar và dùng TCN để mô hình hóa diễn biến theo thời gian.
6. Bản tốt nhất dùng bốn base member và hai context member. Xác suất frame được blend 75% base và 25% context.
7. Decoder E35 tạo anchor event. Context D08 đề xuất event bổ sung; proposal chỉ được thêm khi không chồng anchor và cả hai context member cùng hỗ trợ.
8. Output cuối là các khoảng `(stream_id, t_start, t_end, score, t_alarm)` theo format cuộc thi.
9. Development mean event F1 đã quan sát khoảng 0,83204; tại tIoU 0,3 có 55 TP, 7 FP và 12 FN.
10. Đây là development score sau nhiều quyết định cấu hình, không phải test score độc lập. Pipeline dùng ngữ cảnh tương lai nên là offline/noncausal.

## ĐÃ DUYỆT — Bổ sung khối cuối và kết quả vào slide

Người dùng xác nhận: “ok cho vào slide, thêm 1 slide kết quả ta chạy ra được, cách tính theo công thức của btc”.

- Slide 15: sáu checkpoint, trung bình 4 base/2 context, blend 75/25; tỷ lệ chỉ mô tả đường xác suất chính.
- Slide 16: E35 và D08 là hai bộ quy tắc decoder; ngưỡng và thứ tự lọc/ghép đối chiếu `event_fusion_core.py` và `training04_evaluation_pipeline.py`.
- Slide 17: mỗi context member phải có ít nhất 20% frame trong proposal đạt 0.35; không yêu cầu đồng thời. Giữ biên anchor, chỉ thêm proposal không chồng lấn. Score là ranking; alarm là quy ước offline.
- Slide 18: một slide kết quả và công thức chính thức. F1@0.1/0.3/0.5 = 0.89922/0.85271/0.74419 (số làm tròn); mean chính xác lưu trong báo cáo = 0.8320413436692506. Tại tIoU 0.3: TP/FP/FN = 55/7/12.
- Nguồn kết quả: `paper/abc2027_ieee/evidence/04_event_level_fusion.json`, `paper/abc2027_ieee/evidence/01_best083204_test_submission.json`, bảng đối chiếu `reports/slides/progress_pipeline_source_2026-10-27.md`.
- Nguồn công thức: `data/src/abc2027/evaluate.py`, hàm `_match_stream`, `score_events`, `ranking_score`. Mean lấy ba ngưỡng 0.1/0.3/0.5, không lấy 0.7, không trung bình F1 của từng stream. Giữ cảnh báo development, không gọi là accuracy/test score.

