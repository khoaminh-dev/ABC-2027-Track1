# Paper 165 — WP-A: kết quả phân tích hậu kiểm

Mọi số lấy từ xác suất 6 member đã lưu và evaluator chính thức (`00_verify.py` tái lập đúng Bảng 1 và 3).
Mỗi mục có `A*.py` → `A*.json` (sha256 đầu vào) → `A*.tex` (bảng dùng `\input` được).

## Tóm tắt một dòng

Mức tăng của hệ cuối là **có thật trên tập dev nhưng không phân giải được thống kê**, và **gần như bị
triệt tiêu khi hiệu chỉnh độ lạc quan của bước chọn** (0,832 → 0,812–0,819, ngang Base 0,818). Một baseline
fusion thông thường (union + temporal NMS, tinh chỉnh 48 cấu hình) đạt ngang hoặc hơn. Bài phải định vị
anchor-preserving fusion như một *quy tắc có tính chất đảm bảo* (giữ biên/thứ tự anchor, kiểm soát FP),
không phải như phương pháp cho điểm cao nhất.

## A1. CI và kiểm định paired (`A1_paired_ci.*`)

| Δ mean F1 (pp) | khối 60 s | khối 120 s | khối 300 s | theo event | P(Δ≤0), 120 s |
|---|---|---|---|---|---|
| Final − Base | +1,43 [−2,83; +5,90] | [−3,02; +6,51] | [−3,74; +6,44] | [−3,15; +6,24] | 0,28 |
| Final − Blend | +0,82 [−2,25; +4,37] | [−2,39; +5,17] | [−2,29; +4,16] | [−2,40; +4,58] | 0,35 |
| Final − rescue không gate | +2,19 [−2,29; +6,94] | [−2,27; +6,97] | [−2,60; +6,57] | [−3,01; +6,86] | 0,18 |
| Blend − Base | +0,61 [−2,89; +4,01] | [−2,84; +3,85] | [−2,94; +4,47] | [−2,74; +3,80] | 0,37 |

- Mọi CI chứa 0, **không nhạy với kích thước khối** hay đơn vị resample.
- McNemar chính xác (ngã khác nhau, tIoU 0,3): Final vs Base 3 vs 1 (p = 0,63); Final vs Blend 3 vs 0 (p = 0,25);
  cổng dual vs không gate: không gate được thêm 5 ngã mà dual mất (p = 0,06), đổi lại dual bớt 10 FP.
- FA/h (CI khối 120 s): Blend 1,95 [0,48; 3,95] → Final 3,42 [0,97; 6,43]; rescue không gate 8,30.
- F1@0.5: Final 0,744 so với Base 0,750 và Blend 0,748 → không tăng ở tIoU 0,5 (R4).

## A2. Theo stream (`A2_per_stream.*`)

Final tốt nhất ở val_03/val_04 (chỉ 5 và 4 ngã), kém Base ở val_01 (0,907 so với 0,963), hơn Base ở val_00
(0,786 so với 0,702). Không hệ nào thắng đều trên 5 stream → biến thiên giữa stream lớn hơn mức tăng (R2).

## A3. Hiệu chỉnh độ lạc quan của bước chọn (`A3_selection_adjusted.*`)

| Tập ứng viên | n | Biểu kiến | Lạc quan | Đã hiệu chỉnh |
|---|---|---|---|---|
| 6 policy fusion | 6 | 0,832 | 0,013 | **0,819** |
| + 3 hệ đối chứng | 9 | 0,832 | 0,020 | **0,812** |
| + lưới gate 96 ô | 105 | 0,833 | 0,020 | **0,814** |

→ Sau khi trừ độ lạc quan, hệ cuối ngang Base (0,818). Đây là con số nên đưa vào bài để trả lời R1/R2/R4.
Lưu ý: chỉ hiệu chỉnh bước fusion, không hiệu chỉnh bước chọn decoder/checkpoint (nên con số thật còn thấp hơn).

## A4. Epoch (`A4_epoch_curves.*`)

Seed 2027: context hơn control ở cả ba cách tóm tắt (+6,3 / +6,9 / +4,2 pp), thắng 20/20 epoch.
Seed 3407: +2,1 / +2,3 / −0,3 pp, thắng 15/20. Lợi ích context không do chọn epoch may mắn, nhưng yếu ở seed 3407.
FA/h trung bình epoch 11–30 thấp hơn với context ở cả hai seed (8,6 so với 11,0; 6,6 so với 8,7).

## A5. So với fusion thông thường (`A5_fusion_baselines.*`)

Cùng 6 member, mỗi phương pháp tinh chỉnh 48 cấu hình; "đã hiệu chỉnh" = chọn lại trong bootstrap.

| Phương pháp | Tốt nhất | Đã hiệu chỉnh | F1@0.5 | FA/h |
|---|---|---|---|---|
| Trung bình 6 + decoder | 0,824 | 0,812 | 0,732 | 1,95 |
| Blend + làm mượt | 0,821 | 0,809 | 0,727 | 1,46 |
| **Union + temporal NMS** | **0,848** | **0,835** | 0,760 | 2,93 |
| Temporal WBF | 0,840 | 0,824 | 0,780 | 1,95 |
| Max fusion | 0,766 | 0,761 | 0,608 | 10,74 |
| Anchor-preserving dual (đã nộp) | 0,832 | 0,832 | 0,744 | 3,42 |

**Phát hiện quan trọng, bất lợi cho bài:** union + NMS sau tinh chỉnh vượt hệ đã nộp (+1,6 pp, CI [−2,2; +5,5]),
WBF có F1@0.5 cao nhất. Không khác biệt nào có ý nghĩa thống kê, nhưng không thể viết "anchor-preserving tốt hơn
fusion thông thường". Điểm phân biệt thật: anchor-preserving giữ nguyên toàn bộ 68 anchor (biên và thứ tự), không có
cấu hình nào làm mất anchor; smoothing/WBF/max thay đổi hoặc làm mất anchor. Bài nên trình bày nó như một ràng buộc có
tính chất đảm bảo (P1–P3) với chi phí điều chỉnh tối thiểu (1 cấu hình so với 48), và báo cáo thẳng bảng này.

## A6. Look-ahead và runtime (`A6_lookahead.*`, `A6_runtime_cpu.*`)

- Look-ahead thuật toán (lan truyền xung qua checkpoint): descriptor 3,98 s; mạng base 1,28 s; mạng context tổng 5,34 s;
  cửa sổ triển khai 400 frame → 9,34 s cho frame lõi đầu.
- Nếu chạy trực tuyến: cảnh báo anchor sau khởi đầu ngã trung vị 5,39 s; quyết định proposal 7,60 s; interval chốt 5,94 s
  sau khi ngã kết thúc. → Hệ là offline; bản nhân quả cần thiết kế lại (trả lời R2, R4).
- Runtime CPU (6 luồng, máy đang chia sẻ): 83 s cho mỗi giờ radar, 6 mạng chiếm 79%; RTX 3050 ≈ 39 s/giờ.

## A7. Độ nhạy ngưỡng gate (`A7_gate_grid.*`)

Lưới τ_m 0,25–0,50 × ρ 0,05–0,40: mean F1 nằm trong 0,815–0,833, phần lớn lưới là 0,826 hoặc 0,832. Điểm đã nộp
(0,35; 0,20) nằm trên **vùng phẳng**, không phải đỉnh nhọn; ρ ≥ 0,20 cho 0,832 với hầu hết τ_m. → Bằng chứng ít overfit
ngưỡng gate (R1, R4).

## A8. Shortcut / điểm nối (`A8_shortcut_joins.*`, `A8_occlusion_cpu.*`)

- FP gần điểm nối ADL–ADL và ADL–fall **không vượt kỳ vọng ngẫu nhiên** (Final: 1 so với 1,5 kỳ vọng; 0 so với 0,7).
- Kích hoạt khung (p_B ≥ 0,3): ADL xa điểm nối 0,07%, Autre 0,61%, Empty 0%, bản ghi ngã cách > 3 s 0,72%, trong ngã 48%.
- Che descriptor lúc suy luận (2 mạng context đóng băng): bỏ profile U → context 0,819 → 0,765, final 0,832 → 0,802;
  bỏ energy/motion → context 0,513. Mô hình dùng U nhưng phụ thuộc chủ yếu vào energy/motion; kích hoạt trên Autre/Empty
  không tăng khi che U. Chỉ là bằng chứng phụ; ablation train lại (ctx_noU) đang chạy trên Colab.

## A9. Proposal đúng bị cổng loại (`A9_rejected_proposals.*`)

5 proposal trùng ngã evaluable (tIoU 0,33–0,87): 4 Chute04 và 1 Chute03. Cả 5 chỉ được **một** context member hỗ trợ
(member kia ≤ 1,2% frame ≥ 0,35, p_max ≤ 0,55). 12 proposal bị loại còn lại có cùng kiểu bất đồng → không chỉnh ngưỡng
để giữ riêng Chute04 được; hướng xử lý là thêm/đa dạng context member.

## Hệ quả cho bài

1. Abstract/Conclusion: báo cáo 0,832 kèm CI và con số đã hiệu chỉnh (≈ 0,81–0,82); nói rõ không phân giải được thống kê.
2. Thêm bảng A5 và nói thẳng union+NMS đạt ngang/hơn; định vị đóng góp là ràng buộc có đảm bảo + kiểm soát FA/h.
3. Dùng A7 (vùng phẳng), A8 (shortcut âm tính), A6 (look-ahead) cho R1/R2/R4.

## A10. Replication with retrained context members

Frozen base members, decoders, blend weights and gate; context members replaced by each of the 10 pairs of the five retrained context networks (never used for selection). Dual-support gate vs ungated rescue: +1.78 pp, better in 9/10 pairs. Final vs blend: -0.43 pp, better in 4/10 pairs (range -2.23 to +1.65). The submitted row reproduces the paper (0.819 / 0.824 / 0.810 / 0.832).
