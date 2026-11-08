# Checklist trước khi nộp bài ABC2027 / IEEE

Ngày kiểm tra nguồn: **03/11/2026**. Đây là bản thảo tiếng Anh theo `IEEEtran[conference]`, chưa phải xác nhận đủ điều kiện xuất bản IEEE.

## 1. Cần BTC xác nhận tuyến xuất bản

- Trang [UWB track — Registration](https://sites.google.com/view/abc2027-uwbfalltrack-challenge/registration) yêu cầu bài tiếng Anh **8–12 trang gồm tài liệu tham khảo**, mặc định IJABC/J-STAGE, có người trình bày. Nội dung cần phương pháp, dữ liệu, đánh giá, kết quả, hạn chế và kết luận.
- Trang [ABC2027 chính](https://autocare.ai/abc2027) ghi tuyến regular IEEE **4–10 trang, còn phụ thuộc phê duyệt**, đồng thời yêu cầu ẩn danh khi review. Điều này **chưa xác nhận UWB challenge được nộp theo tuyến IEEE**.
- Hỏi BTC bằng văn bản: “UWB challenge paper của nhóm có thể đi tuyến IEEE không; chọn track nào trên CMT; dùng template, giới hạn trang và deadline nào?”
- Link CMT từ trang challenge: <https://cmt3.research.microsoft.com/IABC2027/Submission/Index>. Kiểm tra đúng form bài báo, không nhầm form đăng ký đội hoặc nộp kết quả.

## 2. Thông tin nhóm cần bổ sung

- Tên đội; danh sách tác giả đúng thứ tự; trường/đơn vị/quốc gia; email liên hệ; ORCID nếu portal yêu cầu.
- Bản review đang ẩn danh. Không thêm tên/affiliation vào PDF nếu BTC vẫn yêu cầu double-blind; portal có thể thu tác giả riêng.
- Xác nhận đóng góp thực tế và sự đồng ý của mọi tác giả. Không khai công cụ AI làm tác giả.
- Bổ sung tài trợ/xung đột lợi ích nếu có; không tự tạo số grant.

## 3. Tài liệu bắt buộc còn cần hỏi BTC

Trang track nhắc bài dataset, “LOPDO evaluation” và challenge summary. Chưa xác định “LOPDO” có đúng cho UWB hay là nội dung sót từ track khác; **không thêm một citation không liên quan**. Nhờ BTC cung cấp chính xác DOI/BibTeX của ba tài liệu bắt buộc và bản challenge summary. Hiện manuscript có tài liệu UWB đã xác minh và README chính thức, nhưng chưa thể tuyên bố đủ mọi citation BTC yêu cầu.

## 4. Nội dung và kết quả phải giữ đúng

- `0.8320413436692506` là **development mean event F1** tại tIoU 0.1/0.3/0.5, sau nhiều bước chọn cấu hình. Không gọi là accuracy 83.2%, test score hay SOTA.
- Không có điểm test chính thức/ranking. 70 dòng dự đoán test chỉ là số event xuất ra. Khi BTC trả điểm, cập nhật riêng bảng test và ngày chấm; không thay nhãn development thành test.
- `t_alarm=t_start` là quy ước xuất offline, không đo latency. Xác nhận BTC chấp nhận quy ước này nếu cần xét tiêu chí cảnh báo.
- Dùng ngữ cảnh tương lai là noncausal; README v1.1 cho phép xử lý toàn stream. Không tuyên bố chạy online/real-time.
- Không dùng nhãn val/test để train hoặc fit scaler. Val đã dùng cho model/decoder selection, phải giữ phần giới hạn này.
- Kiểm tra đạo đức dữ liệu: đây là phân tích thứ cấp; chưa xác minh số IRB, đồng thuận người tham gia và điều kiện tái sử dụng của bộ ghi gốc. Nhờ BTC/tài liệu dataset cung cấp thông tin rồi bổ sung khai báo phù hợp. Không tự viết “đã được ethics approved” hoặc “exempt”.

## 5. IEEE và kiểm tra bản nộp

- Dùng [template IEEE conference chính thức](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/); giữ cỡ chữ, lề và hai cột, không thu nhỏ để ép trang.
- Khai báo hỗ trợ AI trong acknowledgment, nêu hệ thống và phạm vi. Bản thảo đã có disclosure; nhóm phải đọc và chịu trách nhiệm trước khi nộp. [Chính sách IEEE](https://magazines.ieeeauthorcenter.ieee.org/get-started-with-ieee-magazines/publishing-ethics/guidelines-policies/submission-and-peer-review-policies/).
- Không nộp đồng thời cùng bài ở hai nơi mà trái quy định; hỏi rõ khi lựa chọn IEEE/IJABC.
- Sau khi có acceptance/camera-ready: làm copyright form, registration/presentation và PDF eXpress nếu BTC yêu cầu. Chưa có conference ID/PDF eXpress ID được xác minh; không tự chèn mã, ISBN hay copyright strip.
- Kiểm tra lại trang CFP ngay trước nộp vì thông báo có thể đổi. Bản PDF được biên dịch không đồng nghĩa đã qua IEEE PDF eXpress, đã được BTC nhận, hoặc sẽ được index IEEE Xplore.

## 6. Tệp nào dùng làm gì

- `main.tex`, `references.bib`, `figures/*.pdf`, `tables/*.tex`: nguồn biên dịch/Overleaf.
- `main.pdf`: bản thảo review tiếng Anh đã dàn trang.
- `evidence/`: dữ liệu kiểm chứng cục bộ lấy từ notebook; không mặc định gửi cùng bài.
- ZIP source chỉ đóng gói nguồn cần compile và tài liệu hướng dẫn, **không có dữ liệu radar thô, notebook output đầy đủ, checkpoint hay Drive credentials**.
- Không công khai data/code riêng của challenge khi chưa được phép. Skill/tool chỉ tạo tệp cục bộ; **chưa upload paper hoặc submission cho BTC**.

## Email gợi ý gửi BTC

> Dear Organizers, our UWB fall-localization team is preparing an English paper and would like to use the IEEE proceedings route. Could you confirm whether UWB challenge papers are eligible for this route, the correct CMT track, template, page limit, and deadline? Could you also provide the exact mandatory dataset/evaluation/challenge-summary references and clarify the “LOPDO evaluation” citation on the track page? Our pipeline is offline as permitted by README v1.1; please confirm the intended t_alarm convention for noncausal submissions. Thank you.
