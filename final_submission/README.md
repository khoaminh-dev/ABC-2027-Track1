# Paper 165: bộ nộp bản sửa (Major Revision), IABC2027

Bài: *Context-Augmented Temporal Ensembles with Anchor-Preserving Event Fusion for Continuous UWB Fall Localization*
(challenge track, template IJABC, ẩn danh).

**Hạn nộp: 14/12/2026, 09:00 giờ Đông Dương (ICT).**
Nộp trên CMT tại `https://cmt3.research.microsoft.com/IABC2027/Submission/Index`, bài 165, nút **Post Author Feedback**.

Mọi file trong thư mục này đã được kiểm tra ẩn danh: không có tên, email hay đường dẫn máy, và metadata PDF để trống.

---

## 1. `1_CMT_upload/`: tải lên form Post Author Feedback

| File | Là gì | Nộp ở đâu |
|---|---|---|
| `165_revised_manuscript_with_responses.pdf` (27 trang) | Trang 1–19 là bài đã sửa, mọi phần thêm hoặc sửa tô **đỏ**, phần bị xoá không hiển thị. Từ trang 20 là thư trả lời từng ý của 4 reviewer (R1.1–R4.6). | Ô upload file **thứ nhất** của Post Author Feedback. Đây là file bắt buộc: form yêu cầu phần sửa tô đỏ và câu trả lời đặt cuối bản thảo. |
| `165_revision_supplement.pdf` (9 trang) | Phụ lục bản sửa S1–S18: bảng theo từng stream, bảng Chute04, replication A10. | Ô upload file **thứ hai** của Post Author Feedback (form cho tối đa 2 PDF, mỗi file ≤ 20 MB). |
| `Q5_ABC_papers_answer.txt` | Câu trả lời cho câu hỏi Q5 (bài có trích dẫn bài ABC/IJABC không): 6 bài, ứng với tài liệu tham khảo [10], [23], [28], [29], [33], [34]. | **Dán** nội dung vào ô trả lời Q5 trong form. |

### Gợi ý trả lời các câu trong form
- **Q1/Q2 (ẩn danh, kể cả tên file):** Yes. Tên file không chứa tên tác giả.
- **Q3/Q9 (phần sửa tô đỏ):** Yes. Xem file thứ nhất, trang 1–19.
- **Q4 (câu trả lời đặt cuối bản thảo):** Yes. Xem file thứ nhất, từ trang 20.
- **Q5:** dán nội dung `Q5_ABC_papers_answer.txt`.
- **Q6:** LaTeX.
- **Q7 (checklist trình bày):** đã làm đủ.
  - Tiêu đề mục phản ánh đúng nội dung.
  - Viết tắt được định nghĩa ở lần đầu xuất hiện.
  - Mỗi câu không quá 3 dòng.
  - Chú thích hình và bảng cụ thể.
  - Giá trị chính in đậm (Bảng 1).
  - Chữ trong hình ≥ 8 pt.
  - Chọn "No Data Summary Needed".
- **Q8 (waiver):** tác giả tự quyết. Nếu không chắc có cần xin miễn hay không thì hỏi Track Chair.
- **Q10 (template):** IJABC.

---

## 2. `2_code_supplement/`: mã nguồn (gói code ẩn danh)

| File | Là gì |
|---|---|
| `ABC2027_Supplementary_review165.zip` (17 MB) | Gói code ẩn danh mà bài báo nhắc tới ("all code, the six frozen checkpoints, preprocessing statistics and decoder settings"). Gồm `run.py`, `train.py`, 6 checkpoint, code ablation, `MANIFEST.sha256` và `verify_package.py` để tự kiểm tra tính toàn vẹn. |
| `ABC2027_Supplementary_review165.zip.sha256` | Mã SHA-256 của file zip, dùng để đối chiếu. |

**Nộp ở đâu.** Ở lần nộp đầu, ô code bị nộp nhầm file nguồn LaTeX; gói này để thay vào chỗ đó.
- Form Post Author Feedback **chỉ nhận PDF**, nên không nộp gói này ở đó.
- Vào trang Submission của bài 165 trên CMT, tìm mục **Supplementary Material** (hoặc "Edit / Upload Supplementary Material"). Nếu còn mở, xoá file LaTeX cũ và tải gói zip này lên.
- Nếu mục đó đã khoá, gửi thư cho Track Chair qua nút **Email Chair** trên CMT. Nói rằng đã nộp nhầm file nguồn LaTeX thay cho gói code, và xin mở lại ô tải lên hoặc cho gửi file thay thế. Không ghi tên tác giả.
- Kiểm tra gói: giải nén rồi chạy `python verify_package.py`.

---

## 3. `3_latex_source/`: mã nguồn LaTeX (để lưu, sửa tiếp hoặc đưa lên Overleaf)

| File | Là gì |
|---|---|
| `P165_revision_latex_source.zip` | Nguồn LaTeX đầy đủ, tự biên dịch được, gồm `main.tex` (bài), `response_letter.tex` (thư trả lời), `format.tex`, `references.bib`, `main.bbl` và `figures/` (PDF cùng nguồn TikZ của Hình 1–2). Đã thử biên dịch từ zip: ra đúng 19 trang, giống hệt `4_pdfs/P165_revised_manuscript_clean.pdf`. |
| `main_marked_red.tex` | Nguồn của bản tô đỏ, sinh tự động bằng `python scripts/review165/make_red.py`. Đặt cạnh các file trong zip trên rồi biên dịch là ra bản đỏ. |

Đây là file để lưu trữ, **không cần nộp lên CMT**.

Biên dịch: `pdflatex main` → `bibtex main` → `pdflatex main` → `pdflatex main`. Thư trả lời biên dịch giống vậy với `response_letter`.

---

## 4. `4_pdfs/`: các PDF để xem (không bắt buộc nộp)

| File | Là gì |
|---|---|
| `P165_revised_manuscript_clean.pdf` | Bài đã sửa, bản sạch không tô màu: 19 trang, thân bài 15 trang, References từ trang 16. |
| `P165_revised_manuscript_red.pdf` | Bài đã sửa, tô đỏ phần thay đổi. Đây là phần đầu của file nộp CMT thứ nhất. |
| `P165_response_letter.pdf` | Thư trả lời reviewer, tách riêng. |
| `P165_revision_supplement.pdf` | Phụ lục S1–S18, giống file nộp CMT thứ hai. |
| `P165_submitted_version_Nov2026.pdf` | Bản đã nộp ban đầu (tháng 11/2026), để đối chiếu. |
| `P165_latexdiff_old_vs_new.pdf` | Bản so sánh latexdiff giữa bản cũ và bản mới: chữ thêm màu xanh, chữ xoá màu đỏ gạch. Chỉ dùng để tự xem lại, **không nộp**. |

---

## Tạo lại toàn bộ (nếu sửa `main.tex`)
```
python scripts/review165/make_red.py
```
Lệnh này tạo lại bản tô đỏ và hai file trong `output/submit_cmt/`. Nó tự kiểm tra rằng bản đỏ có cùng chữ và cùng chỗ ngắt trang với bản sạch, và rằng file đã ẩn danh. Nếu có kiểm tra nào trượt, nó không ghi file ra.
