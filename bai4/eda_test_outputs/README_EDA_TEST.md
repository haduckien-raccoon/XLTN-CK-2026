# Bài 4: EDA test và giải thích kết quả

Phân tích ngày 11/12/2026 trên 1.040 train và 260 test của 25 người nói, cùng 52 từ. Các checkpoint và kết quả chính thức giữ nguyên.

- [Bản Word 4 trang để đưa vào báo cáo](BAI4_KET_QUA_VA_GIAI_THICH_TEST.docx)
- [Notebook đã chạy, bản HTML có hình nhúng](EDA_TEST_BAI4.html)
- [Báo cáo EDA đầy đủ](REPORT_EDA_TEST.md)
- [Nội dung văn bản để chèn vào báo cáo](NOI_DUNG_CHEN_BAO_CAO.md)
- [Notebook Python](../eda_test_b4.ipynb)

Số liệu nguồn theo WAV: `acoustic_files.csv`, `files_with_errors.csv`. Theo người: `speaker_summary.csv`. Theo từ: `word_summary.csv`. Có 18 hình EDA trong `figures/captions.json`, thêm 2 hình khổ nhỏ dùng trong Word.

Các đối chiếu chẩn đoán trong `diagnostics/` giữ nguyên tham số mô hình: tách hai nhánh E5a, thay VAD bằng thông số EDA cũ, trim fallback và kiểm tra gain ×4. Không dùng các kết quả này để chọn lại mô hình chính thức.

Nguồn và cách tái lập nằm ở mục cuối `REPORT_EDA_TEST.md`; mã phân tích trong `../research/eda_test_*.py`. Trong gói ZIP, cấu trúc được giữ theo thư mục `bai4/`: notebook và `research/` cùng cấp với `eda_test_outputs/`. Gói không chứa WAV, cache đặc trưng hoặc checkpoint; các liên kết audio cần dữ liệu gốc trong dự án.

Phân biệt số liệu đo với nguyên nhân chưa xác minh: SNR là chỉ báo năng lượng, VAD chưa có nhãn biên thủ công, F0 không phải giới tính, và chưa có biên bản xác nhận toàn bộ nhãn qua nghe. Chi tiết các giới hạn có trong báo cáo.
