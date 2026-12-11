# Kết quả test Bài 4 · E5a của Nhi

Ngày chạy: 11/12/2026 (Asia/Ho_Chi_Minh).

**Top-1: 185/260 WAV = 71.15%; sai 75 WAV.** Top-3: 240/260 (92.31%). Top-5: 248/260 (95.38%).

## Mô hình và cách đánh giá

Nạp gói E5a đã chốt `model_e5a_vtln.joblib`, đã refit trên 20 người A–T; trộn điểm nhánh thường và nhánh VTLN với trọng số VTLN 0,5. Đặc trưng MFCC 39 chiều, GMM–HMM R3 với 2 Gaussian/trạng thái, VAD adaptive, weighted CMN 0,5 và SAT MAP (τ=0,5; K=3; 2 vòng).

Tập test gồm 5 người U, V, X, Y, Z, mỗi người đủ 52 từ (260 WAV). Notebook `test_v14.ipynb` chạy từ đầu đến cuối trong kernel mới. Mỗi WAV được dự đoán độc lập, lưu `predictions.csv` trước khi đọc nhãn để chấm. Không huấn luyện lại hay chọn tham số bằng test; kiểm tra hash mã nguồn của gói thành công và hash mô hình trước/sau lần chạy giống nhau.

Thời gian suy luận trung bình đo trong lần chạy: 23.39 ms/WAV (gồm đọc WAV và xử lý; có thể gồm chi phí khởi tạo ở WAV đầu).

## Theo người nói

| Người nói | Đúng / Tổng | Sai | Top-1 |
| --- | ---: | ---: | ---: |
| U | 37/52 | 15 | 71.15% |
| V | 49/52 | 3 | 94.23% |
| X | 27/52 | 25 | 51.92% |
| Y | 38/52 | 14 | 73.08% |
| Z | 34/52 | 18 | 65.38% |

## Các cặp nhầm nhiều nhất

| Nhãn thật | Dự đoán | Số WAV |
| --- | --- | ---: |
| 50 · O | 16 · To | 3 |
| 27 · Xong | 43 · Sáu | 2 |
| 35 · Không | 41 · Bốn | 2 |
| 01 · Chủ | 28 · Đúng | 1 |
| 02 · Về | 49 · I | 1 |
| 04 · Tải | 19 · Lại | 1 |
| 04 · Tải | 26 · Chạy | 1 |
| 04 · Tải | 39 · Hai | 1 |
| 07 · Kế | 12 · Tiếp | 1 |
| 08 · Trước | 24 · Xóa | 1 |

## Đoạn có thể đưa vào báo cáo

Trên tập kiểm thử độc lập gồm 260 bản ghi của 5 người nói chưa xuất hiện trong tập huấn luyện, mô hình E5a (VTLN score fusion, w=0,5) được huấn luyện lại trên toàn bộ 20 người nói nhận dạng đúng 185/260 bản ghi, đạt độ chính xác Top-1 71.15%. Độ chính xác Top-3 và Top-5 lần lượt là 92.31% và 95.38%. Mô hình và siêu tham số được giữ cố định trước khi chấm test. Kết quả này là phép đo trên tập test riêng; kết quả nested CV của quy trình E5a trên tập huấn luyện là 920/1.040 (88,46%).

## Tệp kết quả

- [Dự đoán chi tiết, Top-5 và đúng/sai](test_details.csv)
- [Các WAV nhận dạng sai](test_errors.csv)
- [Theo người nói](test_by_speaker.csv) · [Theo từ](test_by_word.csv)
- [Ma trận nhầm lẫn CSV](test_confusion.csv) · [PNG](test_confusion.png)
- [Chỉ số JSON](test_summary.json)
- [Notebook đã chạy](test_v14_executed.ipynb) · [Bản HTML](test_v14_executed.html)
- [Thông tin lần chạy](run_metadata.json) · [Danh sách WAV và SHA-256](test_manifest.json)

![Ma trận nhầm lẫn 52 × 52](test_confusion.png)
