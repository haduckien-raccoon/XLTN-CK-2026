# Bài 4 · E5a với VTLN luôn bật

E5a luôn bật VTLN · gói refit dùng w=0.5

E4 giữ nguyên cấu hình đã chọn trong inner của lần chạy v1. Mỗi fold chấm lại E0-V10 và E4, chọn trọng số E5a bằng Top-1 qua bốn inner fold. Các ứng viên E5a là 0,20, 0,35 và 0,50. Khi hòa, chọn trọng số nhỏ nhất.

## Kết quả nested CV theo người nói

| Bước | Top-1 | Accuracy | F0 cao | F0 trầm | Top-3 | Top-5 | ms/WAV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0-V10 | 906/1040 | 87.12% | 516/520 | 390/520 | 95.67% | 97.12% | 11.88 |
| E4 | 915/1040 | 87.98% | 516/520 | 399/520 | 96.35% | 97.79% | 40.33 |
| E5a VTLN | 920/1040 | 88.46% | 516/520 | 404/520 | 96.54% | 97.60% | 69.37 |

So với E0-V10, E5a chênh +14 WAV (McNemar p = 0.02882). So với E4, E5a sửa đúng 14 và làm sai thêm 9 WAV, chênh +5 WAV (McNemar p = 0.40487).

| Fold | Trọng số VTLN | E4 | E5a VTLN |
| --- | ---: | ---: | ---: |
| AFGN | 0.2 | 188/208 | 188/208 |
| BHIO | 0.5 | 161/208 | 165/208 |
| CLJQ | 0.2 | 187/208 | 187/208 |
| DPKR | 0.35 | 182/208 | 183/208 |
| ETMS | 0.2 | 197/208 | 197/208 |

## Cấu hình và kiểm tra gói refit

Chọn trọng số dương trên nền cấu hình bàn giao v1 bằng năm fold cân bằng F0. Bảng này dùng để chọn trọng số cho gói, rồi huấn luyện lại trên đủ 20 người nói.

| Trọng số | Top-1 | Được chọn |
| ---: | ---: | --- |
| 0 | 908/1040 | — |
| 0.2 | 909/1040 | — |
| 0.35 | 909/1040 | — |
| 0.5 | 912/1040 | Có |

Cấu hình cố định đạt 911/1040 (87.60%) trên năm fold cũ, so với 915/1040 (87.98%) của E0-V10. Hai cách chia fold dùng cùng kho 1.040 WAV.

Gói refit vượt kiểm tra suy luận độc lập trên 40 WAV từ 20 người. Sai lệch điểm tối đa 0.

## Kết quả trên tập test riêng · 11/12/2026

Chạy gói `refit/model_e5a_vtln.joblib` đã chốt (VTLN `w=0,5`, refit trên 20 người A–T) trên 260 WAV của 5 người U, V, X, Y, Z. Giữ nguyên mô hình và siêu tham số; lưu dự đoán trước khi đọc nhãn để chấm. Notebook `test_v14.ipynb` chạy thành công từ đầu đến cuối trong kernel mới.

| Chỉ số | Đúng / Tổng | Tỷ lệ |
| --- | ---: | ---: |
| Top-1 | 185/260 | **71,15%** |
| Top-3 | 240/260 | 92,31% |
| Top-5 | 248/260 | 95,38% |

| Người nói | Đúng / Tổng | Top-1 |
| --- | ---: | ---: |
| U | 37/52 | 71,15% |
| V | 49/52 | 94,23% |
| X | 27/52 | 51,92% |
| Y | 38/52 | 73,08% |
| Z | 34/52 | 65,38% |

Có 75 WAV nhận dạng sai. Đây là kết quả test riêng; số liệu nested CV 920/1.040 (88,46%) ở trên được đo trên tập huấn luyện giữ lại theo người nói.

[Báo cáo test](test/REPORT_TEST_E5A.md) · [Dự đoán từng WAV và Top-5](test/test_details.csv) · [Các WAV sai](test/test_errors.csv) · [Ma trận 52 × 52](test/test_confusion.png) · [Chỉ số JSON](test/test_summary.json) · [Notebook đã chạy](test/test_v14_executed.ipynb) · [Bản HTML](test/test_v14_executed.html)
