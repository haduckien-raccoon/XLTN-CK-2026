# Bài 4 · Kết quả SI v14

## Kết quả trên năm outer fold cân bằng F0

E0-V10 tái lập đúng mốc 915/1.040 (87,98%) trên năm fold cũ. Trên phân hoạch cân bằng F0, quy trình E5a đạt **919/1.040 (88,37%)**, tăng 13 WAV đúng so với E0-V10. Cả năm fold đều giữ hoặc tăng số WAV đúng. Nhóm F0 trầm tăng từ 390 lên 403, nhóm F0 cao giữ 516/520. McNemar hai phía có p = 0,05325.

| Bước | Đúng | Accuracy | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | Qua cổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0-V10 | 906/1040 | 87.12% | 516/520 | 390/520 | 19/52 | 35/52 | 36/52 | 42/52 | 40/52 | 0 | 0 | +0 | 1 | 95.67% | 97.12% | 8.84 | Đối chứng |
| E1 | 911/1040 | 87.60% | 517/520 | 394/520 | 18/52 | 37/52 | 36/52 | 42/52 | 43/52 | 11 | 6 | +5 | 0.33231 | 95.87% | 97.31% | 9.95 | Có |
| E2 | 899/1040 | 86.44% | 516/520 | 383/520 | 13/52 | 37/52 | 35/52 | 42/52 | 44/52 | 14 | 21 | -7 | 0.3105 | 96.35% | 97.31% | 18.44 | Không |
| E3 | 905/1040 | 87.02% | 516/520 | 389/520 | 16/52 | 38/52 | 37/52 | 42/52 | 44/52 | 17 | 18 | -1 | 1 | 96.25% | 97.60% | 29.28 | Không |
| E4 | 915/1040 | 87.98% | 516/520 | 399/520 | 16/52 | 38/52 | 37/52 | 42/52 | 44/52 | 22 | 13 | +9 | 0.17547 | 96.35% | 97.79% | 27.34 | Có |
| E5a | 919/1040 | 88.37% | 516/520 | 403/520 | 19/52 | 38/52 | 37/52 | 43/52 | 45/52 | 26 | 13 | +13 | 0.053252 | 96.25% | 97.60% | 53.95 | Có |
| E5b | 919/1040 | 88.37% | 516/520 | 403/520 | 19/52 | 38/52 | 37/52 | 43/52 | 45/52 | 26 | 13 | +13 | 0.053252 | 96.35% | 97.60% | 51.27 | Có |

| Outer fold | E0-V10 | E5a | Net |
| --- | ---: | ---: | ---: |
| AFGN | 188/208 | 188/208 | 0 |
| BHIO | 160/208 | 165/208 | +5 |
| CLJQ | 185/208 | 187/208 | +2 |
| DPKR | 179/208 | 182/208 | +3 |
| ETMS | 194/208 | 197/208 | +3 |

E2 và E3 dưới mốc đối chứng lần lượt 7 và 1 WAV ở phép so sánh outer. E5a được chọn theo quy tắc ưu tiên bước đơn giản hơn khi hòa 919 WAV đúng với E5b. Thời gian mỗi WAV được đo trong các lượt chấm CV.

## Gói mô hình bàn giao

Cấu hình được refit trên 20 người nói gồm VAD adaptive, Mel fmin 0 Hz, delta width 9, weighted CMN 0,5, tốc độ 0,85/0,9/1,1/1,2, nhiễu 20 dB và SAT MAP với τ = 0,5, K = 3, hai vòng. Các lựa chọn inner hòa số lượt được chọn, nên quy tắc đơn giản hơn xác định cấu hình refit. Khi đánh giá lại cấu hình cố định trên fold cũ, kết quả là **914/1.040 (87,88%)**, thấp hơn E0-V10 một WAV.

Gói [model.joblib](../outputs/si_final/model.joblib) vượt compliance trên 40 WAV của 20 người nói. Sai số điểm lớn nhất bằng 0 qua ba seed xáo trộn và phép đổi cả tên lẫn thư mục tệp.

## Kiểm tra notebook

- [train_v14.ipynb](train_v14.ipynb) chạy từ đầu đến cuối trong kernel mới. Bảng OOF có 7.280 dự đoán và ma trận nhầm lẫn 52 × 52. Tệp kiểm tra nguồn nhiễu xác nhận mọi nguồn nằm trong split fit tương ứng.
- [test_v14.ipynb](test_v14.ipynb) chạy trong kernel mới với cấu hình v14 fit trên 16 người nói và giữ lại ABPR. Notebook chấm đúng 197/208 WAV, tái lập kết quả theo fold, đọc nhãn qua liên kết [label.docx](label.docx) và xuất ma trận 52 × 52.
- Khi đường dẫn nhãn sai, notebook giữ đủ 208 dự đoán cùng thứ hạng Top-5 và hiển thị đường dẫn cần sửa. Khi thư mục test chính thức chưa có, notebook hiển thị trạng thái chờ WAV.

## Hồ sơ thực nghiệm

[Phân hoạch](outputs/si_v14/protocol_si.json) ghi seed 42 và các split. Xem [lượt quét inner](outputs/si_v14/nested/inner_trials.csv), [số liệu theo fold](outputs/si_v14/nested/metrics.csv), [kiểm tra split và người cho nhiễu](outputs/si_v14/nested/audit.json), [số liệu fold cũ](outputs/si_v14/final_old/metrics.csv) và [kiểm tra ABPR](outputs/si_v14/smoke_abpr/test_summary.json).

E4 đa SNR thử nền toàn dải ở 10, 15 và 20 dB, kèm một bản nền lọc dưới 150 Hz ở 20 dB. E5a dùng bank chung làm pilot chọn alpha và fit lại bank với MFCC đã uốn tần số.

Điểm test chính thức sẽ được tính khi nhận WAV của thầy.
