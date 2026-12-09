# Bài 4 · Kết quả SI v14

## Kế hoạch v2

**F2-chốt đạt 915/1.040 (87,98%) trên outer cân bằng F0**, tăng 9 WAV so với E0-V10. Cả năm fold giữ hoặc tăng số WAV đúng. Nhóm F0 cao tăng 2 và nhóm F0 trầm tăng 7. McNemar hai phía có p = 0,1221.

Ba seed đạt 905, 906 và 901/1.040. Độ lệch chuẩn mẫu là 0,254 điểm phần trăm, ngưỡng 2σ là 0,509 điểm và có 30 WAV bất đồng. So với nền đã chọn trước ensemble, F2-chốt tăng 3 WAV, chênh 0,288 điểm phần trăm. Mức tăng riêng này nằm dưới ngưỡng seed. E5a kế hoạch v1 đạt 919/1.040 trên cùng phân hoạch.

### Kết quả từng bước

| Bước | Đúng/1.040 | Acc | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | σ seed (điểm %) | Cổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0-V10 | 906 | 87.12% | 516/520 | 390/520 | 19/52 | 35/52 | 36/52 | 42/52 | 40/52 | 0 | 0 | +0 | 1 | 95.67% | 97.12% | 8.55 | 0.254 | Đối chứng |
| E1 nền | 911 | 87.60% | 517/520 | 394/520 | 18/52 | 37/52 | 36/52 | 42/52 | 43/52 | 11 | 6 | +5 | 0.33231 | 95.87% | 97.31% | 8.22 | 0.254 | Chưa qua |
| F1a/E0 | 907 | 87.21% | 516/520 | 391/520 | 17/52 | 38/52 | 36/52 | 41/52 | 42/52 | 10 | 9 | +1 | 1 | 95.96% | 97.40% | 11.43 | 0.254 | Chưa qua |
| F1b/E0 | 906 | 87.12% | 515/520 | 391/520 | 17/52 | 35/52 | 35/52 | 44/52 | 42/52 | 16 | 16 | +0 | 1 | 96.15% | 97.50% | 10.64 | 0.254 | Chưa qua |
| F3-α1/E0 | 909 | 87.40% | 517/520 | 392/520 | 20/52 | 38/52 | 36/52 | 41/52 | 41/52 | 22 | 19 | +3 | 0.75523 | 95.96% | 97.50% | 7.99 | 0.254 | Chưa qua |
| F3-mean/E0 | 906 | 87.12% | 516/520 | 390/520 | 18/52 | 36/52 | 37/52 | 40/52 | 43/52 | 20 | 20 | +0 | 1 | 95.87% | 97.60% | 18.56 | 0.254 | Chưa qua |
| F3-lse/E0 | 911 | 87.60% | 517/520 | 394/520 | 20/52 | 35/52 | 36/52 | 40/52 | 43/52 | 22 | 17 | +5 | 0.5224 | 96.06% | 97.60% | 23.18 | 0.254 | Chưa qua |
| Nền ghép/E0 | 910 | 87.50% | 517/520 | 393/520 | 20/52 | 35/52 | 35/52 | 42/52 | 43/52 | 7 | 3 | +4 | 0.34375 | 96.15% | 97.50% | 10.85 | 0.254 | Chưa qua |
| F1a/E1 | 910 | 87.50% | 517/520 | 393/520 | 19/52 | 37/52 | 36/52 | 41/52 | 44/52 | 16 | 12 | +4 | 0.57159 | 96.25% | 97.50% | 11.76 | 0.254 | Chưa qua |
| F1b/E1 | 912 | 87.69% | 516/520 | 396/520 | 18/52 | 37/52 | 35/52 | 44/52 | 44/52 | 23 | 17 | +6 | 0.42959 | 96.15% | 97.60% | 10.54 | 0.254 | Qua |
| F3-α1/E1 | 904 | 86.92% | 516/520 | 388/520 | 17/52 | 36/52 | 36/52 | 41/52 | 42/52 | 21 | 23 | -2 | 0.8804 | 96.06% | 97.21% | 7.83 | 0.254 | Chưa qua |
| F3-mean/E1 | 904 | 86.92% | 517/520 | 387/520 | 17/52 | 36/52 | 37/52 | 40/52 | 42/52 | 22 | 24 | -2 | 0.883 | 96.35% | 97.40% | 18.90 | 0.254 | Chưa qua |
| F3-lse/E1 | 908 | 87.31% | 517/520 | 391/520 | 18/52 | 37/52 | 36/52 | 40/52 | 42/52 | 24 | 22 | +2 | 0.883 | 96.06% | 97.31% | 22.01 | 0.254 | Chưa qua |
| Nền ghép/E1 | 910 | 87.50% | 517/520 | 393/520 | 18/52 | 37/52 | 35/52 | 42/52 | 43/52 | 12 | 8 | +4 | 0.50344 | 95.96% | 97.31% | 8.66 | 0.254 | Chưa qua |
| Nền cho F2 | 912 | 87.69% | 517/520 | 395/520 | 20/52 | 37/52 | 35/52 | 42/52 | 43/52 | 12 | 6 | +6 | 0.23788 | 96.15% | 97.50% | 10.81 | 0.254 | Qua |
| F2-M-init | 913 | 87.79% | 517/520 | 396/520 | 20/52 | 37/52 | 38/52 | 40/52 | 43/52 | 19 | 12 | +7 | 0.28104 | 96.44% | 97.60% | 10.60 | 0.254 | Qua |
| F2-M-rule | 912 | 87.69% | 517/520 | 395/520 | 20/52 | 37/52 | 35/52 | 42/52 | 43/52 | 12 | 6 | +6 | 0.23788 | 96.15% | 97.50% | 10.81 | 0.254 | Qua |
| F2-M-bag | 886 | 85.19% | 514/520 | 372/520 | 17/52 | 35/52 | 37/52 | 40/52 | 40/52 | 28 | 48 | -20 | 0.028627 | 95.67% | 97.31% | 9.80 | 0.254 | Chưa qua |
| F2-mean | 905 | 87.02% | 516/520 | 389/520 | 18/52 | 37/52 | 36/52 | 40/52 | 41/52 | 20 | 21 | -1 | 1 | 96.15% | 97.21% | 16.15 | 0.254 | Chưa qua |
| F2-zmean | 908 | 87.31% | 517/520 | 391/520 | 18/52 | 37/52 | 38/52 | 40/52 | 41/52 | 21 | 19 | +2 | 0.87463 | 96.15% | 97.21% | 16.57 | 0.254 | Chưa qua |
| F2-lse | 914 | 87.88% | 518/520 | 396/520 | 19/52 | 37/52 | 37/52 | 40/52 | 44/52 | 20 | 12 | +8 | 0.21533 | 96.35% | 97.69% | 16.64 | 0.254 | Qua |
| F2-chốt | 915 | 87.98% | 518/520 | 397/520 | 20/52 | 37/52 | 37/52 | 42/52 | 43/52 | 18 | 9 | +9 | 0.12208 | 96.15% | 97.69% | 13.03 | 0.254 | Qua |
| F2-seed42 | 905 | 87.02% | 517/520 | 388/520 | 18/52 | 35/52 | 36/52 | 40/52 | 40/52 | 5 | 6 | -1 | 1 | 95.77% | 97.12% | 8.14 | 0.254 | Thăm dò |
| F2-seed43 | 906 | 87.12% | 516/520 | 390/520 | 19/52 | 35/52 | 36/52 | 42/52 | 40/52 | 0 | 0 | +0 | 1 | 95.67% | 97.12% | 7.36 | 0.254 | Thăm dò |
| F2-seed44 | 901 | 86.63% | 516/520 | 385/520 | 19/52 | 36/52 | 35/52 | 42/52 | 41/52 | 6 | 11 | -5 | 0.33231 | 96.15% | 97.50% | 8.21 | 0.254 | Thăm dò |

| Outer fold | E0-V10 | F2-chốt | Net |
| --- | ---: | ---: | ---: |
| AFGN | 188/208 | 188/208 | 0 |
| BHIO | 160/208 | 165/208 | +5 |
| CLJQ | 185/208 | 186/208 | +1 |
| DPKR | 179/208 | 181/208 | +2 |
| ETMS | 194/208 | 195/208 | +1 |

### Các bước chưa qua cổng

- **E1 nền** · Net +5, chênh +0.481 điểm %, 5/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F1a/E0** · Net +1, chênh +0.096 điểm %, 5/5 fold giữ hoặc tăng, thay đổi F0 cao +0.
- **F1b/E0** · Net +0, chênh +0.000 điểm %, 2/5 fold giữ hoặc tăng, thay đổi F0 cao -1.
- **F3-α1/E0** · Net +3, chênh +0.288 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F3-mean/E0** · Net +0, chênh +0.000 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +0.
- **F3-lse/E0** · Net +5, chênh +0.481 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **Nền ghép/E0** · Net +4, chênh +0.385 điểm %, 4/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F1a/E1** · Net +4, chênh +0.385 điểm %, 4/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F3-α1/E1** · Net -2, chênh -0.192 điểm %, 2/5 fold giữ hoặc tăng, thay đổi F0 cao +0.
- **F3-mean/E1** · Net -2, chênh -0.192 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F3-lse/E1** · Net +2, chênh +0.192 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **Nền ghép/E1** · Net +4, chênh +0.385 điểm %, 4/5 fold giữ hoặc tăng, thay đổi F0 cao +1.
- **F2-M-bag** · Net -20, chênh -1.923 điểm %, 0/5 fold giữ hoặc tăng, thay đổi F0 cao -2.
- **F2-mean** · Net -1, chênh -0.096 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +0.
- **F2-zmean** · Net +2, chênh +0.192 điểm %, 3/5 fold giữ hoặc tăng, thay đổi F0 cao +1.

### Kiểm tra VAD

| Nhóm F0 trầm | E0-V10 | F1a/E0 | F1b/E0 | F1b/E1 | F2-chốt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lệch quá ±10% | 173/246 | 174/246 | 172/246 | 177/246 | 176/246 |
| Khớp trong ±10% | 217/274 | 217/274 | 219/274 | 219/274 | 221/274 |

Sáu WAV mục tiêu I05, K09, I11, Q42, O10 và I21 vẫn cho dự đoán sai ở F2-chốt. [Dự đoán từng WAV](outputs/si_v14_v2/vad_six_files.csv) · [Accuracy các nhóm VAD](outputs/si_v14_v2/vad_accuracy.csv)

### Refit và bàn giao

Gói [v14 theo kế hoạch v2](../outputs/si_final/model.joblib) hợp điểm log-sum-exp của hai thành viên F1b. Cả hai dùng R3, pad 100 ms, xác suất tự lặp sil 0,9 và EM 10 vòng giữ GMM sil cố định. Một thành viên dùng KMeans seed 44 trên đủ 20 người nói. Thành viên còn lại là túi 4 gồm 12 người nói, chia đều hai dải F0. Khi các cấu hình hòa số lượt được chọn, cấu hình này có mức tăng accuracy inner lớn nhất so với E0.

Cấu hình cố định đạt **913/1.040 (87,79%)** trên năm fold cũ. Trên cùng phép đo, E0-V10 đạt 915/1.040. Gói v2 vượt compliance trên 40 WAV, với sai số lớn nhất bằng 0 khi chấm từng tệp, xáo trộn theo ba seed và đổi cả tên lẫn thư mục. [Gói v1 đã lưu](outputs/si_v14/refit/model_plan_v1.joblib)

### Kiểm tra notebook và hồ sơ

- [train_v14.ipynb](train_v14.ipynb) chạy hết trong kernel mới, kiểm tra 26.000 dự đoán OOF, xuất ma trận 52 × 52 và lịch EM cho hai thành viên.
- [test_v14.ipynb](test_v14.ipynb) chạy trong kernel mới với cấu hình giữ lại ABPR và liên kết [label.docx](label.docx), chấm đúng 195/208 WAV. Khi đường dẫn nhãn sai, đủ 208 dự đoán và Top-5 vẫn được giữ. Khi thư mục test chính thức chưa có, notebook hiện trạng thái chờ WAV. [Kiểm tra ABPR](outputs/si_v14_v2/smoke_abpr/test_summary.json)
- Hai kiểm tra đơn vị xác nhận pad 0 bỏ sil khớp V10 và điểm forward ghép khớp phép tính tham chiếu. [Mã kiểm tra](test_si_v2_acoustic.py)

[Phân hoạch](outputs/si_v14_v2/protocol_si.json) · [Kết quả theo fold](outputs/si_v14_v2/metrics.csv) · [Lượt thử inner](outputs/si_v14_v2/inner_trials.csv) · [So sánh ghép cặp](outputs/si_v14_v2/outer_paired.csv) · [Kiểm tra nguồn dữ liệu](outputs/si_v14_v2/outer_audit.json)

Trong F2, các túi ở inner lấy 6 lượt người mỗi dải F0 có hoàn lại vì mỗi dải có đúng 6 người fit. Outer và refit lấy 6 người phân biệt mỗi dải. VTLP thử cặp alpha 0,92/1,08 và tập mở rộng thêm 0,90/1,10 trong huấn luyện. Khi chấm, mỗi cấu hình dùng alpha 1 hoặc lịch cố định 0,95/1/1,05.

Điểm test chính thức sẽ tính khi nhận WAV của thầy.

## Kết quả kế hoạch v1

### Kết quả trên năm outer fold cân bằng F0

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

### Gói mô hình bàn giao

Cấu hình được refit trên 20 người nói gồm VAD adaptive, Mel fmin 0 Hz, delta width 9, weighted CMN 0,5, tốc độ 0,85/0,9/1,1/1,2, nhiễu 20 dB và SAT MAP với τ = 0,5, K = 3, hai vòng. Các lựa chọn inner hòa số lượt được chọn, nên quy tắc đơn giản hơn xác định cấu hình refit. Khi đánh giá lại cấu hình cố định trên fold cũ, kết quả là **914/1.040 (87,88%)**, thấp hơn E0-V10 một WAV.

Gói [model_plan_v1.joblib](outputs/si_v14/refit/model_plan_v1.joblib) vượt compliance trên 40 WAV của 20 người nói. Sai số điểm lớn nhất bằng 0 qua ba seed xáo trộn và phép đổi cả tên lẫn thư mục tệp.

### Kiểm tra notebook

- [train_v14.ipynb](train_v14.ipynb) chạy từ đầu đến cuối trong kernel mới. Bảng OOF có 7.280 dự đoán và ma trận nhầm lẫn 52 × 52. Tệp kiểm tra nguồn nhiễu xác nhận mọi nguồn nằm trong split fit tương ứng.
- [test_v14.ipynb](test_v14.ipynb) chạy trong kernel mới với cấu hình v14 fit trên 16 người nói và giữ lại ABPR. Notebook chấm đúng 197/208 WAV, tái lập kết quả theo fold, đọc nhãn qua liên kết [label.docx](label.docx) và xuất ma trận 52 × 52.
- Khi đường dẫn nhãn sai, notebook giữ đủ 208 dự đoán cùng thứ hạng Top-5 và hiển thị đường dẫn cần sửa. Khi thư mục test chính thức chưa có, notebook hiển thị trạng thái chờ WAV.

### Hồ sơ thực nghiệm

[Phân hoạch](outputs/si_v14/protocol_si.json) ghi seed 42 và các split. Xem [lượt quét inner](outputs/si_v14/nested/inner_trials.csv), [số liệu theo fold](outputs/si_v14/nested/metrics.csv), [kiểm tra split và người cho nhiễu](outputs/si_v14/nested/audit.json), [số liệu fold cũ](outputs/si_v14/final_old/metrics.csv) và [kiểm tra ABPR](outputs/si_v14/smoke_abpr/test_summary.json).

E4 đa SNR thử nền toàn dải ở 10, 15 và 20 dB, kèm một bản nền lọc dưới 150 Hz ở 20 dB. E5a dùng bank chung làm pilot chọn alpha và fit lại bank với MFCC đã uốn tần số.

Điểm test chính thức sẽ được tính khi nhận WAV của thầy.
