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

Chưa có kết quả trên tập test chính thức của giảng viên.
