# Kết quả SI v14

Trạng thái **E0-V10 đã xác minh, E1–E5 chưa hoàn tất**.

E0-V10 trên fold cũ đạt **915/1040** (87.98%). Mốc trong kế hoạch là 915/1.040.

## Outer cân bằng F0

| Bước | Đúng | Accuracy | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | Qua cổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0-V10 | 906/1040 | 87.12% | 516/520 | 390/520 | 19/52 | 35/52 | 36/52 | 42/52 | 40/52 | 0 | 0 | +0 | 1 | 95.67% | 97.12% | 8.84 | Đối chứng |

## Cấu hình theo bước

- **E0-V10** · adaptive, fmin=0, Δ=9, CMN=0.5

## Gói mô hình bàn giao

- Cấu hình refit · adaptive, fmin=0, Δ=9, CMN=0.5.
- Fold cũ · 915/1040 (87.98%).
- Compliance · 40 WAV, 20 người nói, sai số tuyệt đối lớn nhất 0.

Số liệu trong báo cáo đo trên WAV của tập train giữ lại theo người nói. Accuracy tập chính thức được tính trong test_v14.ipynb khi nhận dữ liệu.
