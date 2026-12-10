# Kết quả SI v14

Trạng thái **E1–E5 đã hoàn tất, chọn quy trình E5a theo cổng outer**.

E0-V10 trên fold cũ đạt **915/1040** (87.98%). Mốc trong kế hoạch là 915/1.040.

## Outer cân bằng F0

| Bước | Đúng | Accuracy | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | Qua cổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0-V10 | 906/1040 | 87.12% | 516/520 | 390/520 | 19/52 | 35/52 | 36/52 | 42/52 | 40/52 | 0 | 0 | +0 | 1 | 95.67% | 97.12% | 8.84 | Đối chứng |
| E1 | 911/1040 | 87.60% | 517/520 | 394/520 | 18/52 | 37/52 | 36/52 | 42/52 | 43/52 | 11 | 6 | +5 | 0.33231 | 95.87% | 97.31% | 9.95 | Có |
| E2 | 899/1040 | 86.44% | 516/520 | 383/520 | 13/52 | 37/52 | 35/52 | 42/52 | 44/52 | 14 | 21 | -7 | 0.3105 | 96.35% | 97.31% | 18.44 | Không |
| E3 | 905/1040 | 87.02% | 516/520 | 389/520 | 16/52 | 38/52 | 37/52 | 42/52 | 44/52 | 17 | 18 | -1 | 1 | 96.25% | 97.60% | 29.28 | Không |
| E4 | 915/1040 | 87.98% | 516/520 | 399/520 | 16/52 | 38/52 | 37/52 | 42/52 | 44/52 | 22 | 13 | +9 | 0.17547 | 96.35% | 97.79% | 27.34 | Có |
| E5a | 919/1040 | 88.37% | 516/520 | 403/520 | 19/52 | 38/52 | 37/52 | 43/52 | 45/52 | 26 | 13 | +13 | 0.053252 | 96.25% | 97.60% | 53.95 | Có |
| E5b | 919/1040 | 88.37% | 516/520 | 403/520 | 19/52 | 38/52 | 37/52 | 43/52 | 45/52 | 26 | 13 | +13 | 0.053252 | 96.35% | 97.60% | 51.27 | Có |

## Cấu hình theo bước

- **E0-V10** · adaptive, fmin=0, Δ=9, CMN=0.5
- **E1** · adaptive, fmin=0, Δ=9, CMN=0.5 / adaptive, fmin=0, Δ=9, CMN=0.25
- **E2** · adaptive, fmin=0, Δ=9, CMN=0.5 / adaptive, fmin=0, Δ=9, CMN=0.25, SAT=map(τ=4, K=5, iter=1) / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=1, K=5, iter=3) / adaptive, fmin=0, Δ=9, CMN=0.25 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=0.5, K=3, iter=2)
- **E3** · adaptive, fmin=0, Δ=9, CMN=0.5 / adaptive, fmin=0, Δ=9, CMN=0.25, SAT=map(τ=4, K=5, iter=1), banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=1, K=5, iter=3), banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.25, banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=0.5, K=3, iter=2)
- **E4** · adaptive, fmin=0, Δ=9, CMN=0.5 / adaptive, fmin=0, Δ=9, CMN=0.25, SAT=map(τ=4, K=5, iter=1), banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=1, K=5, iter=3), banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.25, banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.5, speed=(0.85, 0.9, 1.1, 1.2), SNR=(20,), LP150=(), SAT=map(τ=0.5, K=3, iter=2)
- **E5a** · adaptive, fmin=0, Δ=9, CMN=0.5, VTLN w=0.2 / adaptive, fmin=0, Δ=9, CMN=0.25, SAT=map(τ=4, K=5, iter=1), banks τ=100, VTLN w=0.5 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=1, K=5, iter=3), banks τ=100, VTLN w=0.2 / adaptive, fmin=0, Δ=9, CMN=0.25, banks τ=100 / adaptive, fmin=0, Δ=9, CMN=0.5, speed=(0.85, 0.9, 1.1, 1.2), SNR=(20,), LP150=(), SAT=map(τ=0.5, K=3, iter=2)
- **E5b** · adaptive, fmin=0, Δ=9, CMN=0.5, VTLN w=0.2, MMI / adaptive, fmin=0, Δ=9, CMN=0.25, SAT=map(τ=4, K=5, iter=1), banks τ=100, VTLN w=0.5 / adaptive, fmin=0, Δ=9, CMN=0.5, SAT=map(τ=1, K=5, iter=3), banks τ=100, VTLN w=0.2 / adaptive, fmin=0, Δ=9, CMN=0.25, banks τ=100, MMI / adaptive, fmin=0, Δ=9, CMN=0.5, speed=(0.85, 0.9, 1.1, 1.2), SNR=(20,), LP150=(), SAT=map(τ=0.5, K=3, iter=2)

## Các bước chưa qua cổng

- **E2** · Net -7, 3/5 fold không giảm, Net F0 cao +0, compliance đạt.
- **E3** · Net -1, 4/5 fold không giảm, Net F0 cao +0, compliance đạt.

Các lượt quét inner và lý do chọn theo từng fold nằm trong nested/inner_trials.csv.

## Gói mô hình bàn giao

- Cấu hình refit · adaptive, fmin=0, Δ=9, CMN=0.5, speed=(0.85, 0.9, 1.1, 1.2), SNR=(20,), LP150=(), SAT=map(τ=0.5, K=3, iter=2).
- Fold cũ · 914/1040 (87.88%).
- Compliance · 40 WAV, 20 người nói, sai số tuyệt đối lớn nhất 0.

Số liệu trong báo cáo đo trên WAV của tập train giữ lại theo người nói. Accuracy tập chính thức được tính trong test_v14.ipynb khi nhận dữ liệu.
