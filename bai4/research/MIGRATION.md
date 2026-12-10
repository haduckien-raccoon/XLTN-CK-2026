# M01–M04 · Baseline Migration

Dùng năm outer fold `ABPR`, `DFIL`, `CNQS`, `EJMT`, `GHKO` của Bài 4 với 208 WAV mỗi fold. Với M02–M04, baseline là V10 `R3-M2-split-fixed` với Weighted CMN trên `C1–C12` theo từng WAV, scaler fit từ train và một GMM–HMM cho mỗi từ. Đây là cấu hình đạt 915/1.040 trong notebook V10. Mỗi fold tái lập lần lượt 200, 172, 180, 197 và 166 mẫu đúng trước khi dùng làm đối chứng. Biến thể V10 được chấm từng WAV độc lập.

| ID | Thành phần chuyển | Quy trình kiểm tra |
| --- | --- | --- |
| M01 | V12-D1 + Weighted CMN 0,5 | Tạo lại MFCC từ WAV gốc và các bản speed/noise. Weighted CMN chạy trên `C1–C12` trước delta, cùng VAD, fold, bản tăng cường và người cho nhiễu. Fit lại scaler, HMM global và hai bank MAP trong mỗi fold. So với V12-D1 riêng theo Inductive, Online và Batch. |
| M02 | V10 + R02 S1 Covariance Sharing | Căn chỉnh thành phần Gaussian và chia sẻ covariance có trọng số occupancy. Tạo lại các cụm trên V10, chọn cấu hình cụm và mức shrinkage bằng inner. Giữ Gaussian mean, mixture weights và transition của V10. |
| M03 | V10 + R03 D4 Local Experts | Tạo lại các đặc trưng score, thời lượng, alignment, emission, DTW và thống kê MFCC. Confusion graph và expert học từ WAV OOF của speaker phát triển. Chọn graph, expert, hệ số fusion, confidence gate và minimum margin bằng inner. |
| M04 | V10 + R08 Neural Emission | Tạo lại teacher posterior từ HMM V10 trên train. Dùng cùng engine và ngân sách R08 để sàng lọc N1–N3/L1–L3. Xác minh residual bằng 0 tái lập V10. Khi học residual, Gaussian, mixture và chuyển trạng thái V10 được giữ cố định. |

M01 giữ CMN theo protocol của V12 sau bước weighted cepstral centering. Việc so M01 với V12-D1 dùng cùng scorer. M02–M04 chọn trong 12 speaker fit và 4 speaker inner validation, rồi refit hoặc dựng lại thành phần trên 16 speaker outer train trước khi chấm 4 speaker còn lại. Ở M03, mỗi block OOF fit HMM và DTW medoid mà không có speaker của block, kể cả ở vòng inner. Phiên bản `-policy` chỉ bật kỹ thuật khi lợi ích Top-1 trên inner dương. Báo cáo giữ cả kết quả chạy kỹ thuật và kết quả qua policy.

## Chạy lại

Dùng môi trường nghiên cứu của [R04](R04.md) cùng cache đóng băng V12/P06, R03 và R05. Chạy từ gốc repo.

```bash
python bai4/research/migration_m01.py --device cuda --jobs 8 --r05 bai4/outputs/research/r05/runs/15f674c4a077c37ffcd4
python bai4/research/migration_v10.py --jobs 8
python bai4/research/migration_compare.py --device cuda --jobs 3
```

`migration_v10.py --tier core` đủ cho M02/M04. M03 dùng cả checkpoint loại trừ 2–3 nhóm speaker trong lượt `--tier all`. Có thể chạy `migration_compare.py --methods M02 M04` hoặc `--methods M03` để tách các chặng. Kết quả và checkpoint nằm dưới `bai4/outputs/research/migration/`.
