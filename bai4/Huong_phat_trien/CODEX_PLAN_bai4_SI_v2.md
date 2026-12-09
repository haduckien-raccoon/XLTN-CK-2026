# CODEX PLAN v2 · Bài 4 · Ba hướng mới F1–F3 (bổ sung cho v1)

Dùng chung quy tắc SI, thư mục `bai4/si/`, nested CV, compliance test và cổng chấp nhận của `CODEX_PLAN_bai4_SI.md`. Đối chứng: `E0-V10`; nếu E1–E3 đã có cấu hình thắng thì chạy thêm trên nền đó.

## 1. Bảng căn cứ: mỗi hướng thử vì sao

| Mã | Vấn đề đo được trên dữ liệu nhóm | Công trình tham khảo | Công trình đó đã chứng minh | Áp dụng ở đây |
|---|---|---|---|---|
| F1 | Nhóm giọng trầm: file có VAD lệch VAD v2 quá ±10% đúng 72–74%, file khớp đúng 80,8%; 230/520 file bị cắt ngắn 10–20%. Sáu file sai do lệch biên: I05, K09, I11, Q42 (quá dài), O10, I21 (cụt) | Wilpon, Rabiner, Lee & Goldman (1990), *Automatic Recognition of Keywords in Unconstrained Speech Using Hidden Markov Models*, IEEE Trans. ASSP 38(11):1870–1878 | Dựng mô hình cho cả từ vựng lẫn nền/lặng, tìm chuỗi nền + từ khớp nhất; đạt 99,3% trên tiếng nói rời thuần | Chấm `sil → từ → sil` trên đoạn rộng hơn VAD, không phụ thuộc biên cứng |
| F2a | Hai bộ HMM V10 chỉ khác cách khởi tạo (`split` 915, `kmeans` 913) bất đồng ở 67/1.040 file → HMM+EM là bộ học không ổn định | Breiman (1996), *Bagging Predictors*, Machine Learning 24:123–140 | Bagging tăng accuracy rõ khi thay đổi nhỏ của tập học làm bộ dự đoán thay đổi lớn | Túi HMM fit trên tập con người nói train |
| F2b | Oracle của 5 cấu hình V10 = 951, nhưng bỏ phiếu cứng chỉ 914–917 | Fiscus (1997), *A Post-Processing System to Yield Reduced Word Error Rates: ROVER*, IEEE ASRU | Kết hợp đầu ra nhiều hệ ASR có lỗi khác nhau cho lỗi thấp hơn từng hệ riêng | Hợp điểm log-likelihood (không bỏ phiếu cứng) trên từng WAV |
| F3 | V5 ước lượng α VTLN cho từng WAV: −4 WAV; formant nhóm trầm thấp hơn 10–20% | Jaitly & Hinton (2013), *Vocal Tract Length Perturbation (VTLP) Improves Speech Recognition*, ICML Workshop on Deep Learning for Audio, Speech and Language | Dùng kỹ thuật warp của VTLN nhưng sinh α ngẫu nhiên khi train thay vì khớp α cho từng người; cải thiện nhận dạng âm vị TIMIT | Warp cố định khi train; test không ước lượng α |

## 2. Thứ tự chạy

1. F2 bước 1 (đo phương sai seed) → làm ngưỡng nhiễu cho mọi nhánh.
2. F1a → F1b.
3. F3.
4. F2 bước 2–3 trên nền tốt nhất.
5. Ghép nhánh qua cổng, refit 20 người nói, chạy compliance.

## 3. Đặc tả thực thi

**F1 · Mô hình khoảng lặng**
1. Đoạn chấm = biên VAD V10 nới mỗi phía `pad ∈ {100, 200, 300} ms`. Weighted CMN tính mean trên khung lõi VAD, áp cho cả đoạn.
2. Sil = GMM đường chéo (cùng `n_mix` với HMM từ) fit trên khung ngoài VAD của WAV train trong chính lần fit (gồm bản nhiễu), cùng scaler.
3. HMM ghép: sil đầu (start = 1, tự lặp `a_sil ∈ {0,9; 0,95}`) → các trạng thái từ → sil cuối hấp thụ; cho kết thúc ở trạng thái từ cuối hoặc sil cuối. Unit test: `pad = 0`, bỏ sil → điểm trùng V10 (< 1e-6).
4. F1a: chỉ thêm sil lúc chấm. F1b: EM 10 vòng trên đoạn nới, sil đóng băng.
5. Báo riêng accuracy tập VAD lệch / tập khớp và 6 file I05 K09 I11 Q42 O10 I21.

**F2 · Ensemble mức điểm**
1. Fit lại V10 với 3 seed (đổi `random_state`, thứ tự chuỗi, độ lệch split ±0,15/0,2/0,25σ). Báo accuracy từng seed, độ lệch chuẩn, số file bất đồng. Cải tiến < 2× độ lệch chuẩn seed coi là chưa chứng minh.
2. Thành viên: M-init (`split`, `kmeans` × seed), M-rule (R3, R5, R2; M2), M-bag (5 túi × 12/16 người nói train, 6 cao + 6 trầm, seed 42+i).
3. Hợp điểm trên từng WAV: `s_m(w) = loglik_m(w)/T`, chọn `mean` / `zmean` (z-score trên 52 từ) / `lse`. Forward selection ≤ 6 thành viên ở inner, dừng khi inner không tăng. Báo ms/WAV.

**F3 · VTLP**
1. Train: thêm bản sao WAV gốc warp cố định `α ∈ {0,92; 1,08}` (thử thêm `{0,90; 1,10}`) qua `kien/word_v5.py::warped_features`; giữ speed và nhiễu V4.
2. Test: (a) một lượt α = 1; (b) chấm α ∈ {0,95; 1,0; 1,05} rồi `logsumexp` hoặc trung bình điểm/khung. Không chọn α theo WAV.

## 4. Báo cáo

Thêm dòng F1a, F1b, F2-*, F3-* vào `bai4/si/RESULTS_SI.md` (cùng cột v1) và cột "độ lệch chuẩn seed".

## 5. Không làm (kèm số liệu)

- Bakis skip-1: 0 file có số khung < số trạng thái, 0 file < 2 khung/trạng thái; bỏ người nói I thì accuracy không đổi theo khung/trạng thái (82,4% / 82,6% / 79,7%).
- Chuẩn hóa RMS, trừ mean C0: trong nhóm trầm, file sai và đúng cùng F0 (120 vs 119 Hz), SNR (38,1 vs 38,8 dB), RMS (−32,2 vs −32,5 dBFS).
- Kế thừa "A1 +5 WAV" (R05) và "R02-S1 +2 WAV": đo trên nền V12 vi phạm, nhỏ hơn mức bất đồng do khởi tạo (67 file).
