# CODEX PLAN v2 · Bài 4 · Hướng mới (bổ sung, không thay CODEX_PLAN_bai4_SI.md)

Dùng chung toàn bộ quy tắc SI, cấu trúc `bai4/si/`, nested CV và cổng chấp nhận ở `CODEX_PLAN_bai4_SI.md` (mục 1, 3). File này chỉ thêm 3 nhánh mới F1–F3. Không làm lại E1–E6, không làm nhánh Bakis skip-state và chuẩn hóa RMS/C0 (dữ liệu không ủng hộ, xem phụ lục).

Đối chứng của mọi nhánh: V10 tái lập trong khung nested CV (`E0-V10`). Nếu E1–E3 đã có cấu hình thắng thì chạy thêm trên nền đó, báo cả hai.

## Bằng chứng từ dữ liệu hiện có (đã kiểm tra, Codex không cần đo lại)

- Trong riêng nhóm giọng trầm `GIJKMNOQRS`, file sai và file đúng gần như giống nhau về F0 (120 vs 119 Hz), SNR (38,1 vs 38,8 dB), RMS (−32,2 vs −32,5 dBFS). Lỗi là theo người nói/nhóm, không theo độ ồn của từng file.
- VAD: trong nhóm giọng trầm, file có độ dài VAD V10 lệch VAD v2 của EDA quá ±10% đúng 72–74%, file khớp đúng 80,8%. 230/520 file nhóm trầm bị VAD V10 cắt ngắn hơn 10–20%.
- Phương sai khởi tạo: hai bộ HMM V10 chỉ khác cách khởi tạo mixture (`split` 915, `kmeans` 913) bất đồng ở 67/1.040 file. Oracle của 5 cấu hình V10 tốt nhất là 951; bỏ phiếu cứng chỉ đạt 914–917.

## F1 · Chấm điểm có mô hình khoảng lặng (giảm phụ thuộc biên VAD)

Mục tiêu: không bắt HMM từ ăn đúng biên VAD. Mỗi từ được chấm như chuỗi `sil → word → sil` trên một đoạn rộng hơn VAD.

1. Đoạn chấm: biên VAD V10 nới ra mỗi phía `pad ∈ {100, 200, 300} ms` (kẹp trong file). MFCC39 trích trên đoạn nới. Weighted CMN: tính mean trên các khung lõi VAD rồi áp cho cả đoạn nới (để phần lõi giống hệt V10).
2. Mô hình lặng: GMM đường chéo (`n_mix` = số mixture của HMM từ, mặc định 2) fit trên khung ngoài VAD của WAV train trong chính lần fit, gồm cả bản tăng cường nhiễu. Dùng cùng `StandardScaler` của HMM từ.
3. HMM ghép cho từ `w` có `S_w` trạng thái: trạng thái 0 = sil đầu, 1..S_w = HMM từ, S_w+1 = sil cuối. `startprob` = 1 ở sil đầu. Sil đầu: tự lặp `a_sil`, sang trạng thái từ đầu `1 − a_sil`. Trạng thái cuối của từ: tự lặp như cũ, phần còn lại sang sil cuối. Sil cuối hấp thụ. Cho phép kết thúc ở trạng thái từ cuối hoặc sil cuối. `a_sil ∈ {0,9; 0,95}`. Dựng bằng `hmmlearn.GMMHMM` ghép tham số hoặc forward log-space tự viết; kiểm tra bằng unit test: khi `pad = 0` và bỏ sil thì điểm trùng V10 (sai số < 1e-6).
4. Biến thể:
   - F1a: chỉ thêm sil lúc chấm, HMM từ giữ nguyên V10.
   - F1b: huấn luyện nhúng: EM trên đoạn nới với tham số sil đóng băng, chỉ cập nhật trạng thái từ, 10 vòng từ khởi tạo V10.
5. Báo riêng: accuracy trên tập file VAD lệch (tỉ lệ độ dài VAD V10 / VAD v2 ngoài [0,9; 1,1]) và trên tập khớp; danh sách 6 file chuẩn `I05 K09 I11 Q42 O10 I21` trước/sau.
6. Căn cứ: Wilpon, Rabiner, Lee, Goldman (1990), IEEE Trans. ASSP 38(11): mô hình cả từ vựng lẫn nền/lặng trong mạng nhận dạng nối từ, đạt 99,3% trên tiếng nói rời.

## F2 · Ensemble ở mức điểm (giảm phương sai mô hình)

1. Đo phương sai trước: fit lại V10 với 3 seed khởi tạo khác nhau (đổi `random_state`, thứ tự chuỗi, độ lệch split ±0,2σ → ±0,15σ/±0,25σ). Báo accuracy từng seed, độ lệch chuẩn, số file bất đồng từng cặp. Con số này là ngưỡng nhiễu: mọi cải tiến nhỏ hơn 2× độ lệch chuẩn seed coi là chưa chứng minh.
2. Thành viên ứng viên (mỗi thành viên là một bộ 52 HMM đầy đủ):
   - M-init: R3-M2 với `split` và `kmeans`, 3 seed.
   - M-rule: R3, R5 (10 trạng thái), R2 (`2n+6`), cùng M2.
   - M-bag: 5 túi, mỗi túi fit trên 12/16 người nói train chọn ngẫu nhiên cân bằng nhóm (6 cao + 6 trầm), seed 42+i, giữ augmentation của túi.
3. Hợp điểm cho từng WAV (SI, chỉ dùng WAV đó): `s_m(w) = loglik_m(w) / T`, rồi một trong:
   - `mean`: trung bình `s_m(w)` qua thành viên;
   - `zmean`: z-score `s_m(·)` trên 52 từ của từng thành viên rồi trung bình;
   - `lse`: `logsumexp_m(loglik_m(w)) − log M`.
   Chọn tổ hợp thành viên (tối đa 6) và luật hợp ở inner CV bằng forward selection tham lam; dừng khi inner không tăng.
4. Báo thời gian suy luận theo số thành viên; giới hạn ≤ 6 thành viên.
5. Căn cứ: Fiscus (1997) ROVER — kết hợp đầu ra nhiều hệ ASR có lỗi khác nhau cho WER thấp hơn từng hệ; Breiman (1996) bagging giảm phương sai của bộ học không ổn định.

## F3 · VTLP chỉ lúc train + trung bình nhiều warp lúc test

Khác V5 (ước lượng α cho từng WAV, đã thất bại) và khác E5 (trộn điểm VTLN của V8).

1. Train: thêm bản sao WAV gốc với warp cố định `α ∈ {0,92; 1,08}` (hoặc `{0,90; 1,10}`) qua `kien/word_v5.py::mel_bank/warped_features`. Giữ speed và nhiễu V4.
2. Test, hai chế độ: (a) chấm một lượt α = 1; (b) chấm với `α ∈ {0,95; 1,0; 1,05}` rồi lấy `logsumexp` hoặc trung bình điểm/khung. Không chọn α theo WAV.
3. Căn cứ: Jaitly & Hinton (2013) VTLP — warp ngẫu nhiên lúc train thay vì ước lượng một α cho mỗi người nói.

## Thứ tự chạy và báo cáo

1. F2 bước 1 (đo phương sai seed) — làm đầu tiên, vì nó quyết định ngưỡng tin cậy cho mọi nhánh khác.
2. F1a → F1b.
3. F3.
4. F2 bước 2–3 trên nền tốt nhất (có thể dùng F1/F3 làm thành viên).
5. Ghép các nhánh qua cổng, refit 20 người nói, chạy `compliance`.

Thêm vào `bai4/si/RESULTS_SI.md` các dòng F1a, F1b, F2-*, F3-* với cùng cột như kế hoạch gốc, cộng cột "độ lệch chuẩn seed".

## Phụ lục · Nhánh không làm và lý do

- Bakis skip-1: không có file nào có số khung < số trạng thái, không file nào dưới 2 khung/trạng thái. Bỏ người nói I thì accuracy không phụ thuộc số khung/trạng thái (82,4% / 82,6% / 79,7%).
- Chuẩn hóa RMS vùng nói, trừ mean C0: trong nhóm trầm, RMS và SNR của file sai và đúng như nhau; tín hiệu đã chuẩn hóa đỉnh trước MFCC.
- Kế thừa "A1 +5 WAV" (R05) và "R02-S1 +2 WAV": đo trên nền V12 vi phạm/lệch phân phối, và nhỏ hơn phương sai khởi tạo (67 file bất đồng).
