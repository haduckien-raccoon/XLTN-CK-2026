# CODEX PLAN v1 · Bài 4 · Tối ưu nhận dạng 52 từ không phụ thuộc người nói (SI)

## 0. Bối cảnh

- Baseline SI hợp lệ: **V10 = 915/1.040 (87,98%)** — `bai4/kien/word_v10.py`, `bai4/kien/outputs/v10/`.
- Nhóm F0 cao `ABCDEFHLPT`: 516/520. Nhóm F0 thấp `GIJKMNOQRS`: 399/520, chiếm 121/125 lỗi.
- V11, V12, V13 và `bai4/research/` dùng thống kê gom theo thư mục người nói ở test → vi phạm, không dùng làm baseline.
- Đề cố định MFCC 39 chiều, một GMM-HMM mỗi từ. Không sửa `kien/`, `research/`.

## 1. Quy tắc SI

- Dự đoán của một WAV chỉ phụ thuộc chính WAV đó và gói mô hình đã đóng băng.
- Cấm ở test: CMN/KMeans/fMLLR/MAP gom nhiều WAV, thích nghi theo thứ tự WAV, ràng buộc "mỗi từ một lần", đọc nhãn trước khi dự đoán.
- Được dùng nhãn người nói **train** để chuẩn hóa, gom cụm, MAP, SAT.
- Hàm suy luận: `predict_one(wav, bundle) -> scores[52]`.

## 2. Bảng căn cứ: mỗi bước thử vì sao

| Mã | Vấn đề đo được trên dữ liệu nhóm | Công trình tham khảo | Công trình đó đã chứng minh | Áp dụng ở đây |
|---|---|---|---|---|
| E0a | V1–V10 chọn cấu hình trên chính 5 fold báo cáo; R04 fold 4: inner +3, outer −10 | Cawley & Talbot (2010), *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR 11:2079–2107 | Overfit khi chọn mô hình gây sai lệch cỡ ngang chênh lệch giữa các thuật toán; đánh giá không lồng nhau không tin cậy | Nested speaker-CV |
| E0b | Các mức chênh 2–16 WAV giữa phiên bản | Gillick & Cox (1989), *Some Statistical Issues in the Comparison of Speech Recognition Algorithms*, ICASSP | Kiểm định McNemar là phù hợp nhất cho so sánh thuật toán nhận dạng từ rời | McNemar cho mọi so sánh |
| E1a | 15 file VAD V10 dài > 1,25× VAD v2 của EDA chỉ đúng 66,7% (nhóm khớp 88%) | Lamel, Rabiner, Rosenberg & Wilpon (1981), *An Improved Endpoint Detector for Isolated Word Recognition*, IEEE Trans. ASSP 29(4) | Xác định đúng biên từ là điều kiện để nhận dạng từ rời ổn định | VAD v2 dải 150–4000 Hz của EDA |
| E1b | 34–49% năng lượng nền dưới 150 Hz; K nhiều file ù nhất | Không có paper riêng — căn cứ EDA mục 5 | — | Mel `fmin` 0/100/150 Hz |
| E1c | Lỗi rơi vào phụ âm biên ngắn (Một/Bốn/Mục, O/To); delta width 9 = ±90 ms chưa từng quét | Furui (1986), *Speaker-Independent Isolated Word Recognition Using Dynamic Features of Speech Spectrum*, IEEE Trans. ASSP 34(1) | Thêm đặc trưng động giảm lỗi SI từ 6,2% xuống 2,4% (100 tên thành phố); độ dài cửa sổ trích đặc trưng động là tham số cần chọn theo bài toán | Quét delta width 5/7/9 |
| E1d | `cmvn_utt` làm η² từ còn 0,05; V2 chỉ thử weighted CMN 0,5 | Joshi, Prasad & Umesh (2013), *Modified Cepstral Mean Normalization — Transforming to Utterance Specific Non-Zero Mean*, Interspeech; bản mở rộng CSSP 35(5), 2016 | CMVN thường làm mất thông tin vì ép mọi câu về mean 0; đưa câu về mean riêng hiệu quả với lệnh ngắn một từ | Quét weighted CMN 0–0,75; thử mean khác 0 |
| E2 | η² người nói 0,30 ≈ η² từ 0,38; cmn_spk đưa về ~0 (+4 điểm thăm dò) nhưng vi phạm ở test; V7 bias từng WAV trên mô hình chưa chuẩn hóa = 0 WAV | Anastasakos et al. (1996), *A Compact Model for Speaker-Adaptive Training*, ICSLP; Gales (1998), *Maximum Likelihood Linear Transformations for HMM-Based Speech Recognition*, CSL 12; Chesta, Siohan & Lee (1999), *Maximum A Posteriori Linear Regression for HMM Adaptation*, Eurospeech | SAT tách biến thiên người nói khỏi mô hình, cho mô hình "compact" ít chồng lấn; biến đổi tuyến tính ML dùng được cho SAT; MAPLR (thêm prior) vượt MLLR khi ít dữ liệu thích nghi | Train trên CMN người nói train; test ước lượng bias MAP trên từng WAV |
| E3 | Hai nhóm giọng 10/10 tách rõ theo F0; formant nhóm trầm thấp hơn 10–20% | Vergin, Farhat & O'Shaughnessy (1996), *Robust Gender-Dependent Acoustic-Phonetic Modelling*, ICSLP | Mô hình theo giới tính cải thiện 14% so với hệ SI | Bank theo nhóm giọng, chọn max trên từng WAV |
| E4 | I, R nói nhanh hệ số 0,70 nhưng speed chỉ 0,9/1,1; nhiễu một mức 20 dB | Ko, Peddinti, Povey & Khudanpur (2015), *Audio Augmentation for Speech Recognition*, Interspeech | Speed 0,9/1,0/1,1 cải thiện tương đối trung bình 4,3% trên 4 tác vụ | Mở rộng dải speed, đa mức SNR (dải rộng hơn là giả thuyết, phải đo) |
| E5a | V8 trộn điểm VTLN +6 WAV, oracle 928, chưa ghép vào V10 | Lee & Rose (1998), *A Frequency Warping Approach to Speaker Normalization*, IEEE Trans. SAP 6(1) | Warp tần số giảm WER khoảng 20%, kể cả câu rất ngắn | Ghép V8 lên nền tốt nhất |
| E5b | V9 MMI +2 WAV; R04 fine-tune mạnh overfit | Woodland & Povey (2000), *Large Scale Discriminative Training for Speech Recognition*, ASR2000 | MMIE giảm WER đáng kể so với MLE; cần biến thể chống over-training | Chỉ MMI nhẹ như V9 |

## 3. E0 · Hạ tầng (làm trước)

1. `si_run.py compliance --bundle <path>`: với ≥ 40 WAV của ≥ 4 người nói, so điểm khi (a) chấm từng file, (b) chấm lô xáo trộn 3 seed, (c) copy từng file vào thư mục tạm tên ngẫu nhiên. Sai số > 1e-6 hoặc nhãn khác → dừng.
2. Outer folds cân bằng nhóm giọng `AFGN / BHIO / CLJQ / DPKR / ETMS`; inner 4 fold × 4 người nói (2 cao + 2 trầm), seed 42, ghi `protocol_si.json`. Báo thêm fold cũ `ABPR/DFIL/CNQS/EJMT/GHKO` cho cấu hình cuối.
3. Tái lập V10 trong khung này (`E0-V10`) làm đối chứng.
4. Mỗi cấu hình báo: accuracy OOF, theo fold, theo nhóm cao/trầm, theo I/K/Q/G/O, Fixed/Broken/Net, McNemar p, Top-3/5, ms/WAV.
5. Cổng chấp nhận: Net outer > 0; ≥ 3/5 outer fold không giảm; nhóm cao giảm ≤ 1 WAV; compliance pass; hòa → chọn đơn giản hơn.

## 4. Đặc tả thực thi

Code mới trong `bai4/si/` (`si_common.py, si_frontend.py, si_sat.py, si_banks.py, si_augment.py, si_stack.py, si_run.py, test_si.ipynb, RESULTS_SI.md`). Import lại `kien/word_audio.py`, `word_hmm.py`, `word_v4.py`, `word_v5.py`, `word_v9.py`, `word_v10.py`, `word_feature_cache.py`. HMM giữ `Trial("R3", 2, "split")`, EM 60 vòng, sàn phương sai 0,05. Cache MFCC theo hash cấu hình.

**E1.** Sàng lọc từng yếu tố trên nền V10 ở inner, ghép yếu tố thắng rồi chạy outer: VAD `adaptive`/`v2_band` (tham số trong `eda_outputs/eda_summary.json`, code `vad_v2` trong `eda_b4.ipynb` mục 6); `fmin` 0/100/150; `delta_width` 5/7/9; weighted CMN 0/0,25/0,5/0,75; CMN mean khác 0 chỉ thử khi weighted CMN không thắng. Augmentation phải đi qua cùng front-end.

**E2.**
- Train: với mỗi người nói train và mỗi loại bản sao, `mu_s` = mean C0–C12; `x' = x − [mu_s, 0, 0]`. Fit scaler + 52 HMM trên `x'`. Prior bias = GMM 2 thành phần (đường chéo, seed 42) trên `mu_s` bản gốc đã scale.
- Test một WAV `X`: pass 1 chấm 52 từ trên `X − m_c` cho từng thành phần `c`, lấy hợp Top-K. Với mỗi từ trong Top-K và mỗi `c`, EM ước lượng `b`:
  `b_d = (Σ γ (x_td − μ_jkd)/σ²_jkd + τ m_cd / v_cd) / (Σ γ / σ²_jkd + τ / v_cd)`, γ lấy như `kien/word_v7.py::_joint_posteriors`.
  Điểm = `max_c [log p(X − b̂ | λ_w) + log N(b̂; m_c, v_c/τ) + log π_c]`.
- Inner chọn `τ ∈ {0,5; 1; 2; 4}`, `K ∈ {3; 5}`, `n_iter ∈ {1; 2; 3}`. Đối chứng `E2-lite` = chỉ pass 1.

**E3.** KMeans k=2 trên mean C1–C12 của người nói train (ghi lại có trùng nhóm F0 không); MAP mean-only từ bank chung `τ_map ∈ {20; 50; 100}`; điểm = max qua 3 bank trên từng WAV. Nếu có E2 thì bias ước lượng riêng từng bank.

**E4.** Mỗi lần đổi một yếu tố: speed `{0,9;1,1}` / `{0,85;0,9;1,1;1,2}` / `{0,9;1,1;1,25}`; nhiễu 20 dB / `{10;15;20}` dB + nhiễu lọc dưới 150 Hz. Nguồn nhiễu chỉ từ người nói train của chính lần fit.

**E5.** Trộn VTLN như V8 `w ∈ {0,2; 0,35; 0,5}`, α ∈ {0,88 … 1,12} chọn theo likelihood Top-3 của chính WAV; MMI như V9 (4 vòng, acoustic scale 0,1, smoothing 200).

**E6.** Refit 20 người nói, lưu `bai4/outputs/si_final/model.joblib` (nhãn, FeatureConfig, scaler, bank, prior, siêu tham số, hash mã); `test_si.ipynb` gọi `predict_one` từng file, đọc nhãn sau khi dự đoán, xuất accuracy + confusion 52×52; chạy compliance.

## 5. Báo cáo `bai4/si/RESULTS_SI.md`

| Bước | Cấu hình chọn | Đúng/1.040 | Acc | F0 cao/520 | F0 trầm/520 | I/52 | K/52 | Fixed | Broken | Net | McNemar p | Qua cổng | ms/WAV |

Bước bị loại: một dòng lý do bằng số liệu.

## 6. Không làm

Không gom thống kê nhiều WAV test; không chọn siêu tham số trên outer; không đổi khác 39 chiều; không chạy lại DTW rerank, state tying, fine-tune R04, adapter contrastive; không sửa `kien/`, `research/`, `eda_b4.ipynb`; không commit WAV/cache.
