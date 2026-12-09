# CODEX PLAN · Bài 4 · Tối ưu nhận dạng 52 từ, KHÔNG phụ thuộc người nói (SI)

Bạn là kỹ sư thực thi. Làm đúng thứ tự các bước dưới đây, không tự thêm phương pháp ngoài danh sách. Mỗi bước có cổng chấp nhận; bước không qua cổng thì ghi kết quả âm vào báo cáo và giữ cấu hình trước đó. Trả lời và ghi chú bằng tiếng Việt, tên hàm/biến bằng tiếng Anh.

## 0. Bối cảnh bắt buộc phải hiểu trước khi code

- Repo gốc: `CK/`. Làm việc trong `bai4/`. Dữ liệu train: `bai4/Dataset_NhanDangTuRoiRac/train/<A..T>/<X>NN.wav` (20 người nói × 52 từ = 1.040 WAV, 16 kHz mono), nhãn trong `TextLabels.docx`.
- Đề bắt buộc: một GMM-HMM cho mỗi từ, **MFCC cố định 39 chiều** (13 + Δ + ΔΔ). Mọi thay đổi phải giữ đúng 39 chiều.
- Điểm thi = accuracy trên tập test của thầy (người nói mới). Lúc thi chỉ được: nạp gói mô hình đã đóng băng → dự đoán → chấm.
- **Baseline SI hợp lệ hiện tại: V10 = 915/1.040 (87,98%)** — `bai4/kien/word_v10.py`, gói `bai4/kien/outputs/v10/`.
  - Nhóm F0 cao `A B C D E F H L P T`: 516/520. Nhóm F0 thấp `G I J K M N O Q R S`: 399/520. 121/125 lỗi nằm ở nhóm F0 thấp. Mọi tối ưu nhắm vào nhóm F0 thấp và không được làm giảm nhóm F0 cao.
- V11, V12, V13 và toàn bộ `bai4/research/` (R01–R07) dùng CMN/KMeans/fMLLR gom theo thư mục người nói ở test hoặc gán một-một từ trong thư mục → **VI PHẠM**. Không dùng lại các con số đó làm baseline. Không sửa thư mục `kien/` và `research/`.

## 1. Quy tắc SI (vi phạm = loại)

1. Dự đoán của một WAV test chỉ được phụ thuộc vào **chính WAV đó** và gói mô hình đã đóng băng.
2. CẤM ở bước suy luận: gom WAV theo thư mục/người nói để tính mean, CMN, KMeans, fMLLR, MAP; thích nghi online theo thứ tự WAV; ràng buộc "mỗi từ xuất hiện một lần"; đọc tên file/nhãn trước khi dự đoán.
3. ĐƯỢC PHÉP ở bước train: dùng nhãn người nói train để chuẩn hóa, gom cụm, MAP, SAT. ĐƯỢC PHÉP ở test: mọi phép tính trên một WAV (VAD, CMN một WAV, VTLN một WAV, bias MAP một WAV, chọn bank theo likelihood một WAV).
4. Mọi hàm suy luận phải có chữ ký `predict_one(wav_path_or_waveform, bundle) -> scores[52]`. Dự đoán theo lô chỉ là vòng lặp gọi `predict_one`.

## 2. Cấu trúc code mới

Tạo thư mục `bai4/si/` (không đụng code cũ, chỉ import):

```
bai4/si/
  si_common.py      # đọc dữ liệu, fold, cache MFCC theo cấu hình front-end, metric, McNemar
  si_frontend.py    # E1: VAD v2 dải hẹp, fmin, delta width, weighted CMN
  si_sat.py         # E2: CMN theo người nói train + bias MAP từng WAV khi test
  si_banks.py       # E3: bank theo nhóm giọng, MAP mean-only, chọn max từng WAV
  si_augment.py     # E4: speed/noise/gain mở rộng
  si_stack.py       # E5: trộn điểm VTLN (V8) + MMI nhẹ (V9)
  si_run.py         # CLI: cache | screen | nested | refit | test | compliance
  test_si.ipynb     # notebook thi: nạp gói, predict_one từng WAV, xuất accuracy + confusion 52×52
  RESULTS_SI.md     # bảng kết quả cập nhật sau mỗi bước
```

Tái sử dụng: `kien/word_audio.py` (đọc WAV, `FeatureConfig`, `extract_waveform_features`, `complete_mfcc`), `kien/word_hmm.py` (`fit_recognizer`, `WordRecognizer`, `HMMConfig`, `EMConfig`), `kien/word_v4.py` (`_augment_train`, `_noise_bank`, `_mix_noise`), `kien/word_v10.py` (`Trial("R3", 2, "split")`, `state_counts`), `kien/word_feature_cache.py` (`normalize(..., "v4")` = weighted CMN 0,5), `kien/word_v5.py` (`warped_features`), `kien/word_v9.py` (MMI). Import bằng `sys.path`, không copy-paste sửa.

Seed cố định 42. Ghi `requirements` nếu thêm thư viện. Cache MFCC theo hash của (cấu hình front-end, danh sách file, phiên bản thư viện) trong `bai4/outputs/si/cache/`.

## 3. E0 · Hạ tầng đánh giá (làm trước mọi tối ưu)

### 3.1 Test tuân thủ `si_run.py compliance --bundle <path>`
Với ≥ 40 WAV lấy ngẫu nhiên từ ≥ 4 người nói:
- (a) điểm khi gọi `predict_one` từng file riêng;
- (b) điểm khi chạy cả lô theo thứ tự xáo trộn (3 seed);
- (c) điểm khi copy từng WAV vào một thư mục tạm chứa đúng 1 file, tên file đổi thành `x.wav`, tên thư mục ngẫu nhiên.
Assert `max |score_a - score_b| < 1e-6` và tương tự cho (c); assert nhãn dự đoán trùng. Fail → dừng, báo lỗi.

### 3.2 Nested speaker-CV
- Outer folds: dùng fold cân bằng nhóm giọng của EDA `AFGN / BHIO / CLJQ / DPKR / ETMS` (mỗi fold 2 F0 cao + 2 F0 thấp). Báo thêm kết quả trên fold cũ `ABPR/DFIL/CNQS/EJMT/GHKO` cho cấu hình cuối để so với V10.
- Inner: trong 16 người nói outer-train, chia 4 inner fold × 4 người nói, mỗi inner fold 2 F0 cao + 2 F0 thấp (cố định bằng seed 42, ghi ra `protocol_si.json`).
- Chọn siêu tham số CHỈ bằng tổng điểm inner; rồi fit trên 16 người nói, chấm outer fold MỘT lần.
- Tái lập V10 trong khung này trước tiên (`E0-V10`). Đây là đối chứng cho mọi bước.

### 3.3 Báo cáo mỗi cấu hình
Accuracy OOF outer gộp; theo fold; theo nhóm F0 cao/thấp; theo người nói (đặc biệt I, K, Q, G, O); Fixed/Broken/Net so với đối chứng; McNemar p (exact binomial trên Fixed/Broken); Top-3/Top-5; ms/WAV từ đọc WAV đến 52 điểm.

### 3.4 Cổng chấp nhận (dùng cho mọi bước E1–E5)
- Net outer > 0 so với đối chứng của bước đó;
- ≥ 3/5 outer fold không giảm;
- nhóm F0 cao không giảm quá 1 WAV;
- test tuân thủ pass;
- hòa → giữ cấu hình đơn giản hơn.
McNemar p chỉ để báo cáo, không dùng làm điều kiện duy nhất.

## 4. E1 · Front-end theo điểm yếu EDA

Sàng lọc từng yếu tố riêng lẻ trên nền V10 (inner), sau đó ghép các yếu tố thắng và chạy outer:

| Yếu tố | Giá trị thử | Lý do từ EDA |
|---|---|---|
| VAD | `adaptive` (V10 hiện tại) / `v2_band` | VAD v2 tính năng lượng dải 150–4000 Hz, trễ kép hi=0,45 lo=0,25, lấp hở 150 ms, lõi ≥ 40 ms, ghép cụm ≤ 250 ms, lề 50 ms (tham số trong `bai4/eda_outputs/eda_summary.json`, code mẫu `vad_v2` trong `eda_b4.ipynb` mục 6). 15 file VAD V10 dài > 1,25× VAD v2 chỉ đúng 66,7%. |
| Mel `fmin` | 0 / 100 / 150 Hz | 34–49% năng lượng nền dưới 150 Hz; K có nhiều file ù nhất. Truyền `fmin` vào `librosa.feature.mfcc`. |
| `delta_width` | 5 / 7 / 9 | Lỗi nằm ở phụ âm biên ngắn (Một/Bốn/Mục, O/To); width 9 = ±4 khung làm mờ biên. |
| `wcmn_strength` trên C1–C12 của từng WAV | 0 / 0,25 / 0,5 / 0,75 | V2 chỉ thử 0,5. |
| CMN một WAV kiểu mean khác 0 (Joshi et al. 2013) | bật/tắt | Trừ mean của WAV rồi cộng lại mean "sạch" ước lượng từ train của nhóm gần nhất (nhóm chọn bằng khoảng cách tới 2 tâm mean-WAV của train). Thử chỉ khi weighted CMN không thắng. |

Mọi biến thể giữ 39 chiều, giữ HMM `Trial("R3", 2, "split")`, EM 60 vòng, sàn phương sai 0,05, augmentation V4-Both. Train và test dùng CÙNG front-end (augmentation đi qua đúng front-end mới).

## 5. E2 · Speaker-adaptive training + bias MAP từng WAV (bước quan trọng nhất)

Ý tưởng: lấy lại lợi ích của CMN theo người nói (EDA: η² người nói 0,30 → ~0 với cmn_spk, +4 điểm thăm dò) mà không gom WAV test.

### Train
1. Với mỗi người nói train `s` và mỗi loại bản sao (gốc, speed0.9, speed1.1, noise, và bản E4 nếu có), tính `mu_s` = mean MFCC tĩnh C0–C12 trên mọi khung tiếng nói của người đó (chỉ bản sao cùng loại). Đặc trưng SAT: `x' = x - [mu_s, 0 (Δ), 0 (ΔΔ)]`.
2. Fit `StandardScaler` và 52 HMM (R3, 2 Gauss, split) trên `x'`.
3. Prior của bias: tập vector `mu_s` của người nói train (chỉ bản gốc) đã đưa qua scaler; fit GMM 2 thành phần, covariance đường chéo, sàn 1e-3 (`sklearn.mixture.GaussianMixture`, seed 42). Lưu vào gói.

### Test (một WAV `X`, hoàn toàn SI)
1. Pass 1: với mỗi thành phần prior `c` (mean `m_c`), chấm 52 HMM trên `X - m_c`; lấy hợp Top-K của hai thành phần (K ∈ {3, 5}).
2. Với mỗi giả thuyết `w` trong Top-K và mỗi `c`: ước lượng bias `b` (13 chiều, chỉ C0–C12) bằng EM, khởi tạo `b = m_c`:
   - E-step: posterior `gamma[t, j, k]` (trạng thái j, thành phần k) của HMM `w` trên `X - b` (dùng `model.score_samples` như `kien/word_v7.py::_joint_posteriors`).
   - M-step (closed form, covariance đường chéo, theo từng chiều d):
     `b_d = ( sum_{t,j,k} gamma * (x_td - mu_jkd) / var_jkd + tau * m_cd / v_cd ) / ( sum_{t,j,k} gamma / var_jkd + tau / v_cd )`
     với `m_c, v_c` là mean/variance của thành phần prior `c`, `tau` là hệ số độ mạnh prior.
   - Lặp `n_iter` vòng.
3. Điểm của `w` = `max_c [ log p(X - b_hat | lambda_w) + log N(b_hat; m_c, v_c / tau) + log pi_c ]`. Các từ ngoài Top-K giữ điểm pass 1 (đảm bảo luôn thấp hơn bằng cách trừ một hằng lớn).
4. Siêu tham số chọn ở inner: `tau ∈ {0,5; 1; 2; 4}`, `K ∈ {3; 5}`, `n_iter ∈ {1; 2; 3}`.
5. Biến thể rẻ để đối chứng: `E2-lite` = chỉ pass 1 (trừ mean của thành phần prior tốt nhất, không EM).

Ghi chú: V7 của Kiên đã thử bias từng WAV nhưng trên mô hình V4 chưa chuẩn hóa người nói, prior 0 một cụm → 0 WAV. E2 khác ở chỗ mô hình được train SAT và prior có 2 cụm theo nhóm giọng.

## 6. E3 · Bank theo nhóm giọng

1. Trên người nói train của mỗi lần fit: KMeans k=2 (seed 42) trên vector mean C1–C12 của từng người nói (bản gốc). Kiểm tra và ghi lại cụm có trùng nhóm F0 không.
2. Mỗi cụm: MAP mean-only từ bộ HMM chung, `tau_map ∈ {20; 50; 100}`, 1 vòng, giữ covariance/weight/transition (như V12 nhưng trên đặc trưng hợp lệ của E1/E2).
3. Suy luận: điểm từng từ = max qua 3 bank (chung + 2 cụm), tính trên một WAV. Nếu dùng E2, bias được ước lượng riêng cho từng bank.
4. So với cùng nền không bank.

## 7. E4 · Tăng cường nhắm nhóm lỗi

Chạy trên cấu hình tốt nhất sau E1–E3. Mỗi thay đổi một lần:
- Speed: {0,9; 1,1} (hiện tại) / {0,85; 0,9; 1,1; 1,2} / {0,9; 1,1; 1,25} (EDA: I, R nói nhanh hệ số 0,70).
- Nhiễu: 20 dB (hiện tại) / ngẫu nhiên {10; 15; 20} dB; thêm biến thể nhiễu nền đã lọc thông thấp < 150 Hz lấy từ đoạn lặng của người nói train khác trong cùng fold.
- Gain jitter: ±10 dB trước VAD (chỉ có ý nghĩa nếu VAD/feature không bất biến biên độ; kiểm tra trước, nếu bất biến thì bỏ).
- Nguồn nhiễu PHẢI là người nói thuộc train của chính lần fit (giữ kiểm tra provenance như `word_v4.py`).
- Theo dõi ngân sách: tổng Gauss/từ; nếu EM có thành phần trọng số ~0 hoặc log-likelihood giảm thì ghi lại.

## 8. E5 · Ghép các cải tiến hợp lệ cũ

Trên cấu hình tốt nhất:
- Trộn điểm với VTLN từng WAV như V8: `score = (1 - w) * base + w * vtln`, `w ∈ {0,2; 0,35; 0,5}`; VTLN dùng `kien/word_v5.py::warped_features`, α ∈ {0,88; 0,92; 0,96; 1,0; 1,04; 1,08; 1,12}, chọn α bằng likelihood Top-3 trên chính WAV.
- MMI nhẹ như V9 (4 vòng, acoustic scale 0,1, smoothing 200) trên WAV gốc. KHÔNG dùng cấu hình fine-tune mạnh của R04 (đã overfit: fold 4 +3 inner, −10 outer).

## 9. E6 · Refit và bàn giao

1. Refit cấu hình thắng trên đủ 20 người nói A–T với cùng seed. Lưu `bai4/outputs/si_final/model.joblib` gồm: thứ tự nhãn, `FeatureConfig`, scaler, HMM từng bank, prior GMM, siêu tham số suy luận, hash mã nguồn.
2. `test_si.ipynb`: kernel mới, nạp gói, duyệt `test/<speaker>/<X>NN.wav`, gọi `predict_one` TỪNG FILE, chỉ đọc nhãn từ tên file SAU khi có dự đoán, xuất `predictions.csv`, accuracy, ma trận nhầm lẫn 52×52 theo thứ tự `TextLabels`.
3. Chạy `si_run.py compliance` trên gói cuối và trên một thư mục giả lập test (copy 2 người nói train, đổi tên thư mục thành `X`, `Y`).
4. Kiểm tra thời gian: ≤ 200 ms/WAV trên CPU laptop.

## 10. Báo cáo `bai4/si/RESULTS_SI.md`

Một bảng duy nhất, mỗi dòng một bước đã chạy:

| Bước | Cấu hình chọn (theo từng outer fold) | Đúng/1.040 | Acc | F0 cao /520 | F0 thấp /520 | I/52 | K/52 | Fixed | Broken | Net | McNemar p | Qua cổng? | ms/WAV |

Thêm một đoạn ngắn cho mỗi bước bị loại: vì sao (số liệu). Không viết câu "cải thiện" nếu không qua cổng.

## 11. Những điều KHÔNG làm

- Không dùng bất kỳ thống kê nào gom từ nhiều WAV test.
- Không chọn siêu tham số trên outer fold; không "nhìn" outer rồi chỉnh lại.
- Không đổi số chiều đặc trưng khác 39; không thêm F0 làm đặc trưng HMM.
- Không chạy lại DTW reranking, state tying, R04 fine-tune, adapter contrastive (đã có kết quả âm/không đáng kể).
- Không sửa `kien/`, `research/`, `eda_b4.ipynb`.
- Không commit dữ liệu WAV hay file cache lớn.
