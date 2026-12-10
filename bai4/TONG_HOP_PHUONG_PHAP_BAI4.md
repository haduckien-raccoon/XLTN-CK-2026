# Tổng hợp & Đối chiếu Các Phương pháp Giải quyết Bài 4 (Nhóm 12)

> **Mục đích tài liệu:** Thống kê đầy đủ, có đối soát trực tiếp từ mã nguồn và kết quả thực nghiệm của cả 3 nhánh trong `bai4/` (`kien/`, `nhi/`, `research/`) để các thành viên trong nhóm đọc, thống nhất phương án chốt đi thi và trích số liệu vào quyển báo cáo (tối đa 20 trang) cũng như slide bảo vệ.

---

## 1. Đối chiếu Yêu cầu Đề bài (Bài 3 & Bài 4) và Tiêu chuẩn Không phụ thuộc Người nói (SI)

Căn cứ trực tiếp tài liệu đề thi [K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx](../require4teacher/K23KTMT_Y%C3%AAu%20c%E1%BA%A7u%20b%C3%A0i%20thi%20CK_Ph%C3%A2n%20t%C3%ADch%20ph%E1%BB%95%20v%C3%A0%20nh%E1%BA%ADn%20d%E1%BA%A1ng%20ti%E1%BA%BFng%20n%C3%B3i.docx):

### 1.1. Các ràng buộc bắt buộc của Bài 3 và Bài 4
| Hạng mục | Yêu cầu trong đề Bài 3 (5 nguyên âm) | Yêu cầu mở rộng cho Bài 4 (52 từ đơn rời rạc · 30% điểm) |
| --- | --- | --- |
| **Bản chất bài toán** | Nhận dạng nguyên âm **không phụ thuộc người nói** (Speaker-Independent — SI) dùng MFCC và HMM | Nhận dạng tiếng nói rời rạc **không phụ thuộc người nói** (SI) dùng MFCC và HMM |
| **Dữ liệu huấn luyện** | 28 người × 5 nguyên âm = 140 WAV | 20 người nói `A–T` × 52 từ = **1.040 WAV**, kèm bảng nhãn `TextLabels.docx` (`VC001–VC052`) |
| **Dữ liệu kiểm thử** | 14 người × 5 nguyên âm = 70 WAV (giọng mới) | Cấu trúc giống tập huấn luyện, **giảng viên cung cấp đầu buổi thi** để chạy và báo cáo tại chỗ |
| **Đặc trưng (`N_MFCC`)** | Thử `13, 26, 39` (thêm $\Delta$, $\Delta\Delta$) | **Chọn cố định `39` chiều** (13 tĩnh + 13 $\Delta$ + 13 $\Delta\Delta$) |
| **Số trạng thái (`nStates`)** | Thử `3, 4, 5` | Thay đổi trong một dải phù hợp — **thường tỉ lệ thuận với số âm vị của từ** |
| **Số Gaussian (`nMixes`)** | Thử `1, 2, 3` | **Thử từ `1` đến `3`** phân phối Gauss mỗi trạng thái |
| **Đánh giá & Chọn mô hình** | Validation set hoặc $k$-fold CV (chia theo người nói); báo cáo bảng accuracy (%) theo bộ siêu tham số; vẽ đường cong **log-likelihood EM** qua các vòng lặp cho từng lớp | Tương tự Bài 3; **bắt buộc huấn luyện lại (re-train)** cấu hình tối ưu trên toàn bộ tập train 20 người nói trước khi kiểm thử |
| **Đầu ra bắt buộc** | Dự đoán từng file (đọc nhãn tên file sau dự đoán), Accuracy (%), Ma trận nhầm lẫn 5×5 | Dự đoán từng file test, bảng Accuracy (%) theo siêu tham số trên CV, log-likelihood EM, Accuracy (%) và **Ma trận nhầm lẫn 52×52** |
| **Tài liệu nền của đề** | [3] Lê Vũ Công Hòa và cộng sự, CITA 2017; [4] Ninh Khánh Duy & Nguyễn Bình Thiên, CITA 2021 | [3] Lê Vũ Công Hòa và cộng sự, CITA 2017 |

### 1.2. Quy tắc Phân loại Tuân thủ "Không phụ thuộc Người nói (SI)" ở Test

Để tránh nhầm lẫn khi báo cáo, tài liệu này phân loại mọi phương pháp theo **4 mức tuân thủ** rất rõ ràng:

| Ký hiệu | Mức độ tuân thủ | Định nghĩa kỹ thuật ở pha suy luận (Test) |
| :---: | --- | --- |
| **✅ ĐẠT CHUẨN 100%** | Thỏa mãn **cả SI lẫn mọi ràng buộc đề Bài 4** | Suy luận độc lập **từng WAV một** (`predict_one(wav, bundle)`): kết quả không đổi khi chạy đơn lẻ, xáo thứ tự lô, đổi tên file hay đổi thư mục; không dùng nhãn người nói ở test; giữ cố định **39 chiều MFCC**, **GMM–HMM**, `nMixes ∈ {1,2,3}`. *(Lưu ý: được phép dùng nhãn người nói **trong tập train** để chia CV, phân cụm train, hoặc học prior/SAT train).* |
| **🟡 ĐẠT SI · LỆCH THAM SỐ / MỞ RỘNG** | **Thỏa mãn SI** (độc lập từng WAV, không dùng nhãn người nói), nhưng khác phạm vi đề | Gồm 2 trường hợp: (a) Đổi số chiều MFCC hoặc số Gaussian ra ngoài đề (ví dụ 30 chiều MFCC, `M=4` ở `nhi/train.ipynb`); hoặc (b) Mở rộng thêm mô-đun mạng nơ-ron ngoài GMM–HMM thuần (`R07`, `R08` chế độ Inductive). |
| **🟠 ONLINE (PHỤ THUỘC LỊCH SỬ SPEAKER)** | **Không đạt SI thuần túy** | Tích lũy thống kê CMN / fMLLR theo thứ tự đến của các WAV thuộc **cùng một người nói** (Online prefix). Kết quả thay đổi theo thứ tự WAV và đòi hỏi biết WAV nào thuộc cùng người nói. |
| **❌ VI PHẠM SI** | **Không được dùng làm kết quả SI chính** | Gom toàn bộ các WAV trong cùng **thư mục người nói ở test** để tính CMN / thích nghi fMLLR (**Batch**, V11, V12, R01–R06 Batch), hoặc dùng thêm giả định ràng buộc toàn thư mục **"mỗi từ xuất hiện tối đa 1 lần"** (V13 gán 1-1). Chỉ được trình bày dưới dạng nghiên cứu mở rộng / nếu giảng viên xác nhận cho phép ở buổi thi. |

---

## 2. Bức tranh Tổng thể & Lộ trình Tiến hóa Toàn Nhóm

### 2.1. Phát hiện cốt lõi từ EDA (`bai4/eda_b4.ipynb`, `eda_outputs/eda_summary.json`)
- Tập train gồm **20 người nói × 52 từ = 1.040 WAV** (16 kHz, mono, 16-bit), tách cực rõ thành **2 nhóm giọng theo $F_0$** (ngưỡng ~165 Hz):
  - **10 người giọng $F_0$ cao:** `A, B, C, D, E, F, H, L, P, T` (520 WAV).
  - **10 người giọng $F_0$ trầm:** `G, I, J, K, M, N, O, Q, R, S` (520 WAV).
- **Nút thắt thực sự của Bài 4 nằm ở nhóm giọng trầm (đặc biệt là người nói `I` và `K`)**:
  - Ở mốc khởi đầu **V0**, nhóm $F_0$ cao đã đạt **98,27% (511/520)**, trong khi nhóm $F_0$ trầm chỉ đạt **50,96% (265/520)** (`I` = 11/52, `K` = 17/52).
  - Biến thiên theo người nói trên MFCC gần ngang biến thiên theo từ ($\eta^2_{\text{speaker}} \approx 0{,}30$ so với $\eta^2_{\text{word}} \approx 0{,}38$); 34–49% năng lượng nền tập trung dưới 150 Hz; người nói `I`, `R` nói nhanh (~0,70× trung bình); formant nhóm trầm thấp hơn nhóm cao 10–20%.

### 2.2. Lưu ý cực kỳ quan trọng về Hệ quy chiếu Đánh giá (3 bộ Split khác nhau)
Khi so sánh số liệu giữa các thành viên, **phải đặt đúng cùng hệ quy chiếu split**:
1. **Split 5-fold cũ (`ABPR / DFIL / CNQS / EJMT / GHKO`, seed 42, 1.040 WAV):** Dùng xuyên suốt trong `kien/` (V0–V10), lịch sử V11–V13 và `research/` (R01–R08, FINAL).
2. **Split Nested 5-fold cân bằng $F_0$ (`AFGN / BHIO / CLJQ / DPKR / ETMS`, seed 42, 1.040 WAV — mỗi fold 2 giọng cao + 2 giọng trầm, chọn siêu tham số trên 4 inner folds):** Dùng trong `nhi/` **SI v14** (Kế hoạch v1 & v2). Cùng một mô hình **V10** đạt **87,98% (915/1.040)** trên fold cũ nhưng đạt **87,12% (906/1.040)** trên fold cân bằng $F_0$ (chênh 9 WAV do phân bổ người nói khó giữa các fold).
3. **Split của Nhi gốc (`nhi/train.ipynb`):** Giữ riêng 4 người `A, K, L, M` (208 WAV) làm internal test; 16 người còn lại (832 WAV) chạy **4-fold GroupKFold** (`BCGS / JNPR / DFIT / EHOQ`).

### 2.3. Sơ đồ Tiến hóa Tổng thể các Nhánh Bài 4

```mermaid
flowchart TD
    EDA["EDA Bài 4 · 1.040 WAV · 20 người (10 F0 cao / 10 F0 trầm)"]

    subgraph KIEN["Nhánh 1 · kien/ (Hà Đức Kiên) · Fold cũ 1.040 WAV"]
        V0["V0 Baseline · 74,62% (776) ✅"]
        V1["V1 Adaptive VAD · 78,94% (821) ✅"]
        V2["V2-C Weighted CMN 0.5 · 81,73% (850) ✅"]
        V3["V3 EM60 + VarFloor 0.05 + 7x2 · 82,60% (859) ✅"]
        V4["V4-Both Speed + Noise Aug · 86,44% (899) ✅"]
        V5["V5 VTLN đơn lẻ · 86,06% (895) ✅"]
        V6["V6 Spectral Sub · 85,96% (894) ✅"]
        V7["V7 Per-WAV fMLLR · 86,44% (899) ✅"]
        V8["V8 Score Fusion V4+V5 · 87,02% (905) ✅"]
        V9["V9 Discriminative MMI-EBW · 86,63% (901) ✅"]
        V10["V10 Per-word R3 States + Split · 87,98% (915) ✅"]
        V11["Lịch sử V11 Folder CMN · 90,19% (938) ❌"]
        V12["Lịch sử V12 MAP 3-Bank · 90,48% (941) ❌"]
        V13["Lịch sử V13 Gán 1-1 · 96,15% (1.000) ❌"]

        V0 --> V1 --> V2 --> V3 --> V4
        V4 --> V5
        V4 --> V6
        V4 --> V7
        V4 --> V8
        V4 --> V9
        V4 --> V10
        V10 -.-> V11 -.-> V12 -.-> V13
    end

    subgraph NHI_SI["Nhánh 2B · nhi/ SI v14 (Nested Fold cân bằng F0)"]
        E0["E0-V10 Đối chứng · 87,12% (906) ✅"]
        E1["E1 Frontend · 87,60% (911) ✅"]
        E4["E4 Speed+Multi-SNR Aug · 87,98% (915) ✅"]
        E5a["E5a + VTLN Score Fusion · 88,37% (919) ✅ 🏆"]
        F1b["F1b/E1 Sil-Word-Sil EM10 · 87,69% (912) ✅"]
        F2["F2-chốt LSE 2-Member · 87,98% (915) ✅"]

        E0 --> E1 --> E4 --> E5a
        E1 --> F1b --> F2
    end

    subgraph NHI_ORIG["Nhánh 2A · nhi/ Độc lập (Dev 832 / Test 208)"]
        NB["Baseline · Dev 67,79% / Test 79,81% ✅"]
        NNC["Nâng cao (30D, RS-VAD, CMN, M=4) · Dev 76,92% / Test 82,69% 🟡"]
        NCT["Cải tiến A (Spectral Warp) · Dev 79,09% / Test 83,65% 🟡"]
        NB --> NNC --> NCT
    end

    subgraph RES["Nhánh 3 · research/ (Biện Cao Cường) · Trên nền V12"]
        R_IND["Inductive (SI): V12 83,46% → R08 83,75% 🟡 → R05-A1 83,94% ✅"]
        R_ONL["Online: V12 89,33% → R05-B2 89,81% / T4 89,90% 🟠"]
        R_BAT["Batch: V12 90,48% → R02-S1/R03-D4 90,67% → R05-B3 92,21% → F3/F5 92,60% / F-sel 92,98% ❌"]
    end

    EDA --> V0
    EDA --> NB
    V10 --> E0
    V12 --> R_IND
    V12 --> R_ONL
    V12 --> R_BAT
```

---

## 3. Bảng Tổng hợp Toàn bộ Các Phương pháp Tiếp cận Bài 4

### 3.1. Nhánh 1 — `bai4/kien/` (Hà Đức Kiên · V0 → V10 và Lịch sử V11–V13)

*Hệ quy chiếu chung:* 5-fold GroupKFold theo người nói `ABPR / DFIL / CNQS / EJMT / GHKO` (seed 42, 1.040 WAV, 52 từ, 39 chiều MFCC). Mọi số liệu F0 cao/trầm và I/K đều được xác minh trực tiếp từ `bai4/kien/outputs/*/validation_predictions.csv` và `validation_summary.json`.

| Phiên bản & Mã nguồn | Kỹ thuật áp dụng & Điểm cải tiến so với mốc trước | Tài liệu / Paper tham khảo | Kết quả CV (Đúng/1.040 · Acc) | Chênh lệch & Fixed/Broken | F0 cao /520 · F0 trầm /520 · (I, K /52) | Tuân thủ đề & SI |
| --- | --- | --- | ---: | --- | --- | :---: |
| **V0 · Baseline** ([train.py](kien/train.py), [word_audio.py](kien/word_audio.py), [word_hmm.py](kien/word_hmm.py)) | `librosa.effects.trim` (30 dB, margin 30 ms), pre-emphasis 0,97, MFCC 39 (25/10 ms, 40 Mel, Δ width 9), `StandardScaler` toàn cục theo fold, GMM–HMM trái→phải, grid `S∈{3,5,7} × M∈{1,2,3}`, chọn **7×3**, EM 30 vòng | Lê Vũ Công Hòa et al. (CITA 2017) [3]; Rabiner (1989); Davis & Mermelstein (1980) | **776/1.040 · 74,62%** *(tốt nhất trong 9 cấu hình: 3×1=47,40% → 7×3=74,62%)* | Mốc gốc | **511** (98,27%) · **265** (50,96%) · (I=11, K=17) | **✅ ĐẠT CHUẨN 100%** |
| **V1 · Adaptive VAD** ([word_v1.py](kien/word_v1.py), [train_v1.ipynb](kien/train_v1.ipynb)) | Thay `trim` cố định bằng **Adaptive RMS VAD**: làm trơn median 5 khung, ước lượng nền nhiễu nội suy từ 150 ms hai đầu (phân vị 35%), 2 ngưỡng (`+12/+7 dB`), gộp ngắt ≤120 ms, lọc xung nhiễu ≥30 ms; giữ 7×3 | Lamel, Rabiner, Rosenberg & Wilpon (IEEE ASSP, 1981); slide Chapter 6 | **821/1.040 · 78,94%** | **+4,33 pp (+45 WAV)** vs V0 *(108 fixed / 63 broken)* | **511** (98,27%) · **310** (59,62%) · (I=8, K=22) | **✅ ĐẠT CHUẨN 100%** |
| **V2 · Log-Energy & Weighted CMN** ([word_v2.py](kien/word_v2.py), [train_v2.ipynb](kien/train_v2.ipynb)) | Thử 3 biến thể trên nền V1 (7×3): **V2-E** thay C0 bằng log-energy; **V2-C** giữ C0, áp **Weighted CMN** (strength 0,5) trên C1–C12 tĩnh với trọng số khung $1 + 2\|\Delta c_t\|/\max$ ưu tiên khung biến đổi nhanh; **V2-EC** kết hợp cả hai | Lê Vũ Công Hòa et al. (CITA 2017, §4.2); **Lüke & Schnell (NAG/DAGA 2009)** *(weighted CMN)* | **V2-C: 850/1.040 · 81,73%** *(V2-E: 80,00% [832]; V2-EC: 81,44% [847])* | **+2,79 pp (+29 WAV)** vs V1 *(57 fixed / 28 broken)* | **514** (98,85%) · **336** (64,62%) · (I=8, K=27) | **✅ ĐẠT CHUẨN 100%** |
| **V3 · EM, Variance Floor & Grid 6–8×1–3** ([word_v3.py](kien/word_v3.py), [train_v3.ipynb](kien/train_v3.ipynb)) | Trên nền V2-C: tăng EM 30→60 vòng (`V3-EM`), thêm **sàn phương sai `0,05`** (`FlooredGMMHMM`, `V3-Floor`), so sánh chấm forward mọi trạng thái vs bắt buộc kết thúc ở trạng thái cuối (`-End`), quét lại `S∈{6,7,8} × M∈{1,2,3}` → chọn **7×2 + Floor 0,05 + EM 60** | Rabiner (1989); thực nghiệm chính quy hóa phương sai GMM–HMM | **859/1.040 · 82,60%** *(V3-Floor 7×3=82,21% [855]; 6×2=82,40% [857]; 8×2=81,44%)* | **+0,87 pp (+9 WAV)** vs V2-C *(40 fixed / 31 broken)* | **509** (97,88%) · **350** (67,31%) · (I=12, K=29) | **✅ ĐẠT CHUẨN 100%** |
| **V4 · Data Augmentation (Speed + Noise)** ([word_v4.py](kien/word_v4.py), [train_v4.ipynb](kien/train_v4.ipynb)) | Chỉ tăng cường tập train (4× dữ liệu, 3.328 chuỗi/fold): **V4-Speed** resample `0,9×` và `1,1×`; **V4-Noise** trộn đoạn nền 300 ms từ **người nói khác thuộc chính fold train** (kiểm soát provenance) ở **SNR 20 dB**; **V4-Both** kết hợp cả hai | **Ko, Peddinti, Povey & Khudanpur (Interspeech 2015)** *(speed perturbation)*; **Ko et al. (ICASSP 2017)** *(noise augmentation)* | **V4-Both: 899/1.040 · 86,44%** *(V4-Speed: 85,38% [888]; V4-Noise: 83,08% [864])* | **+3,85 pp (+40 WAV)** vs V3 *(64 fixed / 24 broken)* | **516** (99,23%) · **383** (73,65%) · (I=16, K=33) | **✅ ĐẠT CHUẨN 100%** |
| **V5 · Per-WAV VTLN** ([word_v5.py](kien/word_v5.py), [train_v5.ipynb](kien/train_v5.ipynb)) | Uốn trục tần số Mel tuyến tính 3 đoạn $\alpha \in \{0{,}90; 0{,}95; 1{,}00; 1{,}05; 1{,}10\}$ dùng pilot HMM (1 Gauss) + top-3 giả thuyết + phạt prior quanh $\alpha=1$ (`0,15`); huấn luyện HMM VTLN riêng; so sánh V5-VTLN & V5-Mix | **Lee & Rose (IEEE Trans. SAP 1998)**; **Kaldi VTLN feature docs** | **V5-VTLN: 895/1.040 · 86,06%** *(V5-Mix: 85,96% [894] → giữ V4=899)* | **−0,38 pp (−4 WAV)** vs V4 *(29 fixed / 33 broken)* | **514** (98,85%) · **381** (73,27%) · (I=16, K=33) | **✅ ĐẠT CHUẨN 100%** *(nhưng âm tính khi đứng riêng)* |
| **V6 · Per-WAV Spectral Subtraction** ([word_v6.py](kien/word_v6.py), [train_v6.ipynb](kien/train_v6.ipynb)) | Ước lượng phổ nhiễu trung vị từ tối đa 200 ms hai đầu ngoài biên VAD (cách 40 ms) của chính WAV đó, trừ phổ giới hạn sàn công suất `0,40` trước lọc Mel | **Vanderreydt & Demuynck (Computer Speech & Language, 2024)** *(cảm hứng bù kênh phổ)* | **V6-A: 894/1.040 · 85,96%** | **−0,48 pp (−5 WAV)** vs V4 *(12 fixed / 17 broken)* | **517** (99,42%) · **377** (72,50%) · (I=16, K=35) | **✅ ĐẠT CHUẨN 100%** *(âm tính)* |
| **V7 · Per-WAV Offset-Only fMLLR** ([word_v7.py](kien/word_v7.py), [train_v7.ipynb](kien/train_v7.ipynb)) | Chấm 2 lượt trên từng WAV: lượt 1 tính hậu nghiệm GMM-HMM → ước lượng vector dịch 12 chiều cho C1–C12 với co rút prior $T/(T+48)$ và chặn `±0,40σ`; thử Top-1, Top-3 và Top-3 có cổng `tanh(margin)` | **Kaldi fMLLR (`fmllr-diag-gmm`)**; VietMed (LREC-COLING 2024); Ankita et al. (Interspeech 2025) | **V7-Top3-Gated: 899/1.040 · 86,44%** *(V7-Top1 & Top3: 86,35% [898])* | **0,00 pp (0 WAV)** vs V4 *(Top3: 2 fixed / 3 broken)* | **516** (99,23%) · **383** (73,65%) · (I=16, K=33) | **✅ ĐẠT CHUẨN 100%** *(không cải thiện trên 1 WAV)* |
| **V8 · Score Fusion (V4 + V5-VTLN)** ([word_v8.py](kien/word_v8.py), [train_v8.ipynb](kien/train_v8.ipynb)) | Nội suy tuyến tính log-likelihood/khung của 2 hệ HMM độc lập: $(1-\lambda)\ell_4/T_4 + \lambda\ell_5/T_5$, quét $\lambda \in [0, 1]$, chọn $\lambda = 0{,}35$ (mốc cố định trước $\lambda=0{,}20$ đạt 900) | **Yang et al. (ICASSP 2016)**; **Han et al. (Interspeech 2024)**; **Bayoumi et al. (2025)** | **V8-0.35: 905/1.040 · 87,02%** *(Oracle V4∪V5 = 928/1.040; 94 file bất đồng)* | **+0,58 pp (+6 WAV)** vs V4 *(16 fixed / 10 broken)* | **516** (99,23%) · **389** (74,81%) · (I=17, K=33) | **✅ ĐẠT CHUẨN 100%** |
| **V9 · Discriminative MMI (EBW)** ([word_v9.py](kien/word_v9.py), [train_v9.ipynb](kien/train_v9.ipynb)) | Huấn luyện phân biệt **Maximum Mutual Information** (mẫu số đủ 52 từ, $\kappa=0{,}10$) cập nhật mean & variance bằng **Extended Baum–Welch** ($D = 200 + 2\gamma_{\text{den}}$, 1–4 vòng) từ khởi tạo V4-Both; thử `Orig` vs `Speed` | **Woodland & Povey (NIST ASR 2000)**; **Radha & Bansal (2022, §4.2.1)**; **Kaldi `train_mmi.sh`** | **V9-Orig-4: 901/1.040 · 86,63%** *(V9-Speed-4 cũng 901 nhưng 4 fixed / 2 broken)* | **+0,19 pp (+2 WAV)** vs V4 *(2 fixed / 0 broken)* | **516** (99,23%) · **385** (74,04%) · (I=16, K=33) | **✅ ĐẠT CHUẨN 100%** |
| **V10 · Per-Word States theo Âm vị** ([word_v10.py](kien/word_v10.py), [word_lexicon.py](kien/word_lexicon.py), [train_v10.ipynb](kien/train_v10.ipynb)) | Lưới quy tắc số trạng thái theo số âm vị `R0–R6` (chặn $[3, \lfloor T_{\min}/2\rfloor]$) × `M∈{1,2,3}` × khởi tạo `kmeans/split` × transition cố định/theo độ dài → chọn **`R3 = 3n+4`** (7–16 trạng thái, TB 11,31) + **M=2** + **`split` (±0,2σ)**, 0 thành phần trọng số thấp | Đề Bài 4 (*nStates tỉ lệ thuận số âm vị*); phân tích âm tiết `LEX_TXT` từ EDA | **915/1.040 · 87,98%** *(R3-M2-kmeans: 87,79% [913]; R5(10)-M2: 87,60% [911]; suy luận ~24 ms/WAV)* | **+1,54 pp (+16 WAV)** vs V4 *(39 fixed / 23 broken; McNemar p=0,0559)* | **516** (99,23%) · **399** (76,73%) · (I=17, K=37) | **✅ ĐẠT CHUẨN 100% · MỐC SI CHUẨN CỦA `kien/`** |
| *V11 (Lịch sử — đã gỡ khỏi nhánh chính)* *(git `bf3ef73~1`)* | Giữ HMM V10 (`R3-M2-split`), thay weighted CMN từng WAV bằng **CMN 39 chiều theo thư mục người nói (`N1`)**, cần tối thiểu 5 WAV/thư mục | Chuẩn hóa kênh theo người nói (Speaker-level CMN) | *938/1.040 · 90,19%* | *+2,21 pp (+23 WAV) vs V10* | *(Không còn dùng trong nhánh SI)* | **❌ VI PHẠM SI** *(gom WAV theo thư mục người nói ở test)* |
| *V12 (Lịch sử — nền của `research/`)* *(git `bf3ef73~1`, [v12.py](research/v12.py))* | V11 + KMeans 2 cụm trên mean C1–C12 train + **MAP mean-only ($\tau=50$, 1 vòng)** tạo 3 bank (Global + Cluster 0 + Cluster 1) + quy tắc **D1** (max log-likelihood qua 3 bank) | Gauvain & Lee (IEEE SAP 1994) *(MAP)*; Speaker clustering | *Batch: 941/1.040 · 90,48%* *(Inductive đơn WAV rớt xuống **83,46% [868]**!)* | *+0,29 pp (+3 WAV) vs V11 (11 fixed / 8 broken)* | *Batch: I=22, K=37 · Inductive: I=13, K=28* | **❌ VI PHẠM SI ở Batch** *(chỉ Inductive là SI nhưng chỉ đạt 83,46%)* |
| *V13 (Lịch sử — đã gỡ khỏi nhánh chính)* *(git `bf3ef73~1`)* | V11/V12 + giải bài toán **gán 1-1 (Linear Sum Assignment)** với giả định mỗi từ xuất hiện tối đa 1 lần trong thư mục 52 WAV của mỗi người nói | Hungarian Algorithm / Bipartite matching | *Gán 1-1: 1.000/1.040 · 96,15%* *(Argmax gốc: 938/1.040 · 90,19%)* | *+5,96 pp (+62 WAV) nhờ ràng buộc 1-1* | *(Chỉ chạy được khi biết thư mục có đúng tập từ không lặp)* | **❌ VI PHẠM NGHIÊM TRỌNG SI** *(ràng buộc toàn bộ thư mục test)* |

---

### 3.2. Nhánh 2A — `bai4/nhi/` Pipeline Độc lập của Nhi ([train.ipynb](nhi/train.ipynb), [test.ipynb](nhi/test.ipynb), [nhi_utils.py](nhi/nhi_utils.py))

*Hệ quy chiếu riêng:* Tách riêng 4 người nói cân bằng $F_0$ (`A, K, L, M` — 208 WAV) làm **Internal Test** (chấm 1 lần duy nhất); 16 người còn lại (**832 WAV**) đánh giá bằng **4-fold GroupKFold** (`BCGS / JNPR / DFIT / EHOQ`). **Hoàn toàn không dùng nhãn người nói ở test (100% SI)**, mọi chuẩn hóa tính trên từng utterance.

| Giai đoạn / Cấu hình | Kỹ thuật áp dụng & Điểm cải tiến | Tài liệu / Paper tham khảo | Kết quả Dev 4-fold (/832) | Kết quả Test nội bộ (/208 · A,K,L,M) | Chênh lệch & Nhận xét trực quan | Tuân thủ đề & SI |
| --- | --- | --- | ---: | ---: | --- | :---: |
| **Baseline (Nhi)** | Giống V0: MFCC 39 (13+Δ+ΔΔ), VAD `trim` 30 dB, không CMN, `StandardScaler` toàn cục, `S=7, M=3`, EM 30 vòng | Rabiner (1989); Davis & Mermelstein (1980); Lê Vũ Công Hòa et al. (CITA 2017) | **67,79% (564/832)** *(std_fold 7,81)* | **79,81% (166/208)** *(A=98,1 · K=44,2 · L=100 · M=76,9)* | Mốc đối chứng của nhánh Nhi | **✅ ĐẠT CHUẨN 100%** |
| **Grid 6.1–6.4 · Số hệ số MFCC** | Grid `S∈{3..13}` (giữ 7), `M∈{1..4}` (giữ 3), khung/hop (giữ 25/10 ms), đổi số MFCC tĩnh sang **`n_mfcc=10` (30 chiều)** | Phân tích đặc trưng MFCC | **68,87% (573/832)** *(std_fold 6,93)* | — | +1,08 pp (+9 WAV) so với Baseline | **🟡 Đạt SI · Lệch `N_MFCC=30`** *(đề cố định 39)* |
| **Grid 6.5 · VAD Rabiner–Sambur** | Tự cài **VAD Rabiner–Sambur (`rs`)**: ước lượng nền từ 10% khung yếu nhất của chính file, 2 ngưỡng năng lượng `ITU/ITL (+14/+6 dB)` + mở rộng biên bằng **ZCR** để giữ phụ âm xát `/s, x, h/` | **Rabiner & Sambur (Bell Syst. Tech. J., 1975)** | **73,92% (615/832)** *(std_fold 6,77)* | — | **+5,05 pp (+42 WAV)** — bước nhảy lớn nhất trong phần Nâng cao | **🟡 Đạt SI · Lệch `N_MFCC=30`** |
| **Grid 6.6 · Utterance CMN** | Thêm chuẩn hóa **CMN theo từng utterance** (trừ trung bình theo thời gian của chính WAV) | **Viikki & Laurila (Speech Communication, 1998)** | **76,68% (638/832)** *(std_fold 5,29)* | — | **+2,76 pp (+23 WAV)**, giảm mạnh phương sai giữa các fold | **🟡 Đạt SI · Lệch `N_MFCC=30`** |
| **V2 · Cuối phần Nâng cao (Grid 6.7)** | Re-grid `(S, M)` sau khi có RS-VAD + CMN → chọn **`S=7, M=4`** (30 chiều MFCC) | Tối ưu lưới tọa độ | **76,92% (640/832)** *(std_fold 6,70)* | **82,69% (172/208)** *(A=98,1 · K=50,0 · L=98,1 · M=84,6)* | **+9,13 pp (+76 WAV)** vs Baseline *(124 fixed / 48 broken, McNemar $p=6{,}13\times 10^{-9}$)* | **🟡 Đạt SI · Lệch `N_MFCC=30, M=4`** *(đề `39`, `M∈1..3`)* |
| **Cải tiến 7.2 A · Spectral Warping Aug** *(chốt triển khai của nhánh Nhi gốc)* | Tăng cường tập train bằng **uốn trục tần số phổ tuyến tính từng đoạn** $\alpha \in \{0{,}9; 1{,}1\}$ (mô phỏng biến đổi độ dài ống thanh quản / formant) | **Kathania, Kadyan, Kadiri & Kurimo (JSPS 2022)**; **Kathania, Kadiri, Alku & Kurimo (Speech Comm. 2022)** | **79,09% (658/832)** *(std_fold giảm sâu còn **3,23**; thử 4 mức α=77,40%, {0,94;1,06}=76,56%)* | **83,65% (174/208)** *(A=100 · K=55,8 · L=96,2 · M=82,7; Top-3=91,83%; Top-5=95,67%)* | **+2,17 pp (+18 WAV)** vs Nâng cao; **+11,30 pp (+94 WAV)** vs Baseline; cải thiện rõ nhất trên speaker K (+11,6 pp ở test) | **🟡 Đạt SI · Lệch `N_MFCC=30, M=4`** |
| **Cải tiến 7.2 B · SpecAugment / AugMult** *(bị loại)* | Che mặt nạ tần số & thời gian trên log-Mel kéo về trung bình dải theo hệ số ngẫu nhiên `U(0; 0,5)` | **Park et al. (Interspeech 2019)** *(SpecAugment)*; **Damania et al. (Interspeech 2022)** *(AugMult)* | **76,56% (637/832)** *(×1)* · **76,20% (634/832)** *(×2)* | — | −0,36 pp (−3 WAV) vs Nâng cao → loại | **🟡 Đạt SI · Âm tính** |
| **Cải tiến 7.2 C · Chọn $S$ theo BIC** *(bị loại)* | Tự chọn số trạng thái riêng từng từ bằng tiêu chí **BIC** $= -2\log L + k(S)\ln N$ | **Schwarz (Annals of Statistics, 1978)**; **Chen, Fuh & Kao (JMLR 2025)** | **74,28% (618/832)** *(std_fold 7,41)* | — | −2,64 pp (−22 WAV) vs Nâng cao → loại | **🟡 Đạt SI · Âm tính** |
| **Mục 8 · Hậu xử lý (Rejection τ & Ensemble)** | Thử Ensemble (A+B = 78,97%, A+B+C = 78,49% → không dùng); thêm **ngưỡng từ chối theo margin/frame $\tau = 0{,}1589$** (chấp nhận 95% WAV) | Hậu xử lý tin cậy dựa trên log-likelihood margin | **81,77%** *(trên 95% WAV chấp nhận; bắt 17,2% lỗi)* | **85,79% (169/197)** *(từ chối 11/208 WAV không tự tin)* | Hữu ích cho ứng dụng thực tế, nhưng bài thi yêu cầu dự đoán đủ 100% WAV | **🟡 Đạt SI · Không dự đoán 5% WAV** |

---

### 3.3. Nhánh 2B — `bai4/nhi/` SI v14 (Kế hoạch v1 E0–E5b & Kế hoạch v2 F1–F3)

*Mã nguồn:* [si_common.py](nhi/si_common.py), [si_frontend.py](nhi/si_frontend.py), [si_sat.py](nhi/si_sat.py), [si_banks.py](nhi/si_banks.py), [si_augment.py](nhi/si_augment.py), [si_stack.py](nhi/si_stack.py), [si_v2/](nhi/si_v2/), [RESULTS_SI.md](nhi/RESULTS_SI.md), thiết kế theo [CODEX_PLAN_bai4_SI.md](Huong_phat_trien/CODEX_PLAN_bai4_SI.md) & [v2](Huong_phat_trien/CODEX_PLAN_bai4_SI_v2.md).

*Hệ quy chiếu chuẩn hóa chống selection bias:* **Nested Speaker-CV** (Cawley & Talbot, JMLR 2010) trên 5 outer folds cân bằng $F_0$ (`AFGN / BHIO / CLJQ / DPKR / ETMS`, mỗi outer có 4 inner folds × 4 người cân bằng 2 cao + 2 trầm). **Bắt buộc vượt qua `compliance_check` tự động** (40 WAV, 4+ người, chấm đơn lẻ vs lô xáo trộn 3 seed vs đổi tên/thư mục ngẫu nhiên, sai số tối đa = `0,0`). Giữ cố định 39 chiều MFCC, GMM–HMM `R3`, `M=2`, EM 60 vòng, variance floor 0,05.

#### A. Kế hoạch v1 (E0 → E5b)

| Bước | Kỹ thuật áp dụng & Điểm cải tiến | Tài liệu / Paper tham khảo | Đúng/1.040 · Acc (Outer cân bằng F0) | F0 cao /520 · F0 trầm /520 · (I, K /52) | Fixed / Broken · Net · McNemar $p$ | Top-3 / Top-5 · ms/WAV · Cổng | Tuân thủ đề & SI |
| --- | --- | --- | ---: | --- | --- | --- | :---: |
| **E0-V10 (Đối chứng)** | Tái lập chính xác V10 (`R3-M2-split`, adaptive VAD, wCMN 0,5, speed 0,9/1,1 + noise 20 dB) trong khung Nested CV | **Cawley & Talbot (JMLR 2010)** *(Nested CV)*; **Gillick & Cox (ICASSP 1989)** *(McNemar)* | **906/1.040 · 87,12%** *(trên 5 fold cũ = **915/1.040 · 87,98%**)* | **516** · **390** · (I=19, K=35) | 0 / 0 · +0 · $p=1$ | 95,67% / 97,12% · 8,84 ms · **Đối chứng** | **✅ ĐẠT CHUẨN 100%** |
| **E1 · Frontend Screening** | Sàng lọc trên inner: VAD `v2_band` (150–4000 Hz EDA), Mel `fmin ∈ {0,100,150}`, `delta_width ∈ {5,7,9}`, `wCMN ∈ {0..0,75}` & CMN mean khác 0 | **Lamel et al. (IEEE ASSP 1981)**; **Furui (IEEE ASSP 1986)**; **Joshi, Prasad & Umesh (Interspeech 2013 / CSSP 2016)** | **911/1.040 · 87,60%** | **517** · **394** · (I=18, K=37) | 11 / 6 · **+5** · $p=0{,}332$ | 95,87% / 97,31% · 9,95 ms · **✅ Qua cổng** | **✅ ĐẠT CHUẨN 100%** |
| **E2 · SAT + Per-WAV MAP Bias** | Train trên MFCC đã trừ CMN theo người nói train (`SAT`); học prior bias GMM 2 thành phần; test ước lượng bias MAP trên **từng WAV độc lập** (EM 1–3 vòng trên Top-K) | **Anastasakos et al. (ICSLP 1996)** *(SAT)*; **Gales (CSL 1998)**; **Chesta, Siohan & Lee (Eurospeech 1999)** *(MAPLR)* | **899/1.040 · 86,44%** | **516** · **383** · (I=13, K=37) | 14 / 21 · **−7** · $p=0{,}311$ | 96,35% / 97,31% · 18,44 ms · ❌ Không qua | **✅ ĐẠT CHUẨN 100%** *(âm tính)* |
| **E3 · Gender/Pitch-Cluster Banks** | KMeans $k=2$ trên mean C1–C12 train → MAP mean-only ($\tau \in \{20,50,100\}$) tạo 3 bank, chấm max qua 3 bank cho từng WAV | **Vergin, Farhat & O'Shaughnessy (ICSLP 1996)** *(Gender-dependent acoustic modelling)* | **905/1.040 · 87,02%** | **516** · **389** · (I=16, K=38) | 17 / 18 · **−1** · $p=1$ | 96,25% / 97,60% · 29,28 ms · ❌ Không qua | **✅ ĐẠT CHUẨN 100%** *(âm tính)* |
| **E4 · Expanded Augmentation** | Mở rộng tốc độ `{0,85; 0,9; 1,1; 1,2}` & `{0,9; 1,1; 1,25}`, đa mức SNR `{10, 15, 20}` dB + nhiễu lọc thông thấp <150 Hz (nguồn chỉ từ train của chính split) | **Ko, Peddinti, Povey & Khudanpur (Interspeech 2015)** | **915/1.040 · 87,98%** | **516** · **399** · (I=16, K=38) | 22 / 13 · **+9** · $p=0{,}175$ | 96,35% / 97,79% · 27,34 ms · **✅ Qua cổng** | **✅ ĐẠT CHUẨN 100%** |
| **E5a · + VTLN Score Fusion** 🏆 | Ghép trộn điểm VTLN kiểu V8 (`w ∈ {0,2; 0,35; 0,5}`, $\alpha \in [0{,}88; 1{,}12]$ chọn theo Top-3 của chính WAV) lên nền E4 | **Lee & Rose (IEEE Trans. SAP 1998)** | **919/1.040 · 88,37%** *(cấu hình refit cố định trên 5 fold cũ = **914/1.040 · 87,88%**)* | **516** · **403** *(+13 WAV F0 trầm!)* · (I=19, K=38, G=43, O=45) | 26 / 13 · **+13** · **$p=0{,}05325$** *(5/5 fold giữ hoặc tăng)* | 96,25% / 97,60% · 53,95 ms · **✅ Qua cổng (CHỌN v1)** | **✅ ĐẠT CHUẨN 100% · CAO NHẤT TRÊN FOLD CÂN BẰNG F0** |
| **E5b · + Light MMI (4 vòng)** | Thêm MMI kiểu V9 (4 vòng EBW, $\kappa=0{,}1$, $D=200$) lên trên E5a | **Woodland & Povey (NIST ASR 2000)** | **919/1.040 · 88,37%** | **516** · **403** · (I=19, K=38) | 26 / 13 · **+13** · $p=0{,}05325$ | 96,35% / 97,60% · 51,27 ms · Hòa E5a → chọn E5a | **✅ ĐẠT CHUẨN 100%** |

#### B. Kế hoạch v2 (F1–F3 + Đo nhiễu Seed)

*Đo nhiễu khởi tạo seed (3 seeds: 42/43/44, đổi thứ tự chuỗi & độ lệch split ±0,15/0,20/0,25σ):* E0-V10 đạt **905, 906, 901/1.040** → độ lệch chuẩn mẫu $\sigma_{\text{seed}} = \mathbf{0{,}254}$ **điểm %**, ngưỡng $2\sigma = \mathbf{0{,}509}$ **điểm %** (30 WAV bất đồng giữa 3 seed).

| Bước | Kỹ thuật áp dụng & Điểm cải tiến | Tài liệu / Paper tham khảo | Đúng/1.040 · Acc (Outer cân bằng F0) | F0 cao /520 · F0 trầm /520 · (I, K /52) | Fixed / Broken · Net · McNemar $p$ | Top-3 / Top-5 · ms/WAV · Cổng | Tuân thủ đề & SI |
| --- | --- | --- | ---: | --- | --- | --- | :---: |
| **F1a · Sil–Word–Sil Decode** | Nới biên VAD `pad ∈ {100, 200, 300}` ms; gắn GMM khoảng lặng đầu/cuối ($a_{\text{sil}} \in \{0{,}9; 0{,}95\}$) vào HMM từ lúc chấm để tránh cắt cụt biên | **Wilpon, Rabiner, Lee & Goldman (IEEE Trans. ASSP 1990)** | F1a/E0: **907 · 87,21%** · F1a/E1: **910 · 87,50%** | F1a/E1: **517** · **393** · (I=19, K=37) | E0: +1 · E1: 16/12 (**+4**, $p=0{,}572$) | 96,25% / 97,50% · 11,76 ms · Chưa qua | **✅ ĐẠT CHUẨN 100%** |
| **F1b · Sil–Word–Sil + EM 10 vòng** | Tiếp tục chạy 10 vòng EM cập nhật HMM từ trên đoạn nới biên, **đóng băng GMM khoảng lặng** | **Wilpon et al. (IEEE Trans. ASSP 1990)** | F1b/E0: **906 · 87,12%** · **F1b/E1: 912 · 87,69%** | F1b/E1: **516** · **396** · (I=18, K=37, G=44, O=44) | E1: 23/17 (**+6**, $p=0{,}430$) | 96,15% / 97,60% · 10,54 ms · **✅ Qua cổng** | **✅ ĐẠT CHUẨN 100%** |
| **F3 · VTLP (Train Warp cố định)** | Thêm bản sao warp cố định $\alpha \in \{0{,}92; 1{,}08\}$ hoặc `{0,90; 0,92; 1,08; 1,10}` khi train; test chấm $\alpha=1$ hoặc hợp điểm lịch cố định `{0,95; 1,0; 1,05}` (không chọn $\alpha$ theo WAV) | **Jaitly & Hinton (ICML Workshop 2013)** *(VTLP)* | F3-lse/E0: **911 · 87,60%** · F3-α1/E0: 909 (87,40%) · F3/E1: 904–908 | F3-lse/E0: **517** · **394** · (I=20, K=35) | F3-lse/E0: 22/17 (**+5**, $p=0{,}522$) | 96,06% / 97,60% · 23,18 ms · Chưa qua | **✅ ĐẠT CHUẨN 100%** |
| **F2 · Ensemble mức điểm (`F2-chốt`)** | Khảo sát thành viên `M-init` (split/kmeans × seed), `M-rule` (R3/R5/R2), `M-bag` (5 túi × 12 người cân bằng F0); forward selection hợp điểm `mean` / `zmean` / `lse` → **F2-chốt: LSE 2 thành viên F1b** (KMeans seed 44 full + Bag 4) | **Breiman (Machine Learning 1996)** *(Bagging)*; **Fiscus (IEEE ASRU 1997)** *(ROVER / system combination)* | **915/1.040 · 87,98%** *(M-init=913; F2-lse=914; M-bag đơn lẻ rớt 886 [−20]; trên 5 fold cũ = **913 · 87,79%**)* | **518** · **397** · (I=20, K=37, Q=37, G=42, O=43) | 18 / 9 · **+9** vs E0 ($p=0{,}122$; 5/5 fold giữ/tăng; +3 WAV = 0,288 pp vs nền F1b, dưới ngưỡng 2σ seed) | 96,15% / 97,69% · **13,03 ms/WAV** · **✅ Qua cổng (CHỌN v2)** | **✅ ĐẠT CHUẨN 100%** *(nhanh hơn E5a 4×)* |

---

### 3.4. Nhánh 3 — `bai4/research/` (Biện Cao Cường · R01–R08 & FINAL trên nền V12-D1)

*Hệ quy chiếu:* 5 outer folds cũ (`ABPR / DFIL / CNQS / EJMT / GHKO`, 1.040 WAV), chọn siêu tham số trên inner 4 người nói (12 fit / 4 cal / 4 outer). Đặc biệt từ **R05–R08 & FINAL**, nhánh nghiên cứu tách rạch ròi 3 chế độ suy luận (**Inductive**, **Online**, **Batch**).

| Track & Mã nguồn | Kỹ thuật áp dụng & Điểm cải tiến | Tài liệu / Paper tham khảo | Chế độ Test | Đúng/1.040 · Acc | Net vs V12-D1 cùng chế độ · Fixed/Broken · Chi tiết nổi bật | Tuân thủ đề & SI |
| --- | --- | --- | --- | ---: | --- | :---: |
| **P04–P06 · V12-D1 tái lập** ([v12.py](research/v12.py), [RESULTS.md](research/RESULTS.md)) | Tái lập V12-D1 (3 bank: Global + 2 MAP $\tau=50$, R3-M2-split, V4-Both) + xuất 780 HMM, 16.640 train alignments & phân tích nội bộ P05/P06 | Gauvain & Lee (1994); protocol khóa [protocol.json](research/protocol.json) | **Batch**<br>**Online**<br>**Inductive** | **941 · 90,48%**<br>**929 · 89,33%**<br>**868 · 83,46%** | Mốc đối chứng của nhánh `research/`. *(Batch: Macro-F1 90,50%, Top-3 97,21%, Top-5 98,08%, I=22, K=37; Inductive: I=13, K=28)* | Batch: **❌ VI PHẠM SI**<br>Online: **🟠 ONLINE**<br>Inductive: **✅ SI** *(nhưng kém V10 4,52 pp)* |
| **R01 · DTW Multi-Prototype & Reranking** ([r01.py](research/r01.py), [r01_prototypes.py](research/r01_prototypes.py), [R01.md](research/R01.md)) | So sánh 1-NN..7-NN, Medoid, DBA (Petitjean), K-Medoids, Hierarchical (avg/complete), DTW K-Means+DBA, Soft-DTW clustering (K=2..4); trộn z-score HMM + DTW toàn bộ 52 từ (`C1`), Top-3/5 (`C2`), và confidence-gated (`C3`) | **Sakoe & Chiba (1978)** *(DTW)*; **Petitjean et al. (PR 2011)** *(DBA)*; **Cuturi & Blondel (ICML 2017)** *(Soft-DTW)* | **Batch** *(trên nền V12)* | DTW 7-NN: 68,27% (710)<br>Soft-DTW K2: 62,69%<br>**C3-Top5: 939 · 90,29%** | **−2 WAV** vs V12-D1 *(7 fixed / 9 broken; chỉ can thiệp 143/1.040 WAV, +0,119 ms/WAV; C1=89,62%, C2-Top3=89,52%)* → Âm tính | **❌ VI PHẠM SI** *(phụ thuộc Batch V12)* |
| **R02 · Acoustic State Clustering & Sharing** ([r02.py](research/r02.py), [r02_sharing.py](research/r02_sharing.py), [R02.md](research/R02.md)) | 5 phép đo khoảng cách trạng thái (Euclid, Cosine, Sym-KL, **Wasserstein-2**, **2×2 GMM Optimal Transport**) × gom cụm (KMeans, Avg/Complete linkage, HDBSCAN, soft) × 5 phép chia sẻ: **S1** (Covariance), S2 (Mean), S3 (Mean+Cov), **S4 (Hard Tying nén gói)**, S5 (Residual) | **Young, Odell & Woodland (HLT 1994)** *(state tying)*; Wasserstein-2 / Optimal Transport giữa Gaussian mixtures | **Batch** *(trên nền V12)* | **S1 (Cov): 943 · 90,67%**<br>**S4 (Hard): 931 · 89,52%**<br>Selection: 940 · 90,38% | **S1: +2 WAV** *(11 fixed / 9 broken; K 37→38, To→O giảm 3→1)*. **S4: −10 WAV nhưng nén giảm 34,5% dung lượng** (1,430→0,937 MB) & **−34,9% tham số** (184.580→120.227)! | **❌ VI PHẠM SI** *(phụ thuộc Batch V12; nhưng ý tưởng nén S4/S1 có thể áp sang SI)* |
| **R03 · Confusion-Aware Local Experts** ([r03.py](research/r03.py), [r03_experts.py](research/r03_experts.py), [R03.md](research/R03.md)) | Dựng đồ thị nhầm lẫn OOF (**G1** cặp, **G2** connected, **G3** Louvain, **G4** Leiden, **G5** Spectral) × 6 bộ phân loại cục bộ (Logistic, LDA shrinkage, LinSVM, RBF-SVM, LightGBM, MLP) trên 6 nhóm đặc trưng F1–F6 (likelihood, Viterbi duration, posterior/entropy, emission, DTW medoid, MFCC context) + cổng tin cậy & ngưỡng bằng chứng (**D4**) | **Blondel et al. (2008)** *(Louvain)*; **Traag et al. (Sci. Rep. 2019)** *(Leiden)*; Discriminative local reranking | **Batch** *(trên nền V12)* | **D4: 943 · 90,67%**<br>D1 (trực tiếp): 943 · 90,67%<br>D2/D3: 939 / 940 | **D4: +2 WAV** *(3 fixed / 1 broken; chỉ đổi 7 WAV, K 37→38, +0,739 ms/WAV — giảm 77% độ trễ so với D1)* | **❌ VI PHẠM SI** *(phụ thuộc Batch V12)* |
| **R04 · Differentiable GMM–HMM Fine-Tuning** ([r04.py](research/r04.py), [r04_engine.py](research/r04_engine.py), [r04_cuda.py](research/r04_cuda.py), [R04.md](research/R04.md)) | Viết lại Forward log-space khả vi trên **PyTorch + Triton fused CUDA kernel** (khớp V12 float64 sai số `3,64e-12`, gradcheck `2,22e-16`); fine-tune mask `M1–M5`, regularization `REG0–REG4` (L2, var-scaled, KL, NLL), hard negatives `H1–H5`, speaker balancing `B1–B3`, MMI vs D1-CE | **Woodland & Povey (NIST ASR 2000)** *(MMIE)*; Differentiable DP / PyTorch Autograd | **Batch** *(trên nền V12)* | MMI thô: 941 · 90,48%<br>B2 probe: 940 · 90,38%<br>D1-CE: 935 · 89,90%<br>**MMI-sel: 932 · 89,62%** | **−9 WAV** *(5 fixed / 14 broken; fold 4 inner +3 nhưng outer −10 → overfit)*. **Giá trị chính:** tạo hạ tầng HMM khả vi GPU (0,185 ms/WAV) tái dùng cho R08 | **❌ VI PHẠM SI** *(phụ thuộc Batch V12 & âm tính)* |
| **R05 · Bank Routing, Group DRO & Causal fMLLR** ([r05.py](research/r05.py), [r05_adapt.py](research/r05_adapt.py), [r05_routing.py](research/r05_routing.py), [R05.md](research/R05.md)) | **1) Routing 3 bank** (`A1` trọng số đều 1/3 sau chuẩn hóa OOF, `A2` centroid, `A3` likelihood, `A4` entropy, `A5` gate tuyến tính, `A5-DRO` **Group DRO**); **2) fMLLR có Jacobian** ($x'=Ax+b$): `B1` bias (39), `B2` diag+bias (78), **`B3` 3×13 block-diag+bias (546, L-BFGS)**, `B4` full (1.560) × pseudo-label `T1–T5` | **Sagawa, Koh, Hashimoto & Liang (ICLR 2020)** *(Group DRO)*; **Gales (CSL 1998)** & **Kaldi fMLLR transforms** | **Inductive**<br>**Online**<br>**Batch** | **A1: 873 · 83,94%**<br>**T4: 935 · 89,90%** *(B2: 934)*<br>**B3: 959 · 92,21%** | **Inductive A1:** **+5 WAV** *(14/9, Macro-F1 83,99%)*<br>**Online:** T4 **+6** *(11/5, dao động theo seed: +6/+4/−2)*; B2 **+5** *(ổn định +5/+6/0)*<br>**Batch B3:** **+18 WAV (+1,73 pp, 23 fixed / 5 broken, K: 37→46/52, 5 người yếu nhất 72,3%→78,1%, +1,22 ms/WAV)** | Inductive A1: **✅ ĐẠT CHUẨN SI** *(nhưng thua V10/v14)*<br>Online B2/T4: **🟠 ONLINE**<br>Batch B3: **❌ VI PHẠM SI** *(cần GV duyệt Batch)* |
| **R06 · Explicit Duration Modeling** ([r06.py](research/r06.py), [r06_duration.py](research/r06_duration.py), [R06.md](research/R06.md)) | **Word-level prior** (`D1` Log-Normal, `D2` Gamma, `D3` Shrinkage) và **State-level semi-Markov hazard rescoring** (`S1` Absolute, `S2` Relative, `S3` Acoustic cluster borrowing) có xử lý **right-censoring** cho đoạn cuối Viterbi | **Yu (Artificial Intelligence, 2010)** *(Hidden Semi-Markov Models)* | **Inductive**<br>**Online**<br>**Batch** | D-sel / S-sel:<br>864 (83,08%) / 867 (83,37%)<br>929 (89,33%) / 929 (89,33%)<br>936 (90,00%) / 940 (90,38%) | Âm tính hoặc 0 ở cả 3 chế độ *(D1 Online riêng lẻ đạt 934 [+5] nhưng kiểm định hoán vị 500 lần rơi trong khoảng ngẫu nhiên [−2; +5,53])*; không mở HSMM full | Inductive: **✅ SI** *(âm tính)*<br>Online: **🟠 ONLINE**<br>Batch: **❌ VI PHẠM SI** |
| **R07 · Residual MFCC Adapter & Contrastive Learning** ([r07.py](research/r07.py), [r07_adapter.py](research/r07_adapter.py), [R07.md](research/R07.md)) | Học adapter residual $Z = X + 0{,}25 f_\theta(X)$ giữ 39 chiều (`A1` Linear 1,5k, `A2` MLP 5,1k, `A3` 2×Conv1D 15,1k) bằng Cross-Entropy (`L1`) + **Supervised Contrastive Learning khác người nói** (`L2`, pooling WAV `C1` / Viterbi `C2` / Posterior `C3` / `C4`, hard negative cùng speaker ×2 & cạnh R03 ×1,5), rồi fit lại GMM–HMM | **Khosla et al. (NeurIPS 2020)** *(Supervised Contrastive Learning)* | **Inductive** *(chính)*<br>Online<br>Batch | **L1: 869 · 83,56%**<br>**L2: 845 · 81,25%**<br>L1/L2: 924 / 919<br>L1/L2: 935 / 942 | **Inductive L2 giảm −23 WAV (−2,21 pp)** dù word head tăng 67,02%→74,42% (đặc trưng học cho linear head làm lệch phân phối chuỗi của GMM–HMM; RMS biến đổi 1,27σ) | Inductive: **🟡 Đạt SI · Mở rộng Neural** *(âm tính)* |
| **R08 · Neural–GMM–HMM Hybrid Emission** ([r08.py](research/r08.py), [r08_emission.py](research/r08_emission.py), [R08.md](research/R08.md)) | Đóng băng toàn bộ 3 bank GMM–HMM V12; cộng residual mạng nhỏ $\alpha r_\theta(x_t, j)$ vào log-emission từng trạng thái (`N1` Linear, `N2` MLP, **`N3` Temporal Conv1D**, 31k–62k params, 127–249 KB); loss `L1` Posterior CE, `L2` Forward Sequence CE, `L3` Kết hợp | **Bourlard & Morgan (Springer, 1994)** *(Connectionist Speech Recognition / Hybrid NN-HMM)* | **Inductive** | N1/N2: 869 (83,56%)<br>**N3 / N-sel: 871 · 83,75%** | **+3 WAV** vs V12 Inductive *(3 fixed / 0 broken, K 28→29, +0,108 ms/WAV)*; vẫn kém R05-A1 Inductive 2 WAV (873) | **🟡 Đạt SI · Mở rộng Hybrid NN-HMM** *(ngoài GMM-HMM thuần)* |
| **FINAL · F01–F03 Tích hợp & Đóng gói** ([final_integration.py](research/final_integration.py), [final_deploy.py](research/final_deploy.py), [final_audit.py](research/final_audit.py), [FINAL.md](research/FINAL.md)) | Phân tích bổ trợ cặp, thử 5 tổ hợp `F1–F5`: `F1` (R08+R05-A1), `F2` (B2+D1), **`F3` (R02-S1 + R05-B3)**, `F4` (B3+R03-D4), **`F5` (S1+B3+D4)**; viết CLI bàn giao & bộ kiểm toán `final_audit.py` (chặn `fit` lúc chấm, SHA-256, kiểm bất biến nhãn/đơn WAV) | Tích hợp từ R02, R03, R05, R06, R08 | **Inductive**<br>**Online**<br>**Batch** | **F1 / Chốt A1: 873 · 83,94%**<br>**F2 / Chốt T4: 935 · 89,90%**<br>**F3 & F5: 963 · 92,60%**<br>**F-sel: 967 · 92,98%**<br>*(Chốt gói Batch: **R05-B3 · 959 · 92,21%**)* | F3/F5 tăng +4 WAV vs B3 (+22 vs V12-D1); F-selected tăng +8 vs B3 (+26 vs V12-D1, 11/3); nhưng ứng viên cố định chọn theo inner (F4) hòa B3 ở outer → gói cuối chốt **A1 / T4 / B3** theo 3 chế độ | Inductive A1: **✅ SI**<br>Online T4: **🟠 ONLINE**<br>Batch B3/F3/F5: **❌ VI PHẠM SI** |

---

## 4. Phân tích Trực quan: Những Điểm Cải tiến Thực sự Hiệu quả vs. Các Hướng Âm tính

### 4.1. Bảng xếp hạng các Bước nhảy vọt Hiệu quả nhất (đều 100% SI hợp lệ!)

Biểu đồ tiến triển trên **nhóm giọng $F_0$ trầm** (nút thắt chính của Bài 4 — 520 WAV của `G, I, J, K, M, N, O, Q, R, S`):

| Mốc tiến hóa (100% SI) | Hệ quy chiếu | Tổng Accuracy | Nhóm $F_0$ cao (/520) | Nhóm $F_0$ trầm (/520) | Đóng góp chính của phiên bản |
| --- | --- | ---: | ---: | ---: | --- |
| **V0** (Baseline) | 5 fold cũ | **74,62%** (776) | 98,27% (511) | **50,96%** (265) | Mốc khởi đầu (`trim` 30 dB, 7×3, không CMN) |
| **V1** (+ Adaptive VAD) | 5 fold cũ | **78,94%** (821) | 98,27% (511) | **59,62%** (310) | **+45 WAV** (100% đến từ nhóm $F_0$ trầm nhờ cắt nhiễu nền thích nghi) |
| **V2-C** (+ Weighted CMN 0,5) | 5 fold cũ | **81,73%** (850) | 98,85% (514) | **64,62%** (336) | **+29 WAV** (giảm lệch kênh/micro từng WAV mà không xóa đặc trưng từ) |
| **V3** (+ EM 60, Floor 0,05, 7×2) | 5 fold cũ | **82,60%** (859) | 97,88% (509) | **67,31%** (350) | **+9 WAV** (chống suy biến phương sai, giảm từ 3 xuống 2 Gauss hợp ngân sách dữ liệu) |
| **V4-Both** (+ Speed 0,9/1,1 & Noise 20 dB) | 5 fold cũ | **86,44%** (899) | 99,23% (516) | **73,65%** (383) | **+40 WAV** (khắc phục tốc độ nói nhanh/chậm & nhiễu nền thực tế) |
| **V10** (+ Per-word States `R3=3n+4`, `split`) | 5 fold cũ | **87,98%** (915) | 99,23% (516) | **76,73%** (399) | **+16 WAV** (số trạng thái khớp độ dài âm vị từng từ, triệt tiêu thành phần trọng số 0) |
| **E0-V10** *(đo lại trên Nested F0-balanced)* | 5 fold cân bằng $F_0$ | **87,12%** (906) | 99,23% (516) | **75,00%** (390) | Điểm mốc chống selection bias (cân bằng 2 cao + 2 trầm mỗi fold) |
| **SI v14 · E4** (+ Speed 0,85–1,2 & Multi-SNR) | 5 fold cân bằng $F_0$ | **87,98%** (915) | 99,23% (516) | **76,73%** (399) | **+9 WAV** so với E0-V10 (phủ tốt giọng nói nhanh & nhiều mức nhiễu) |
| **SI v14 · F2-chốt** (LSE 2× F1b Sil–Word–Sil) | 5 fold cân bằng $F_0$ | **87,98%** (915) | **99,62%** (518) | **76,35%** (397) | **+9 WAV** so với E0-V10, **chỉ 13,03 ms/WAV** (nhanh gấp 4× E5a) |
| **SI v14 · E5a** (E4 + VTLN Score Fusion) 🏆 | 5 fold cân bằng $F_0$ | **88,37%** (919) | 99,23% (516) | **77,50%** (403) | **+13 WAV** so với E0-V10 ($p=0{,}05325$, 5/5 fold giữ/tăng; **cao nhất toàn nhóm ở chế độ SI!**) |

### 4.2. Vì sao các hướng "nghe rất hay" lại cho kết quả âm tính hoặc kém kỳ vọng? (Bài học quý cho Báo cáo & Trả lời Hội đồng)

1. **Vì sao `research/` Inductive (R05-A1: 83,94%, R08: 83,75%) lại thấp hơn V10 (87,98%) tới ~4 điểm %?**
   - **Nguyên nhân trực tiếp từ mã nguồn (`v12.py` & `final_scoring.py`):** V12 được thiết kế trên giả định có **CMN theo thư mục người nói (`N1`)**, nên đã **tắt `wcmn_strength = 0,0`** (bỏ weighted CMN trên từng WAV của V2–V10). Khi chạy **Inductive** (1 WAV độc lập), V12 chỉ trừ trung bình toàn cục `train_mu` nên **không hề có bước khử lệch kênh trên từng WAV**, dẫn tới rớt từ 90,48% xuống 83,46% (`I` tụt còn 13/52, `K` còn 28/52). Ngược lại, **V10** và **SI v14** giữ `weighted CMN = 0,5` trên từng WAV nên đứng vững ở 87,98%–88,37%!
2. **Vì sao các phương pháp thích nghi/đặc trưng đơn lẻ trên 1 từ ngắn (300–600 ms) hay bị âm tính?**
   - Một từ đơn tiếng Việt chỉ dài **~35–60 khung (350–600 ms)** — quá ít dữ liệu để ước lượng tin cậy tham số người nói:
     - **V5 (VTLN đơn lẻ, −4 WAV):** Chọn $\alpha$ sai trên 1 từ ngắn gây méo formant; nhưng khi **trộn điểm mềm** với mô hình gốc (**V8: +6 WAV**, **E5a: +13 WAV**), hai hệ bổ trợ lỗi cho nhau rất tốt!
     - **V6 (Spectral Subtraction, −5 WAV):** Trừ phổ làm méo phụ âm biên yếu (như `Một`, `Bốn`, `Mục`).
     - **V7 (Per-WAV fMLLR, 0 WAV) & E2 (SAT + MAP bias, −7 WAV):** Ước lượng độ dịch 12–13 chiều từ 1 từ ngắn có phương sai cao và dễ bị sai lệch nếu giả thuyết lượt 1 sai.
     - **Nhánh Nhi 7.2 B (AugMult, −3 WAV) & 7.2 C (BIC, −22 WAV):** Che phổ thời gian/tần số làm hỏng cấu trúc ngắn của từ đơn âm tiết; BIC phạt độ phức tạp nặng trên mẫu nhỏ (12–16 bản thu/từ) nên chọn số trạng thái quá ít.
3. **Vì sao Fine-tuning phân biệt mạnh (R04: −9 WAV) và Contrastive Adapter (R07 L2: −23 WAV) thất bại trên GMM–HMM?**
   - Với chỉ **16 người nói train (12 người ở inner)**, cập nhật gradient mạnh dễ **overfit vào giọng người train** (ví dụ R04 fold 4: inner +3 nhưng outer −10 WAV). Trong R07, mạng adapter làm tăng mạnh độ phân tách trên linear word head (67,02%→74,42%) nhưng biến dạng phân phối khung MFCC (RMS 1,27σ) khiến giả định Gaussian đường chéo của GMM–HMM không còn khớp. Ngược lại, **V9 (MMI-EBW nhẹ, damping $D=200$, 4 vòng)** chỉ điều chỉnh nhỏ nên đạt dương nhẹ (+2 WAV, 0 broken).
4. **Vì sao R01 (DTW reranking, −2 WAV) và R06 (Explicit Duration, 0 đến −5 WAV) không thắng V12?**
   - DTW đơn lẻ chỉ đạt tối đa 68,27% (7-NN) nên khi trộn với HMM 90,48%, số mẫu làm hỏng (9) vượt số mẫu sửa đúng (7). Tương tự, bản thân mô hình left-to-right 7–16 trạng thái (`R3`) đã mô hình hóa thời lượng ngầm khá tốt; kiểm định hoán vị 500 lần ở R06 chứng minh độ lợi của duration prior nằm trong dải nhiễu ngẫu nhiên.
5. **Ý nghĩa khoa học của 4 đóng góp dương tính trong `research/` (dù nền là Batch V12):**
   - **R05-B3 (Block fMLLR Batch: 92,21%, +18 WAV)** chứng minh nút thắt lớn nhất của bài toán thực sự là biến đổi không gian đặc trưng theo người nói (kéo riêng `K` từ 37→46/52!).
   - **R02-S4 (Hard State Tying)** chứng minh có thể **nén 34,5% dung lượng mô hình** (giảm 34,9% tham số) trong khi chỉ đánh đổi <1 điểm % accuracy.
   - **R03-D4 (Confidence-gated Local Experts: +2 WAV, 3 fixed / 1 broken)** và **R02-S1 (Covariance Sharing: +2 WAV)** cho thấy cách cải thiện có kiểm soát rủi ro rất thấp.
   - **R04/R08 (Differentiable HMM Engine trên PyTorch/CUDA)** cung cấp công cụ kiểm chứng chính xác gradient và tăng tốc chấm xuống `<0,2 ms/WAV` trên GPU.

---

## 5. Khuyến nghị Chốt Phương án cho Nhóm 12 (Thi tại chỗ & Viết Báo cáo)

### 5.1. Phương án mang đi thi kiểm thử tập đề của Giảng viên (100% SI hợp lệ)

Nhóm đang sở hữu **3 ứng viên ĐẠT CHUẨN 100% SI & đúng mọi ràng buộc đề Bài 4 (`N_MFCC=39`, `GMM-HMM`, `M=2`, `R3` theo số âm vị)** — tùy vào ưu tiên giữa **độ chính xác cực đại** và **tính đơn giản / tốc độ**:

| Thứ hạng | Ứng viên (100% SI chuẩn đề) | Độ chính xác | Tốc độ suy luận | Ưu điểm nổi bật | Nhược điểm cần lưu ý |
| :---: | --- | --- | ---: | --- | --- |
| **🥇 Lựa chọn 1 (Chính — Accuracy cao nhất)** | **SI v14 · Kế hoạch v1 (`E5a`)** (`nhi/outputs/si_v14/refit/model_plan_v1.joblib`) | **88,37% (919/1.040)** trên Nested outer cân bằng $F_0$ *(+13 WAV vs E0-V10, $p=0{,}053$, 5/5 fold giữ/tăng; 87,88% [914] trên fold cũ)* | ~54 ms/WAV (~56 giây / 1.040 WAV) | Accuracy SI cao nhất toàn nhóm; **đã qua `compliance_check` tự động (sai số 0,0)**; đẩy nhóm $F_0$ trầm lên **403/520 (77,50%)**; đánh giá trung thực bằng Nested CV | Gói phức tạp hơn (2 bộ bank VTLN + tốc độ 0,85–1,2 + SAT MAP); khi cố định 1 cấu hình trên fold cũ (914) ngang V10 (915) |
| **🥈 Lựa chọn 2 (Dự phòng cực gọn, chuẩn bài bản)** | **Kiên `V10`** (`kien/outputs/v10/model.joblib`, [test_v10.ipynb](kien/test_v10.ipynb)) | **87,98% (915/1.040)** trên 5 fold cũ *(87,12% [906] trên fold cân bằng $F_0$)* | **~24 ms/WAV** (~25 giây / 1.040 WAV) | **Đơn giản, cực dễ giải thích trước hội đồng**: đúng 1 bộ 52 GMM–HMM, 0 thành phần trọng số thấp, có đầy đủ đường cong EM 52 từ, ma trận 52×52, đã kiểm thử tốc độ thực tế trên 1.040 WAV đổi tên `U01–U20` | Chưa có VTLN score fusion và mở rộng speed 0,85/1,2 như E5a |
| **🥉 Lựa chọn 3 (Cân bằng tốc độ & SI v2)** | **SI v14 · Kế hoạch v2 (`F2-chốt`)** (`outputs/si_final/model.joblib`, [test_v14.ipynb](nhi/test_v14.ipynb)) | **87,98% (915/1.040)** trên Nested outer cân bằng $F_0$ *(+9 WAV vs E0-V10, 5/5 fold giữ/tăng; 87,79% [913] trên fold cũ)* | **~13 ms/WAV** (~14 giây / 1.040 WAV) | Nhanh gấp 4× E5a; đã qua `compliance_check` + unit test + notebook chạy sạch kernel mới; nâng nhóm $F_0$ cao lên **518/520 (99,62%)** | Độ tăng riêng của bước ensemble (+3 WAV) nhỏ hơn ngưỡng $2\sigma$ seed |

> **Khuyến nghị thực chiến ngày thi:** Chuẩn bị sẵn **cả `V10` lẫn `SI v14` (`E5a` / `F2-chốt`)** đã đóng gói sẵn trên laptop thi; báo cáo kết quả chính theo **một mô hình SI duy nhất đã chốt trước** (khuyến nghị **`SI v14 E5a`** hoặc **`V10`** làm mô hình thi chính thức vì 100% tuân thủ đề và đơn giản/minh bạch). **Tuyệt đối KHÔNG dùng kết quả Batch (V11/V12/V13/R05-B3) làm điểm SI chính** nếu chưa hỏi và được thầy xác nhận cho phép thích nghi theo thư mục người nói.

### 5.2. Cách cấu trúc Báo cáo 20 trang & Slide để tôn vinh Công sức cả 3 Thành viên
1. **Phần chính Bài 4 (Bám sát đề 100% SI):**
   - Trình bày EDA (nhấn mạnh phát hiện 2 nhóm $F_0$ cao/trầm và nút thắt giọng trầm `I, K`).
   - Trình bày chuỗi tiến hóa **V0 → V1 → V2-C → V3 → V4-Both → V10** (74,62% → 87,98%) kèm bảng siêu tham số, đồ thị log-likelihood EM và phân tích từng bước cải tiến (đóng góp của **Kiên**).
   - Trình bày đối chứng độc lập **nhánh Nhi gốc** (RS-VAD + Utterance CMN + Spectral Warping nâng test nội bộ từ 79,81% → 83,65%, chỉ rõ bài học về 30D/M=4) và bước nâng chuẩn hóa chống selection bias **SI v14 (Nested CV + Compliance Test + E5a 88,37% / F2-chốt 87,98%)** (đóng góp của **Nhi** & kế hoạch chung).
2. **Phần Nghiên cứu Mở rộng & Ablation chuyên sâu (Tách mục riêng, ghi rõ giao thức Inductive / Online / Batch):**
   - Trình bày hệ thống thực nghiệm có kiểm soát **R01–R08 & FINAL** (đóng góp của **Cường**): làm rõ tác động khi chuyển từ Inductive (83,46%→83,94%) sang Online (89,33%→89,90%) và Batch fMLLR B3 (90,48%→**92,21%**, F3/F5 **92,60%**), cùng các phát hiện giá trị như nén gói **R02-S4 (−34,5%)**, local experts **R03-D4**, engine khả vi **R04/R08**, và các kết quả âm tính có đối chứng (R01, R04, R06, R07).

---

## 6. Danh mục Tài liệu Tham khảo & Paper (Tổng hợp từ Toàn bộ Mã nguồn)

### A. Tài liệu nền tảng của học phần & Đề thi
1. **Lê Vũ Công Hòa và cộng sự (2017).** *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị.* Kỷ yếu Hội nghị CITA 2017. *(Tài liệu [3] của đề — nền tảng MFCC 39 chiều, log-energy và GMM–HMM từ rời rạc cho V0, V2, Nhi).*
2. **Ninh Khánh Duy & Nguyễn Bình Thiên (2021).** *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh.* Kỷ yếu CITA 2021. *(Tài liệu [4] của đề).*
3. **L. R. Rabiner (1989).** *A tutorial on hidden Markov models and selected applications in speech recognition.* Proceedings of the IEEE, 77(2):257–286. DOI: `10.1109/5.18626`. *(Nền tảng HMM/EM cho toàn bộ Bài 4).*
4. **S. Davis & P. Mermelstein (1980).** *Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences.* IEEE Trans. ASSP, 28(4):357–366. DOI: `10.1109/TASSP.1980.1163420`. *(Nền tảng MFCC).*

### B. Tiền xử lý, VAD & Chuẩn hóa đặc trưng (V1, V2, V6, Nhi, E1)
5. **L. R. Rabiner & M. R. Sambur (1975).** *An algorithm for determining the endpoints of isolated utterances.* Bell System Technical Journal, 54(2):297–315. DOI: `10.1002/j.1538-7305.1975.tb02840.x`. *(Áp dụng: `nhi_utils.py` VAD `rs`).*
6. **L. F. Lamel, L. R. Rabiner, A. E. Rosenberg & J. G. Wilpon (1981).** *An improved endpoint detector for isolated word recognition.* IEEE Trans. ASSP, 29(4):777–785. *(Áp dụng: V1 Adaptive VAD, E1a VAD v2).*
7. **S. Furui (1986).** *Speaker-independent isolated word recognition using dynamic features of speech spectrum.* IEEE Trans. ASSP, 34(1):52–59. *(Áp dụng: đặc trưng động Δ/ΔΔ & quét `delta_width` ở E1c).*
8. **O. Viikki & K. Laurila (1998).** *Cepstral domain segmental feature vector normalization for noise robust speech recognition.* Speech Communication, 25(1–3):133–147. DOI: `10.1016/S0167-6393(98)00033-8`. *(Áp dụng: Utterance CMN/CMVN ở nhánh Nhi).*
9. **J. Lüke & K. Schnell (2009).** *Weighted Cepstral Mean Normalization.* Proc. NAG/DAGA 2009. *(Áp dụng: V2-C Weighted CMN 0,5 và toàn bộ V2–V10, SI v14).*
10. **V. Joshi, N. V. Prasad & S. Umesh (2013 / 2016).** *Modified Cepstral Mean Normalization — Transforming to Utterance Specific Non-Zero Mean.* Proc. Interspeech 2013 & Circuits, Systems, and Signal Processing 35(5), 2016. *(Áp dụng: E1d CMN mean ≠ 0).*
11. **R. Vanderreydt & K. Demuynck (2024).** *Channel estimation and compensation on spectral features.* Computer Speech & Language, 2024. DOI: `10.1016/j.csl.2023.101598`. *(Cảm hứng cho V6 Spectral Subtraction).*

### C. Tăng cường Dữ liệu & Uốn phổ / VTLN–VTLP (V4, V5, Nhi 7.2, E4, E5a, F3)
12. **T. Ko, V. Peddinti, D. Povey & S. Khudanpur (2015).** *Audio Augmentation for Speech Recognition.* Proc. Interspeech 2015. *(Áp dụng: V4-Speed 0,9×/1,1× và E4 speed mở rộng).*
13. **T. Ko, V. Peddinti, D. Povey, M. L. Seltzer & S. Khudanpur (2017).** *A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition.* Proc. ICASSP 2017. *(Áp dụng: V4-Noise trộn nền thực tế 20 dB và E4 đa SNR).*
14. **L. Lee & R. Rose (1998).** *A Frequency Warping Approach to Speaker Normalization.* IEEE Trans. Speech and Audio Processing, 6(1):49–60. *(Áp dụng: V5 VTLN, V8, E5a & triển khai Mel warping kiểu Kaldi).*
15. **N. Jaitly & G. E. Hinton (2013).** *Vocal Tract Length Perturbation (VTLP) Improves Speech Recognition.* ICML Workshop on Deep Learning for Audio, Speech and Language, 2013. *(Áp dụng: F3 VTLP trong SI v14 v2).*
16. **H. K. Kathania, V. Kadyan, S. R. Kadiri & M. Kurimo (2022).** *Data Augmentation Using Spectral Warping for Low Resource Children ASR.* Journal of Signal Processing Systems, 94(12):1507–1513. DOI: `10.1007/s11265-022-01820-0`. *(Áp dụng: Nhi 7.2 A Spectral Warping).*
17. **H. K. Kathania, S. R. Kadiri, P. Alku & M. Kurimo (2022).** *A formant modification method for improved ASR of children's speech.* Speech Communication, 136:98–106. DOI: `10.1016/j.specom.2021.11.003`. *(Áp dụng: cơ sở biến đổi formant Nhi 7.2 A).*
18. **D. S. Park et al. (2019).** *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Proc. Interspeech 2019, pp. 2613–2617. DOI: `10.21437/Interspeech.2019-2680`. *(Áp dụng: Nhi 7.2 B).*
19. **R. Damania, C. Homan & E. Prud'hommeaux (2022).** *Combining Simple but Novel Data Augmentation Methods for Improving Conformer ASR.* Proc. Interspeech 2022, pp. 4890–4894. DOI: `10.21437/Interspeech.2022-10835`. *(Áp dụng: Nhi 7.2 B AugMult).*

### D. Mô hình HMM, Khoảng lặng, Thích nghi Người nói (MAP/SAT/fMLLR), Phân biệt (MMI) & Ensemble
20. **J. G. Wilpon, L. R. Rabiner, C.-H. Lee & E. R. Goldman (1990).** *Automatic Recognition of Keywords in Unconstrained Speech Using Hidden Markov Models.* IEEE Trans. ASSP, 38(11):1870–1878. *(Áp dụng: F1a/F1b mô hình `sil–từ–sil` trong SI v14 v2).*
21. **G. Schwarz (1978)** (*Estimating the dimension of a model*, Annals of Statistics 6(2):461–464) & **Y. Chen, C.-D. Fuh & C.-L. M. Kao (2025)** (*Determine the Number of States in Hidden Markov Models via Marginal Likelihood*, JMLR 26(58):1–59). *(Áp dụng: Nhi 7.2 C chọn số trạng thái theo BIC).*
22. **J.-L. Gauvain & C.-H. Lee (1994).** *Maximum a Posteriori Estimation for Multivariate Gaussian Mixture Observations of Markov Chains.* IEEE Trans. SAP, 2(2):291–298. *(Áp dụng: MAP mean-only trong V12, E3).*
23. **T. Anastasakos, J. McDonough, R. Schwartz & J. Makhoul (1996).** *A Compact Model for Speaker-Adaptive Training.* Proc. ICSLP 1996. *(Áp dụng: E2 SAT).*
24. **M. J. F. Gales (1998).** *Maximum Likelihood Linear Transformations for HMM-Based Speech Recognition.* Computer Speech & Language, 12(2):75–98. *(Áp dụng: V7, E2, R05 fMLLR & Kaldi transform).*
25. **C. Chesta, O. Siohan & C.-H. Lee (1999).** *Maximum A Posteriori Linear Regression for HMM Adaptation.* Proc. Eurospeech 1999. *(Áp dụng: E2 MAP bias).*
26. **R. Vergin, A. Farhat & D. O'Shaughnessy (1996).** *Robust Gender-Dependent Acoustic-Phonetic Modelling.* Proc. ICSLP 1996. *(Áp dụng: E3 3 bank theo nhóm giọng).*
27. **P. C. Woodland & D. Povey (2000).** *Large Scale Discriminative Training for Speech Recognition.* Proc. NIST ASR2000 Workshop. *(Áp dụng: V9 MMI-EBW, E5b, R04 Differentiable MMI).*
28. **K. Radha & M. Bansal (2022).** *Audio augmentation for non-native children's speech recognition through discriminative training (MMI/bMMI/fMMI).* PMC9601443 (§4.2.1, Table 4). *(Áp dụng: V9 MMI + Speed).*
29. **L. Breiman (1996)** (*Bagging Predictors*, Machine Learning 24:123–140) & **J. G. Fiscus (1997)** (*A Post-Processing System to Yield Reduced Word Error Rates: ROVER*, IEEE ASRU). *(Áp dụng: F2 Ensemble mức điểm SI v14 v2).*
30. **X. Yang et al. (ICASSP 2016)**, **Han et al. (Interspeech 2024)** & **Bayoumi et al. (2025, arXiv:2508.09880)**. *(Áp dụng: V8 nội suy log-likelihood mức từ giữa hai hệ HMM).*

### E. Nghiên cứu mở rộng (`bai4/research/` R01–R08) & Phương pháp Đánh giá Thống kê
31. **G. C. Cawley & N. L. C. Talbot (2010).** *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.* JMLR, 11:2079–2107. *(Áp dụng: Nested Speaker-CV trong SI v14 & R01–R08).*
32. **L. Gillick & S. J. Cox (1989).** *Some Statistical Issues in the Comparison of Speech Recognition Algorithms.* Proc. ICASSP 1989. *(Áp dụng: kiểm định McNemar hai phía).*
33. **F. Petitjean, A. Ketterlin & P. Gançarski (2011)** (*A global averaging method for dynamic time warping — DBA*, Pattern Recognition 44(3):678–693) & **M. Cuturi & M. Blondel (2017)** (*Soft-DTW: a Differentiable Loss Function for Time-Series*, ICML 2017). *(Áp dụng: R01 DTW multi-prototype).*
34. **S. J. Young, J. J. Odell & P. C. Woodland (1994).** *Tree-Based State Tying for High Accuracy Acoustic Modelling.* Proc. ARPA HLT Workshop 1994. *(Áp dụng: R02 Acoustic state clustering & hard/soft parameter sharing).*
35. **V. D. Blondel et al. (2008)** (*Louvain*) & **V. A. Traag, L. Waltman & N. J. van Eck (2019)** (*From Louvain to Leiden*, Scientific Reports 9:5233). *(Áp dụng: R03 Confusion community detection G3/G4).*
36. **S. Sagawa, P. W. Koh, T. B. Hashimoto & P. Liang (2020).** *Distributionally Robust Neural Networks for Group Shifts (Group DRO).* Proc. ICLR 2020. `arXiv:1911.08731`. *(Áp dụng: R05-A5-DRO).*
37. **S.-Z. Yu (2010).** *Hidden semi-Markov models.* Artificial Intelligence, 174(2):215–243. DOI: `10.1016/j.artint.2009.11.011`. *(Áp dụng: R06 Explicit Duration Modeling & right-censored hazard).*
38. **P. Khosla et al. (2020).** *Supervised Contrastive Learning.* Proc. NeurIPS 2020. *(Áp dụng: R07 Cross-Speaker Contrastive MFCC Adapter).*
39. **H. A. Bourlard & N. Morgan (1994).** *Connectionist Speech Recognition: A Hybrid Approach.* Springer. DOI: `10.1007/978-1-4615-3210-1`. *(Áp dụng: R08 Neural–GMM–HMM Emission Residual).*
