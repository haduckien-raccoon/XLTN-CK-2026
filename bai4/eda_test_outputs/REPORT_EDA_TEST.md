# Bài 4: EDA tập test và giải thích mức giảm nhận dạng

Ngày phân tích: 11/12/2026.

Bộ test hợp lệ và cân bằng đủ 52 từ/người. Mức giảm không được giải thích bằng lỗi định dạng hay thiếu lớp. Bằng chứng phù hợp nhất là độ lệch âm học giữa các người nói/điều kiện ghi âm mới: **X có độ tương phản tiếng nói–nền thấp; Y có nhiều phát âm lệch mẫu MFCC cùng từ của train; Z có nhiều từ ngắn hơn.** Đây là các yếu tố được đo, không phải kết luận về loại micro, vùng miền hay lỗi phát âm. Mỗi phép chẩn đoán dưới đây giữ nguyên mô hình và không dùng test để chọn cấu hình chính thức.

## 1. Kết quả giảm bao nhiêu và so sánh có đúng điều kiện không

| Cấu hình / chế độ | CV đúng | CV Top-1 | Test đúng | Test Top-1 | Δ điểm % |
| --- | --- | --- | --- | --- | --- |
| V10, từng WAV | 915/1.040 | 87,98% | 189/260 | 72,69% | −15,29 |
| E5a cố định, từng WAV | 911/1.040 | 87,60% | 185/260 | 71,15% | −16,44 |
| V12 Inductive, từng WAV | 868/1.040 | 83,46% | 185/260 | 71,15% | −12,31 |
| V12 Batch, theo thư mục | 941/1.040 | 90,48% | 204/260 | 78,46% | −12,02 |

Các mốc V10 và E5a cố định được đối chiếu từ dự đoán ngoài fold trên A–T. E5a dùng trọng số VTLN 0,5. Số **920/1.040 (88,46%)** là kết quả của *quy trình nested CV chọn cấu hình riêng theo fold*; không nên ghi thành accuracy CV của đúng checkpoint refit đã chấm test. V12 dùng mốc lịch sử trong hồ sơ nghiên cứu; checkpoint test đã được refit lại theo cấu hình cố định vì gói cũ không còn trên máy. V12 Batch sử dụng cả nhóm WAV không nhãn trong thư mục, nên cần trình bày riêng điều kiện này.

![E5a cố định: 911/1.040 trên fold cũ; không dùng 920/1.040 của quy trình nested làm cùng một cấu hình. Mốc V12 lấy hồ sơ lịch sử của dự án.](figures/09_cv_to_test_gap.png)

*E5a cố định: 911/1.040 trên fold cũ; không dùng 920/1.040 của quy trình nested làm cùng một cấu hình. Mốc V12 lấy hồ sơ lịch sử của dự án.*

## 2. Phạm vi và cách tái lập EDA

Tính lại cùng các phép đo cho **1.300 WAV = 1.040 train + 260 test**. Tập test gồm U, V, X, Y, Z, mỗi người 52 từ. Mã từ trong tên được đối chiếu `TextLabels.docx` khi phân tích lỗi. Danh sách và SHA-256 test khớp các lượt E5a/V10/V12 đã xuất. Không huấn luyện lại mô hình trong lượt EDA.

Các hàm VAD v2, pYIN, LPC và phân đoạn phổ được lấy nguyên định nghĩa từ `eda_b4.ipynb`, không chạy lại lưới chọn tham số. Phần phân tích mô hình dùng thêm VAD production thực tế: adaptive RMS, biên 30 ms, MFCC39. Scaler, PCA và prototype âm học dùng cho EDA chỉ fit trên train rồi áp sang test. Prototype cùng từ của một WAV train loại chính WAV đó khỏi phép tính để tránh lợi thế tự khớp.

Bảng gốc: [acoustic_files.csv](acoustic_files.csv); [files_with_errors.csv](files_with_errors.csv); [feature_manifest.json](feature_manifest.json).

## 3. Kiểm kê, định dạng và chất lượng cơ bản

| Chỉ báo | Train | Test |
| --- | --- | --- |
| Người nói × số từ | 20 × 52 = 1.040 | 5 × 52 = 260 |
| Định dạng | 16 kHz, mono, PCM16 | 16 kHz, mono, PCM16 |
| WAV có mẫu chạm ngưỡng | 1 (N15, 6 mẫu) | 0 |
| WAV trùng PCM giữa train và test | — | 0 |
| Trung vị độ dài WAV (s) | 1,699 | 1,339 |
| Trung vị vùng VAD production (s) | 0,445 | 0,430 |
| Trung vị RMS toàn WAV (dBFS) | -27,36 | -30,68 |
| Trung vị chỉ báo SNR (dB) | 44,12 | 37,83 |
| VAD phải dùng fallback | 0/1.040 | 0/260 |
| Số khung nhỏ hơn số state V10 | 0/1.040 | 0/260 |

Mỗi lớp có 20 WAV train và 5 WAV test; không có lệch tần suất nhãn. Không phát hiện WAV trùng PCM giữa hai tập hay trùng trong test. Các kiểm tra này loại được lỗi định dạng, thiếu dữ liệu và sao chép nguyên bản; chúng không thay thế việc nghe để xác nhận từng nhãn.

![Các chỉ báo được tính lại bằng cùng định nghĩa trên 1.040 train và 260 test; hộp không hiển thị ngoại lệ.](figures/01_train_test_distributions.png)

*Các chỉ báo được tính lại bằng cùng định nghĩa trên 1.040 train và 260 test; hộp không hiển thị ngoại lệ.*

## 4. Test không chỉ khó vì có nhiều giọng F0 thấp

| Người | F0 (Hz) | RMS (dBFS) | SNR proxy (dB) | V10 | E5a | V12 Batch |
| --- | --- | --- | --- | --- | --- | --- |
| U | 128,2 | -30,6 | 36,0 | 40/52 | 37/52 | 45/52 |
| V | 170,7 | -27,3 | 46,5 | 50/52 | 49/52 | 50/52 |
| X | 228,8 | -41,0 | 29,8 | 30/52 | 27/52 | 33/52 |
| Y | 218,8 | -27,8 | 43,9 | 32/52 | 38/52 | 38/52 |
| Z | 107,5 | -33,4 | 34,8 | 37/52 | 34/52 | 38/52 |

Dùng ngưỡng F0 **165 Hz** đã có trong EDA train: train có 10 cao/10 thấp, test có **3 cao/2 thấp**. X và Y có F0 cao nhưng nhận dạng kém; V có F0 khoảng 171 Hz và V10 vẫn đúng 50/52. Do đó F0 riêng lẻ không giải thích được kết quả. Ngưỡng này chỉ là nhóm âm học, không phải nhãn giới tính.

Ở V10, nhóm F0 cao giảm **99,23% CV → 71,79% test**, trong khi nhóm thấp là **76,73% → 74,04%**. Nếu giữ accuracy từng nhóm của train-CV và chỉ đổi tỷ trọng thành 3 cao/2 thấp, giá trị mô tả sẽ là **90,23%**, còn cao hơn 87,98% CV gốc. Tỷ trọng nhóm F0 vì vậy không giải thích mức giảm; phép chuẩn hóa mô tả này cũng không phải dự đoán đảm bảo cho người nói mới.

![Phân nhóm F0 dùng ngưỡng có trước 165 Hz, không phải nhãn giới tính. CV lấy dự đoán ngoài fold của cấu hình cố định.](figures/03_f0_groups_and_accuracy.png)

*Phân nhóm F0 dùng ngưỡng có trước 165 Hz, không phải nhãn giới tính. CV lấy dự đoán ngoài fold của cấu hình cố định.*

![Cao độ, âm lượng, độ tương phản năng lượng và độ dài vùng tiếng nói theo từng người; màu riêng cho test.](figures/02_speaker_acoustic_profile.png)

*Cao độ, âm lượng, độ tương phản năng lượng và độ dài vùng tiếng nói theo từng người; màu riêng cho test.*

## 5. Tiếng nói–nền kém tương phản hơn, đặc biệt ở X

Chỉ báo SNR trung vị giảm **44,12 → 37,83 dB**, chênh 6,29 dB. Ở đây SNR proxy = P99−P10 năng lượng khung STFT, không phải SNR đo bằng tín hiệu sạch tham chiếu. Một phép đo bổ sung, chênh RMS vùng VAD với phần ngoài VAD, cũng giảm từ **34,01 xuống 28,99 dB**. Hai phép đo cùng hướng củng cố dấu hiệu điều kiện tiếng nói–nền khó hơn, nhưng vẫn có thể chịu ảnh hưởng của phát âm và biên cắt.

X có RMS trung vị **−41,02 dBFS**, thấp hơn tất cả trung vị người nói train; chỉ báo SNR **29,81 dB**, so với mức thấp nhất trong 20 trung vị train là **35,84 dB**. Vùng tiếng nói của X ở spectrogram ít nổi bật so với nền hơn ví dụ train cùng từ. Tuy nhiên, không nên viết “âm lượng nhỏ làm mô hình sai”: pipeline đã chuẩn hóa đỉnh; kiểm tra nhân gain ×4 giữ nguyên toàn bộ 260 dự đoán V10. Tăng gain đồng thời tăng nền nên không khôi phục tỷ lệ tiếng nói–nền.

Nhiễu và điều kiện kênh có thể làm thay đổi phân bố MFCC; việc chỉ trừ mean không bù được mọi dạng nhiễu. [Lai và Siu, 2003](https://www.isca-archive.org/eurospeech_2003/lai03_eurospeech.pdf) cung cấp cơ sở phương pháp cho cách diễn giải này. Dữ liệu hiện tại chưa cho phép xác định chính xác loại thiết bị hay nguồn nhiễu.

## 6. Y có độ lệch mẫu âm học lớn; chuẩn hóa theo thư mục giúp rõ

Tạo embedding 37 chiều gồm mean C1–C12 ở ba phần thời gian của từ và log số khung, dùng MFCC sau Weighted CMN. Mỗi chiều được chuẩn hóa bằng thống kê train. Khoảng cách đo tới prototype đúng từ đã biết chỉ dùng cho EDA, không cấp nhãn cho bộ nhận dạng.

Có **32/260 test (12,31%)** vượt phân vị 95% khoảng cách của train, so với 52/1.040 train (5%). Riêng Y có **21/52 (40,38%)**, trong khi X là 3/52 (5,77%). Điều này cho thấy X và Y khó theo những khía cạnh khác nhau; chỉ báo nhiễu không mô tả hết Y. Khoảng cách tới người train gần nhất của Y là 1,67 trong không gian mean MFCC đã chuẩn hóa, lớn hơn các khoảng cách láng giềng train quan sát được (cao nhất 1,37). Hai phép mô tả gợi ý lệch phổ/đặc trưng theo người nói, nhưng không phân biệt được ảnh hưởng kênh và cách phát âm.

Phép đối chiếu mạnh hơn là **giữ nguyên checkpoint V12**, chỉ đổi cách lấy mean: mean train cho **185/260**, mean của WAV không nhãn theo thư mục cho **204/260**, tăng ròng **19 WAV**. Y tăng **28 → 38/52 (+10)**; U +5, X +2, V +1, Z +1. Đây là bằng chứng thực nghiệm rằng bù độ lệch mean theo người nói giúp trên test này, không chứng minh một loại micro cụ thể là nguyên nhân.

Trừ mean cepstrum là một cách giảm thành phần lệch ổn định do kênh/người nói ([Westphal, 1997](https://www.isca-archive.org/eurospeech_1997/westphal97_eurospeech.html)). Kết quả Batch phải ghi đúng điều kiện dùng nhiều WAV; không thay cho kết quả từng WAV độc lập.

![Mỗi người có cùng 52 từ. Tính mean C1–C12 trên từng WAV rồi lấy đều theo từ; scaler/PCA chỉ fit trên train.](figures/06_speaker_mfcc_shift.png)

*Mỗi người có cùng 52 từ. Tính mean C1–C12 trên từng WAV rồi lấy đều theo từ; scaler/PCA chỉ fit trên train.*

![Embedding gồm mean C1–C12 ở 3 phần thời gian và log số khung (37 chiều), sau Weighted CMN. Chuẩn hóa fit train; khoảng cách đã chia √37.](figures/07_feature_distribution_shift.png)

*Embedding gồm mean C1–C12 ở 3 phần thời gian và log số khung (37 chiều), sau Weighted CMN. Chuẩn hóa fit train; khoảng cách đã chia √37.*

## 7. VAD có lỗi cục bộ, nhưng không giải thích phần lớn khoảng giảm

Không WAV test nào phải dùng fallback của adaptive VAD. IoU trung vị giữa VAD production và VAD EDA v2 là **0,884 test**, gần **0,880 train**. Đây là độ đồng thuận giữa hai thuật toán, không phải accuracy VAD so với nhãn biên tiếng nói thủ công.

Giữ checkpoint V10 và thay đúng phần cắt bằng VAD EDA v2 cố định từ train cho **193/260**, so với 189/260 bản chốt: sửa 13 WAV nhưng làm sai thêm 9, ròng **+4 WAV (+1,54 điểm %)**. Kết quả hỗ trợ việc một số biên cắt cần kiểm tra, nhưng mức tăng nhỏ hơn khoảng giảm 15,29 điểm %. Bỏ adaptive VAD và chỉ dùng trim 30 dB giảm còn 115/260, nên cắt lặng vẫn rất cần thiết.

![VAD EDA v2 giữ nguyên từ notebook train; không có biên cắt thủ công làm chuẩn. IoU thấp chỉ là dấu hiệu cần kiểm tra.](figures/04_vad_audit.png)

*VAD EDA v2 giữ nguyên từ notebook train; không có biên cắt thủ công làm chuẩn. IoU thấp chỉ là dấu hiệu cần kiểm tra.*

## 8. Độ dài WAV giảm chủ yếu không thể suy ra là đọc nhanh hơn

Trung vị toàn WAV giảm **1,699 → 1,339 s** (khoảng 21,2%), nhưng vùng VAD chỉ giảm **0,445 → 0,430 s** (khoảng 3,4%). Vì vậy không nên lấy độ dài file làm tốc độ phát âm. Theo từng từ, trung vị tỷ lệ test/train là 0,954.

Z là trường hợp rõ hơn: tỷ lệ độ dài theo từng từ trung vị **0,739**, tức vùng VAD ngắn hơn khoảng 26% so với trung vị train cùng từ. Có 7 test ngắn hơn mọi mẫu train của đúng từ theo số khung, trong đó 6 thuộc Z. Chỉ **3/7** bị V10 nhận sai, nên độ ngắn cũng không đồng nghĩa chắc chắn sai. Không mẫu test nào có số khung ít hơn số state của HMM; không có bằng chứng mô hình bị “không đủ khung để chạy” trên toàn tập. Trung vị k70 vẫn là 5 ở cả hai tập; riêng Z là 4.

![WAV test ngắn hơn không đồng nghĩa mọi từ được đọc nhanh hơn. Độ dài tiếng nói được đo bằng cùng VAD production.](figures/05_word_duration.png)

*WAV test ngắn hơn không đồng nghĩa mọi từ được đọc nhanh hơn. Độ dài tiếng nói được đo bằng cùng VAD production.*

![k70 là phân đoạn tối ưu hằng từng khúc để mô tả biến thiên, không phải số âm vị thật. HMM cho phép kết thúc trước state cuối.](figures/14_temporal_structure_and_states.png)

*k70 là phân đoạn tối ưu hằng từng khúc để mô tả biến thiên, không phải số âm vị thật. HMM cho phép kết thúc trước state cuối.*

## 9. Lỗi thường là nhầm giữa các ứng viên gần, không phải mất toàn bộ thông tin

E5a sai 75 WAV; trong đó **55** có từ đúng ở hạng 2–3 và **63/75 (84%)** còn trong Top-5. V10 sai 71 WAV; **47** ở hạng 2–3 và **57/71 (80,28%)** còn trong Top-5. E5a đạt Top-5 95,38% dù Top-1 chỉ 71,15%; V10 tương ứng 94,62% và 72,69%. Mô hình thường giữ được ứng viên đúng nhưng xếp dưới một từ gần hơn theo điểm âm học.

Ví dụ E5a có **O → To (3 WAV)**; V10 có **Ngừng → Dừng (2 WAV)** và **O → To (2 WAV)**. Các ví dụ này cùng phần vần nhưng khác âm đầu, phù hợp với khó khăn phân biệt phần biên ngắn trong điều kiện âm học lệch. Đây là diễn giải từ cấu trúc từ và điểm số; chưa có alignment/phân đoạn âm vị thủ công để xác nhận âm đầu đã bị mất.

Bốn mô hình/chế độ cùng sai trên **40 WAV**. Chỉ 4 lỗi E5a và 3 lỗi V10 có từ đúng ngoài Top-10; các trường hợp này nên được nghe lại. Top-k cao không chứng minh mọi nhãn đều đúng, nhưng không ủng hộ giả thuyết toàn bộ thứ tự 52 nhãn bị xáo trộn.

![Top-5 cao hơn nhiều Top-1: từ đúng thường còn trong nhóm ứng viên. Phân bố này không chứng minh mọi nhãn đều đúng.](figures/10_true_label_ranks.png)

*Top-5 cao hơn nhiều Top-1: từ đúng thường còn trong nhóm ứng viên. Phân bố này không chứng minh mọi nhãn đều đúng.*

![Các cặp nhầm cụ thể ở test; mã từ được đối chiếu bảng Word sau dự đoán.](figures/11_frequent_confusions.png)

*Các cặp nhầm cụ thể ở test; mã từ được đối chiếu bảng Word sau dự đoán.*

![Mỗi lỗi test làm accuracy của một từ giảm 20 điểm phần trăm; cần đọc cùng số mẫu nhỏ.](figures/12_accuracy_by_word.png)

*Mỗi lỗi test làm accuracy của một từ giảm 20 điểm phần trăm; cần đọc cùng số mẫu nhỏ.*

## 10. Cao độ, thanh điệu và formant: dùng để mô tả, không suy diễn nhãn

pYIN được tính cùng cách như EDA train. F0 được chuẩn hóa theo người nói khi vẽ đường nét thanh điệu. LPC order 18 trên 1/3 giữa vùng VAD mô tả F1/F2 của A, E, I, O, U. Các biểu đồ này giúp tìm mẫu cần kiểm tra nhưng không đủ xác định vùng miền, giới tính, lỗi nhãn hoặc phát âm sai. Nhất là với giọng cao hay nhiễu, formant tự động có thể không ổn định.

![LPC order 18, đoạn 1/3 giữa VAD EDA v2, cùng cách tính như train. Ước lượng tự động này không đủ xác nhận hay bác bỏ nhãn.](figures/08_vowel_formants.png)

*LPC order 18, đoạn 1/3 giữa VAD EDA v2, cùng cách tính như train. Ước lượng tự động này không đủ xác nhận hay bác bỏ nhãn.*

![Đường nét F0 từ pYIN trên VAD EDA v2, chỉ dùng khi đủ khung hữu thanh. Không dùng để suy ra vùng miền hay nhãn giới tính.](figures/15_f0_tone_contours.png)

*Đường nét F0 từ pYIN trên VAD EDA v2, chỉ dùng khi đủ khung hữu thanh. Không dùng để suy ra vùng miền hay nhãn giới tính.*

## 11. Các đối chiếu cố định giúp loại trừ lời giải thích quá đơn giản

| Phép chẩn đoán | Đúng/260 | So với bản chốt |
| --- | --- | --- |
| V10 chốt, adaptive VAD | 189 | Mốc |
| V10, VAD EDA v2 giữ nguyên từ train | 193 | 13 sửa đúng, 9 sai mới: +4 |
| V10, chỉ trim 30 dB | 115 | 4 sửa đúng, 78 sai mới: −74 |
| V10, nhân biên độ ×4, không clipping | 189 | Không đổi dự đoán |
| E5a, chỉ nhánh thường (w=0) | 184 | −1 so với w=0,5 |
| E5a chốt (w=0,5) | 185 | Mốc |
| E5a, chỉ nhánh VTLN (w=1) | 183 | −2 so với w=0,5 |
| V12 cùng checkpoint, mean train → mean thư mục | 185 → 204 | +19 WAV |

Nhánh thường của E5a cho 184 WAV đúng, bản trộn 185 và nhánh VTLN 183. Không có bằng chứng phép trộn VTLN là nguồn gây giảm hàng chục WAV; nó cũng không khắc phục đủ các lệch âm học còn lại. Các hệ số 0/0,5/1 chỉ dùng để tách đóng góp hai nhánh đã fit; không chọn lại trọng số bằng test. VAD v2 giữ thông số từ train; trim 30 dB là nhánh fallback sẵn có; gain ×4 là kiểm tra tính bất biến. Không đưa các số chẩn đoán này thành “mô hình tối ưu mới” trên cùng test.

![Các phép đối chiếu cố định để giải thích, không thay thế kết quả chốt. VAD theo thông số đã có trong train EDA; không quét tham số test.](figures/13_fixed_diagnostic_contrasts.png)

*Các phép đối chiếu cố định để giải thích, không thay thế kết quả chốt. VAD theo thông số đã có trong train EDA; không quét tham số test.*

![Alpha do mô hình chọn từ âm thanh của từng WAV. Không dùng nhãn để chọn alpha khi test; không suy ra alpha tối ưu nằm ngoài lưới từ biểu đồ này.](figures/16_vtln_alpha.png)

*Alpha do mô hình chọn từ âm thanh của từng WAV. Không dùng nhãn để chọn alpha khi test; không suy ra alpha tối ưu nằm ngoài lưới từ biểu đồ này.*

## 12. Dữ liệu train nhỏ và ước lượng trên 5 người test còn bất định

Mỗi từ chỉ có **20 phát âm gốc** ở full refit và 16 ở một fold CV. Tăng cường tốc độ/nhiễu tạo thêm chuỗi nhưng không tạo thêm người nói độc lập. V10 dùng 7–16 state và 2 Gaussian/state; mô hình vẫn học từ một tập nhỏ người nói và điều kiện thu. Việc đã thử nhiều phiên bản trên cùng kho A–T có thể khiến CV trở nên lạc quan khi chuyển sang một cohort mới; số liệu hiện tại không tách được chính xác mức ảnh hưởng này.

V10 ở từng người test dao động **57,69–96,15%**. Bootstrap 10.000 lần theo **người nói**, không tách 52 WAV cùng người thành các mẫu độc lập, cho khoảng phân vị 95% của chênh CV−test khoảng **0,77–28,08 điểm %** với V10 và **2,21–29,52 điểm %** với E5a cố định. Đây là khoảng mô tả độ bất định, còn thô do chỉ có 5 người test; không phải chứng minh nhân quả hay bảo đảm cho cohort khác.

Bảng chi tiết: [speaker_bootstrap_gap.csv](speaker_bootstrap_gap.csv), [speaker_correlations.csv](speaker_correlations.csv), [error_by_train_quantile.csv](error_by_train_quantile.csv).

## 13. Sáu trường hợp có thể kiểm tra trực tiếp

| Audio test | Nhãn theo tên | V10 dự đoán | Hạng từ đúng | Lý do chọn |
| --- | --- | --- | --- | --- |
| [Nghe X/X25.wav](../Dataset_NhanDangTuRoiRac/test/X/X25.wav) | Hủy | Ngừng | 11 | X: lỗi hạng xa / âm học khó |
| [Nghe Y/Y04.wav](../Dataset_NhanDangTuRoiRac/test/Y/Y04.wav) | Tải | A | 5 | Y: lệch mẫu MFCC cùng từ |
| [Nghe Z/Z41.wav](../Dataset_NhanDangTuRoiRac/test/Z/Z41.wav) | Bốn | U | 4 | Z: phát âm ngắn |
| [Nghe V/V50.wav](../Dataset_NhanDangTuRoiRac/test/V/V50.wav) | O | To | 3 | O → To: âm đầu cần phân biệt |
| [Nghe X/X36.wav](../Dataset_NhanDangTuRoiRac/test/X/X36.wav) | Mục | Bốn | 3 | VAD EDA sửa đúng một lỗi |
| [Nghe V/V15.wav](../Dataset_NhanDangTuRoiRac/test/V/V15.wav) | Tăng | Tăng | 1 | V: trường hợp đúng để đối chiếu |

Các ví dụ được chọn sau khi xem lỗi để minh họa, không phải mẫu ngẫu nhiên đại diện. Ví dụ train đối chiếu có cùng từ và F0 người nói gần nhất. Cần nghe bằng người trước khi kết luận đọc sai hay nhãn sai. Lượt EDA này chưa có biên tiếng nói/âm vị thủ công hoặc biên bản xác nhận nhãn qua nghe.

![Cột trái: cùng từ ở train, chọn F0 gần nhất; cột phải: test. Xanh dương: VAD production; xanh lá nét đứt: VAD EDA v2. Phổ hiển thị dB tương đối đỉnh từng WAV.](figures/17a_wave_spectrogram_cases.png)

*Cột trái: cùng từ ở train, chọn F0 gần nhất; cột phải: test. Xanh dương: VAD production; xanh lá nét đứt: VAD EDA v2. Phổ hiển thị dB tương đối đỉnh từng WAV.*

![Cột trái: cùng từ ở train, chọn F0 gần nhất; cột phải: test. Xanh dương: VAD production; xanh lá nét đứt: VAD EDA v2. Phổ hiển thị dB tương đối đỉnh từng WAV.](figures/17b_wave_spectrogram_cases.png)

*Cột trái: cùng từ ở train, chọn F0 gần nhất; cột phải: test. Xanh dương: VAD production; xanh lá nét đứt: VAD EDA v2. Phổ hiển thị dB tương đối đỉnh từng WAV.*

## 14. Giải thích có thể bảo vệ khi báo cáo

**Đã quan sát trực tiếp:** tập test có độ tương phản tiếng nói–nền thấp hơn; X là ngoại lệ rõ về nền/âm lượng tương đối; Y lệch mạnh trong embedding MFCC cùng từ; Z có nhiều vùng phát âm ngắn. Nhóm F0 cao của train không đại diện đầy đủ cho nhóm F0 cao mới.

**Có phép đối chiếu hỗ trợ:** bù mean theo thư mục tăng 19 WAV với cùng checkpoint V12; VAD cũ tăng ròng 4 WAV; tăng gain không đổi dự đoán; đổi tỷ trọng hai nhóm F0 không giải thích mức giảm. Các bằng chứng phù hợp với hạn chế khái quát hóa trước lệch âm học, thay vì một lỗi định dạng hoặc một tham số duy nhất.

**Chưa đủ bằng chứng:** chính xác micro/phòng/giọng vùng miền nào gây sai; bao nhiêu lỗi do cắt mất âm đầu hoặc âm cuối; mọi nhãn đều đúng; một bộ tham số mới sẽ tăng accuracy trên người nói tương lai. Không gán phần trăm nguyên nhân cho nhiễu, giọng hay VAD chỉ từ tương quan.

Hướng kiểm chứng tiếp theo là nghe và gắn biên thủ công cho danh sách lỗi, lấy thêm người nói/phiên ghi có điều kiện tương tự X/Y/Z, và đánh giá các thay đổi về khử lệch/augmentation bằng split người nói của train hoặc một tập phát triển mới. Giữ kết quả test đã chốt để báo cáo; mọi lượt cải tiến dựa trên việc đã xem test phải ghi là nghiên cứu sau đánh giá. Nếu chấm từng WAV độc lập, tiếp tục trình bày riêng kết quả Batch.

## 15. Nguồn, tệp xuất và tái lập

- [Dữ liệu từng WAV và lỗi](files_with_errors.csv), [Tổng hợp người nói](speaker_summary.csv), [Tổng hợp từ](word_summary.csv).
- [Chuẩn hóa cơ cấu F0](f0_standardization.csv), [Hạng và margin](test_ranks_margins.csv), [Nhầm lẫn ngữ âm](confusion_phonology.csv).
- [Đối chiếu V10](diagnostics/v10_frontend_diagnostic.csv), [Đối chiếu E5a](diagnostics/e5a_branch_diagnostic.csv).
- [Nguồn mốc CV](../research/README.md), [V10 OOF](../kien/outputs/v10/validation_predictions.csv), [E5a cố định OOF](../nhi/outputs/si_v14_vtln/final_old/oof.csv).
- [EDA train](../eda_b4.ipynb), [Pipeline đọc/cắt/MFCC](../kien/word_audio.py), [Pipeline E5a](../nhi/si_stack.py), [Kết quả chấm test](../outputs/test_kien_2026-12-11/REPORT_COMPARISON.md).

Chạy từ thư mục gốc dự án, trong môi trường Bài 4:

```bash
bai4/.venv/bin/python bai4/research/eda_test_features.py
bai4/.venv/bin/python bai4/research/eda_test_diagnostics.py e5a
bai4/.venv/bin/python bai4/research/eda_test_diagnostics.py v10
bai4/.venv/bin/python bai4/research/eda_test_analysis.py
bai4/.venv/bin/python bai4/research/eda_test_plots.py
bai4/.venv/bin/python bai4/research/eda_test_report.py
```

Khóa cache theo SHA-256 WAV, mã nguồn frontend, notebook train và phiên bản thư viện. Các checkpoint chính thức được kiểm tra giữ nguyên hash. Điểm số là log-likelihood/rank, không diễn giải margin thành xác suất đã hiệu chuẩn.

Westphal, Martin. 1997. “The Use of Cepstral Means in Conversational Speech Recognition.” Eurospeech, 1143–1146. [DOI 10.21437/Eurospeech.1997-120](https://www.isca-archive.org/eurospeech_1997/westphal97_eurospeech.html).

Lai, Yiu-Pong, and Man-Hung Siu. 2003. “Maximum Likelihood Normalization for Robust Speech Recognition.” Eurospeech, phần 1 và 3. [Bản bài báo](https://www.isca-archive.org/eurospeech_2003/lai03_eurospeech.pdf).
