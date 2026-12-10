# -*- coding: utf-8 -*-
"""Nội dung bản thảo báo cáo, dùng chung cho bản LaTeX và bản DOCX.

Cú pháp trong chuỗi: **đậm**, *nghiêng*, `mã`, [[chỗ cần điền]] (chữ đỏ),
@fig:khóa / @tab:khóa (số hình/bảng), @cite:n ([n]).
Ô bảng bắt đầu bằng {g} được tô xanh, {o} tô cam.
"""

TITLE = ("NHẬN DẠNG NGUYÊN ÂM VÀ TỪ ĐƠN TIẾNG VIỆT KHÔNG PHỤ THUỘC NGƯỜI NÓI "
         "DÙNG ĐẶC TRƯNG FFT, MFCC VÀ MÔ HÌNH MARKOV ẨN")
GROUP = "Nhóm 12: Biện Cao Cường, Hà Đức Kiên, Huỳnh Thảo Nhi"
HEADER_GROUP = "Nhóm 12, lớp HP: 1021693.2610.23.14"
HEADER_NAMES = "[Họ tên SV1], [Họ tên SV2], [Họ tên SV3]"
HEADER_COURSE = "Báo cáo cuối kỳ Xử lý tiếng nói, HK1 năm học 2026-2027"

# (họ tên, nhiệm vụ)
TASKS = [
    ("[[Họ tên SV1]] (nhóm trưởng)",
     "Bài 1: phân đoạn STE, trích FFT, so khớp mẫu và các phiên bản V2–V5; viết mục II "
     "(tr. [[…]]). Bài 4: [[phần việc cụ thể]]."),
    ("[[Họ tên SV2]]",
     "Bài 2: phân tích dữ liệu MFCC, so khớp mẫu và K-means; viết mục III (tr. [[…]]). "
     "Bài 4: [[phần việc cụ thể]]."),
    ("[[Họ tên SV3]]",
     "Bài 3: trích MFCC 13/26/39 chiều, GMM–HMM, 4-fold validation và kiểm thử; viết mục IV "
     "(tr. [[…]]). Bài 4: [[phần việc cụ thể]]."),
    ("Cả nhóm",
     "Bài 4: phân tích dữ liệu, các phiên bản V0–V5, huấn luyện lại và kiểm thử; viết mục V–VII "
     "(tr. [[…]]). Làm slide và thuyết trình: [[…]]."),
]

PLEDGE = ("Chúng tôi, gồm các sinh viên có chữ ký ở trên, cam đoan rằng báo cáo này là do chúng tôi "
          "tự viết dựa trên các tài liệu tham khảo liệt kê ở cuối báo cáo. Các số liệu thực nghiệm và "
          "mã nguồn chương trình nếu không chỉ dẫn nguồn tham khảo đều do chúng tôi tự làm. Nếu vi "
          "phạm thì chúng tôi xin chịu trách nhiệm và tuân theo xử lý của giáo viên hướng dẫn.")

ABSTRACT = (
    "Báo cáo trình bày cách nhóm cài đặt bốn bài toán nhận dạng tiếng nói không phụ thuộc người nói: "
    "nhận dạng 5 nguyên âm bằng so khớp mẫu phổ FFT (Bài 1), bằng MFCC kết hợp K-means (Bài 2), "
    "bằng GMM–HMM (Bài 3), và nhận dạng 52 từ đơn rời rạc bằng GMM–HMM trên MFCC 39 chiều (Bài 4). "
    "Mỗi bài được mô tả theo từng bước xử lý kèm tham số, hình và số liệu; mọi lựa chọn cấu hình chỉ "
    "dùng tập huấn luyện, chia theo người nói. Bài 1 đạt 94,29 % (66/70 tệp kiểm thử) với phổ chuẩn "
    "hóa RMS và nén căn bậc hai, như nhau ở cả ba giá trị N_FFT. Bài 3 chọn MFCC 26 chiều, 5 trạng "
    "thái, 2 thành phần Gauss (92,86 % khi 4-fold validation) và đạt 97,14 % (68/70) trên tập kiểm thử. "
    "Ở Bài 4, tách tiếng nói thích nghi, chuẩn hóa cepstrum, sàn phương sai và tăng cường dữ liệu "
    "nâng độ chính xác 5-fold từ 74,62 % lên 86,44 %; lỗi còn lại tập trung ở 10 người nói giọng trầm "
    "(73,65 % so với 99,23 %). [[Kết quả Bài 2 và kết quả kiểm thử Bài 4 sẽ được bổ sung.]]")

KEYWORDS = ("Nhận dạng tiếng nói không phụ thuộc người nói, FFT, MFCC, mô hình Markov ẩn, "
            "nhận dạng từ rời rạc.")

BODY = [
    # ------------------------------------------------------------------ I
    ("h1", "ĐẶT VẤN ĐỀ"),
    ("p", "Mục tiêu chung của bốn bài là đoán đúng nhãn của một bản ghi âm do **người nói chưa có "
          "trong tập huấn luyện** phát ra: một trong 5 nguyên âm /a/, /e/, /i/, /o/, /u/ (Bài 1–3) "
          "hoặc một trong 52 từ đơn (Bài 4). Mỗi bản ghi có một âm hoặc một từ nằm giữa hai khoảng "
          "lặng. Dữ liệu được tóm tắt trong @tab:data."),
    ("tab", "data", "Dữ liệu sử dụng trong bốn bài",
     [0.10, 0.33, 0.30, 0.27],
     ["Bài", "Tập huấn luyện", "Tập kiểm thử", "Nhãn"],
     [["1–3", "NguyenAmHuanLuyen-16k: 28 người, 140 tệp",
       "NguyenAmKiemThu-16k: 14 người, 70 tệp", "5 nguyên âm"],
      ["4", "20 người A–T × 52 từ = 1040 tệp, nhãn trong TextLabels",
       "Cùng cấu trúc, giảng viên phát tại buổi thi", "52 từ đơn"]]),
    ("p", "Nhóm áp dụng chung các quy tắc sau. Tín hiệu được xử lý ở 16 kHz, khung 25 ms (400 mẫu), "
          "bước 10 ms (160 mẫu), cửa sổ Hamming. Mọi tham số được chọn **chỉ trên tập huấn luyện**, "
          "với các fold chia theo người nói (LOSO ở Bài 1, 4-fold ở Bài 3, 5-fold ở Bài 4), để mô "
          "phỏng tình huống gặp người nói mới. Tập kiểm thử chỉ được dùng để chấm sau khi đã chốt mô "
          "hình. Mỗi bài xuất nhãn dự đoán của từng tệp, độ chính xác tổng hợp và ma trận nhầm lẫn "
          "(hàng là nhãn đúng, cột là nhãn dự đoán). Chương trình viết bằng Python 3.12 với librosa "
          "0.11 @cite:7, scikit-learn 1.6 và hmmlearn 0.3.3 @cite:6."),
    ("p", "Phần II–V trình bày lần lượt Bài 1–4, mỗi phần gồm các bước thực hiện và kết quả. Phần VI "
          "liệt kê mã chương trình. Phần VII là kết luận."),

    # ------------------------------------------------------------------ II
    ("h1", "BÀI 1 – NHẬN DẠNG NGUYÊN ÂM BẰNG ĐẶC TRƯNG PHỔ FFT"),
    ("h2", "Các bước thực hiện"),
    ("h3", "Bước 1 – Phân đoạn nguyên âm và khoảng lặng"),
    ("p", "Đổi mẫu PCM 16 bit về khoảng [−1, 1], chia khung 25 ms/10 ms và tính năng lượng ngắn hạn "
          "STE = 10·log10(Σ x²) của từng khung theo slide Chapter 6 @cite:5. Giữ các khung có "
          "STE ≥ −18 dB; ngưỡng này được chọn từ histogram STE của tập huấn luyện. Các cụm khung cách "
          "nhau dưới 300 ms được nối lại, và cụm có thời gian bao phủ dài nhất được lấy làm vùng "
          "nguyên âm [s, e). @fig:b1seg minh họa tệp kiểm thử 35MMQ/i.wav: khung đầu vượt ngưỡng là "
          "khung 70 (700 ms), khung cuối là khung 98, nên vùng nguyên âm là 700–1005 ms (305 ms)."),
    ("fig", "b1seg", "b1_phan_doan.png", 0.80,
     "Phân đoạn tệp 35MMQ/i.wav: tín hiệu (trên) và STE theo khung với ngưỡng −18 dB (dưới)"),
    ("h3", "Bước 2 – Trích vector FFT của vùng ổn định"),
    ("p", "Chia vùng [s, e) thành ba đoạn bằng nhau và lấy đoạn giữa gồm M khung (với 35MMQ/i là "
          "802–903 ms, M = 8). Mỗi khung được nhân cửa sổ Hamming, bổ sung 0 tới N_FFT ∈ {512, 1024, "
          "2048} điểm, rồi lấy độ lớn FFT @cite:1. Vector của một tệp là trung bình M vector biên độ."),
    ("h3", "Bước 3 – Tạo 5 vector mẫu"),
    ("p", "Với mỗi nguyên âm, lấy trung bình vector của 28 người nói trong tập huấn luyện (mỗi người "
          "một tệp). Kết quả là ma trận mẫu 5 × N_FFT cho mỗi giá trị N_FFT."),
    ("h3", "Bước 4 – So khớp"),
    ("p", "Tính 5 khoảng cách Euclid giữa vector của tệp kiểm thử và 5 vector mẫu, rồi chọn nhãn có "
          "khoảng cách nhỏ nhất, theo mô hình so khớp mẫu của @cite:4. Nhãn trong tên tệp chỉ được đọc sau khi đã dự đoán, để chấm đúng/sai."),
    ("h2", "Các phiên bản cải tiến biểu diễn phổ"),
    ("p", "Giữ nguyên bước 1, đoạn giữa và bộ so khớp, nhóm thử bốn thay đổi trên vector phổ (@tab:b1ver). "
          "Mỗi thay đổi được áp dụng cho cả tệp huấn luyện lẫn tệp kiểm thử. Ở V4, dải tần và hệ số "
          "được chọn bằng LOSO lồng nhau trên tập huấn luyện."),
    ("tab", "b1ver", "Các phiên bản đặc trưng của Bài 1",
     [0.08, 0.62, 0.30],
     ["Bản", "Thay đổi", "Tham số"],
     [["V1", "Thuật toán gốc theo đề: trung bình |FFT| theo khung rồi theo người nói", "–"],
      ["V2", "Chia đoạn giữa cho RMS của chính nó trước khi tính FFT", "y = x / (RMS + 10⁻¹²) @cite:8"],
      ["V3", "Làm trơn phổ V1 bằng nhân Gauss rồi chia cho chuẩn L2 @cite:9 @cite:10", "σ = 62,5 Hz"],
      ["V4", "Tăng trọng số một dải tần trên phổ V2 @cite:11", "Dải 2200–2800 Hz, trọng số 2"],
      ["V5", "Lấy căn bậc hai phổ V2 sau khi trung bình theo khung, trước khi trung bình theo người "
             "nói @cite:12", "z = √b"]]),
    ("p", "@fig:b1tpl là 5 vector mẫu của V5 vẽ trên cùng đồ thị với ba giá trị N_FFT. Ba hàng gần như "
          "trùng nhau: tăng N_FFT chỉ làm lưới tần số dày hơn (31,25; 15,625; 7,8125 Hz) chứ không "
          "thêm thông tin, vì mỗi khung vẫn dài 25 ms."),
    ("fig", "b1tpl", "b1_pho_mau_v5.png", 0.78,
     "Năm vector mẫu FFT của V5 với N_FFT = 512, 1024, 2048 (phóng vùng 0–4 kHz)"),
    ("h2", "Kết quả"),
    ("p", "@tab:b1acc là độ chính xác trên 70 tệp kiểm thử. Ở mọi phiên bản, ba giá trị N_FFT cho cùng "
          "kết quả. Chuẩn hóa RMS (V2) tăng 7,14 điểm so với bản gốc. Nén căn bậc hai (V5) sửa thêm "
          "4 tệp so với V2 và không làm sai tệp nào trước đó đúng."),
    ("tab", "b1acc", "Độ chính xác (%) trên tập kiểm thử theo phiên bản và N_FFT",
     [0.16, 0.16, 0.16, 0.16, 0.20, 0.16],
     ["Bản", "512", "1024", "2048", "Số tệp đúng", "LOSO train (512)"],
     [["V1", "81,43", "81,43", "81,43", "57/70", "–"],
      ["V2", "88,57", "88,57", "88,57", "62/70", "88,57"],
      ["V3", "90,00", "90,00", "90,00", "63/70", "90,00"],
      ["V4", "90,00", "90,00", "90,00", "63/70", "89,29"],
      ["**V5**", "**94,29**", "**94,29**", "**94,29**", "**66/70**", "**91,43**"]]),
    ("p", "Kiểm tra chéo LOSO trên 28 người huấn luyện (cột cuối của @tab:b1acc) cho cùng thứ tự: V5 "
          "đạt 128/140 tệp. Phần lớn cải thiện đến từ cặp /i/–/u/: lỗi /i/→/u/ giảm từ 5 xuống 2 và "
          "/u/→/i/ từ 3 xuống 0 (@fig:b1loso). Ví dụ, với tệp 35MMQ/i ở N_FFT = 512, khoảng cách từ "
          "tệp này tới mẫu /u/ và mẫu /i/ ở V2 lần lượt là 107,38 và 142,39, nên tệp bị nhận thành /u/. "
          "Ở V5, hai khoảng cách tương ứng là 18,87 và 16,81, nên tệp được nhận đúng là /i/."),
    ("fig", "b1loso", "b1_loso.png", 0.80,
     "LOSO trên tập huấn luyện: độ chính xác theo N_FFT (trái) và số lỗi theo cặp ở N_FFT = 512 (phải)"),
    ("p", "Nhóm chọn **V5 với N_FFT = 512**, vì kết quả bằng hai mức còn lại mà vector ngắn hơn bốn lần "
          "so với 2048. @tab:b1cm là ma trận nhầm lẫn của cấu hình này. /u/ được nhận đúng nhiều "
          "nhất (14/14). Bốn lỗi còn lại mỗi lỗi xảy ra một lần: 35MMQ/a → /o/, 42FQT/e → /o/, "
          "39MTS/i → /u/ và 34MQP/o → /a/."),
    ("tab", "b1cm", "Ma trận nhầm lẫn V5, N_FFT = 512 (hàng: nhãn đúng, cột: dự đoán)",
     [0.20, 0.16, 0.16, 0.16, 0.16, 0.16],
     ["Đúng \\ Dự đoán", "/a/", "/e/", "/i/", "/o/", "/u/"],
     [["/a/", "13", "0", "0", "{o}1", "0"],
      ["/e/", "0", "13", "0", "{o}1", "0"],
      ["/i/", "0", "0", "13", "0", "{o}1"],
      ["/o/", "{o}1", "0", "0", "13", "0"],
      ["/u/", "0", "0", "0", "0", "{g}**14**"]]),

    # ------------------------------------------------------------------ III
    ("h1", "BÀI 2 – NHẬN DẠNG NGUYÊN ÂM BẰNG MFCC VÀ K-MEANS"),
    ("todo", "Phần này để trống, chờ kết quả Bài 2. Khung dưới đây liệt kê các bước, bảng và hình mà "
             "đề yêu cầu để điền vào khi có số liệu."),
    ("h2", "Các bước thực hiện"),
    ("ul", ["Bước 1 – Phân đoạn: [[dùng lại bước 1 của Bài 1 hay thay đổi; ghi rõ ngưỡng]].",
            "Bước 2 – Trích 13 hệ số MFCC @cite:2 cho từng khung trong đoạn giữa: [[thư viện, số bộ lọc Mel, "
            "N_FFT, có bỏ C0 hay không]].",
            "Bước 3 – Tạo mẫu: trung bình theo khung rồi theo 28 người nói (K = 1); phần nâng cao chạy "
            "K-means trên mọi khung ổn định của từng nguyên âm với K = 2, 3, 4, 5 [[khởi tạo, seed]].",
            "Bước 4 – So khớp với 5 × K tâm bằng khoảng cách Euclid (nhóm tự cài đặt), chọn nhãn của "
            "tâm gần nhất."]),
    ("h2", "Kết quả"),
    ("tab", "b2acc", "Độ chính xác (%) trên tập kiểm thử theo số cụm K (N_MFCC = 13)",
     [0.20, 0.16, 0.16, 0.16, 0.16, 0.16],
     ["", "K = 1", "K = 2", "K = 3", "K = 4", "K = 5"],
     [["Accuracy (%)", "[[…]]", "[[…]]", "[[…]]", "[[…]]", "[[…]]"],
      ["Số tệp đúng", "[[…]]/70", "[[…]]/70", "[[…]]/70", "[[…]]/70", "[[…]]/70"]]),
    ("todo", "Chèn hình 5 vector MFCC trung bình trên cùng đồ thị, ma trận nhầm lẫn của K tốt nhất "
             "(tô nguyên âm đúng nhiều nhất và cặp nhầm nhiều nhất), và nhận xét so với Bài 1."),

    # ------------------------------------------------------------------ IV
    ("h1", "BÀI 3 – NHẬN DẠNG NGUYÊN ÂM BẰNG MFCC VÀ GMM–HMM"),
    ("h2", "Các bước thực hiện"),
    ("ul", ["**Bước 1 – Chuỗi đặc trưng.** Đọc WAV mono 16 kHz và cắt khoảng lặng hai đầu bằng RMS, "
            "với ngưỡng 30 dB dưới đỉnh. Giữ toàn bộ vùng còn lại theo đúng thứ tự khung. Trích 13 "
            "MFCC (Hamming 25/10 ms, N_FFT 512, 40 bộ lọc Mel), ghép thêm Δ và ΔΔ (cửa sổ 9 khung), "
            "rồi cắt lấy 13, 26 hoặc 39 chiều. Mỗi bản thu có từ 25 đến 304 khung (trung vị 50,5).",
            "**Bước 2 – Chuẩn hóa.** Trung bình và độ lệch chuẩn của từng chiều được học trên phần "
            "huấn luyện của mỗi fold (StandardScaler).",
            "**Bước 3 – Một GMM–HMM cho mỗi nguyên âm** @cite:3 @cite:6: hiệp phương sai đường chéo, "
            "chuyển trạng thái trái–phải (bắt đầu ở trạng thái 1, a_ii = 0,8, a_i,i+1 = 0,2). Mỗi "
            "chuỗi được chia đều theo thời gian thành nStates đoạn, và trung bình hoặc K-means của các "
            "khung trong đoạn làm giá trị khởi tạo. Chạy tối đa 60 vòng EM với ngưỡng dừng 0,1, seed 42.",
            "**Bước 4 – Nhận dạng.** Chọn HMM có log-likelihood lớn nhất.",
            "**Bước 5 – Chọn mô hình.** Dùng 4-fold GroupKFold theo người nói (7 người mỗi fold) và "
            "thử 27 tổ hợp N_MFCC ∈ {13, 26, 39} × nStates ∈ {3, 4, 5} × nMixes ∈ {1, 2, 3}. Xếp "
            "hạng theo tổng số tệp đúng trên 140 tệp; khi đồng điểm, ưu tiên mô hình nhỏ hơn.",
            "**Bước 6 – Huấn luyện lại và kiểm thử.** Huấn luyện lại cấu hình tốt nhất trên cả 140 tệp "
            "và lưu thành `outputs/vowel_hmm.joblib`. Notebook kiểm thử nạp gói này trong một kernel "
            "mới và chấm 70 tệp."]),
    ("h2", "Chọn siêu tham số bằng 4-fold validation"),
    ("tab", "b3grid", "Độ chính xác 4-fold (%) theo {N_MFCC, nStates, nMixes} trên 140 tệp huấn luyện",
     [0.22, 0.22, 0.18, 0.19, 0.19],
     ["N_MFCC", "nStates", "nMixes = 1", "nMixes = 2", "nMixes = 3"],
     [["13", "3", "86,43", "86,43", "87,86"],
      ["13", "4", "88,57", "88,57", "88,57"],
      ["13", "5", "91,43", "87,14", "87,14"],
      ["26", "3", "84,29", "87,86", "91,43"],
      ["26", "4", "90,00", "92,14", "90,71"],
      ["26", "5", "85,00", "{g}**92,86**", "90,00"],
      ["39", "3", "82,86", "87,86", "89,29"],
      ["39", "4", "87,86", "89,29", "90,71"],
      ["39", "5", "80,00", "90,00", "89,29"]]),
    ("p", "Cấu hình tốt nhất là **26 chiều, 5 trạng thái, 2 Gauss** với 130/140 tệp đúng (92,86 %); "
          "độ chính xác bốn fold là 94,29 / 94,29 / 97,14 / 85,71 %. Bốn cấu hình đứng đầu chỉ cách "
          "nhau tối đa 2 tệp, ít hơn chênh lệch giữa các fold. Với 1 Gauss, thêm ΔΔ (39 chiều) cho "
          "kết quả thấp nhất (80,00–87,86 %). Trong 540 lượt huấn luyện khi validation, có 35 lượt "
          "log-likelihood giảm nhẹ ở vòng cuối, mức giảm lớn nhất là 0,23."),
    ("h2", "Hội tụ EM và kết quả trên tập kiểm thử"),
    ("p", "Khi huấn luyện lại 5 HMM trên cả 140 tệp, EM dừng sau 35, 21, 54, 55 và 48 vòng lần lượt cho "
          "/a/, /e/, /i/, /o/, /u/. Mức tăng log-likelihood ở vòng cuối của mỗi mô hình đều dưới 0,1 "
          "(@fig:b3em)."),
    ("fig", "b3em", "b3_em.png", 0.82, "Log-likelihood của 5 HMM qua các vòng EM khi huấn luyện lại"),
    ("p", "Trên 70 tệp của 14 người kiểm thử, mô hình nhận đúng **68/70 tệp (97,14 %)**. /e/, /o/ và "
          "/u/ đúng 14/14. Hai lỗi là một tệp /a/ → /o/ và một tệp /i/ → /u/ (@fig:b3cm)."),
    ("fig", "b3cm", "b3_confusion.png", 0.42,
     "Ma trận nhầm lẫn Bài 3 trên tập kiểm thử (xanh: lớp đúng nhiều nhất; cam: cặp nhầm nhiều nhất)"),

    # ------------------------------------------------------------------ V
    ("h1", "BÀI 4 – NHẬN DẠNG 52 TỪ ĐƠN BẰNG MFCC VÀ GMM–HMM"),
    ("h2", "Phân tích dữ liệu trước khi huấn luyện"),
    ("p", "Trước khi thiết kế mô hình, nhóm phân tích 1040 tệp huấn luyện trong notebook `eda_b4.ipynb`. "
          "@tab:b4eda tóm tắt các đặc điểm ảnh hưởng tới thiết kế. Các số liệu \"thăm dò\" trong bảng "
          "đến từ HMM 1 Gauss chạy 5-fold theo người nói ngay trong notebook, chỉ dùng để so sánh "
          "tương đối."),
    ("tab", "b4eda", "Đặc điểm dữ liệu Bài 4 và hệ quả cho thiết kế",
     [0.58, 0.42],
     ["Quan sát (số liệu đo trên 1040 tệp)", "Hệ quả"],
     [["Đủ 20 × 52 tệp, cùng định dạng 16 kHz mono 16 bit, không trùng nội dung; chỉ 1 tệp bị cắt đỉnh "
       "(N15, 6 mẫu).", "Dùng toàn bộ dữ liệu."],
      ["Tiếng nói chỉ chiếm khoảng 30 % thời lượng (trung vị 0,51 s); lặng đầu 0,61 s, lặng cuối "
       "0,55 s.", "Bắt buộc tách tiếng nói. Thăm dò: dùng cả tệp đạt 66,54 %, sau VAD đạt 76,83–80,19 %."],
      ["34–49 % năng lượng khoảng lặng nằm dưới 150 Hz; có tiếng ù (G36, O38) và tiếng click (Q09, "
       "L38).", "VAD theo năng lượng toàn dải cắt sai (@fig:b4vad)."],
      ["F0 chia người nói thành 2 nhóm: A B C D E F H L P T (229–240 Hz) và G I J K M N O Q R S "
       "(104–145 Hz). Nhóm giọng trầm nhỏ tiếng hơn tới 10 dB, SNR thấp hơn khoảng 10 dB và đọc "
       "nhanh hơn khoảng 20 %.", "Chia fold theo người nói và theo dõi lỗi riêng theo từng nhóm."],
      ["Độ dài từ trung vị khoảng 50 khung, ngắn nhất là \"Giúp\" (khoảng 20 khung); tương quan "
       "giữa độ dài và số âm vị ρ = −0,13.", "Không chọn nStates theo số âm vị; nStates phải nhỏ hơn "
       "số khung của từ ngắn nhất."],
      ["Tỉ lệ phương sai MFCC (η²) do người nói 0,30, do từ 0,38. Sau khi trừ trung bình theo người "
       "nói, η² người nói ≈ 0,001 và η² từ = 0,55.", "Chuẩn hóa cepstrum là bước quan trọng."],
      ["Có 29 cặp tối thiểu (Dừng–Ngừng, To–O, Sai–Hai, Ba–A…) và các nhóm vần /ai/ × 5, /o/ × 4.",
       "Dự báo trước các cặp dễ nhầm."]]),
    ("fig", "b4vad", "b4_vad.png", 1.0,
     "Biên tiếng nói do VAD năng lượng toàn dải (v1, đỏ) và VAD dải 150–4000 Hz hai ngưỡng (v2, xanh) "
     "tìm được trên các tệp có tiếng ù hoặc tiếng click"),
    ("fig", "b4spk", "b4_speakers.png", 1.0,
     "Hai nhóm người nói: cây phân cấp và PCA của trung bình MFCC c1–c12 theo người nói (trái, giữa); "
     "độ chính xác LDA-LOSO theo người nói (phải)"),
    ("h2", "Quy trình cơ sở V0"),
    ("ul", ["**Bước 1 – Nhãn.** Đọc bảng trong TextLabels.docx để ánh xạ VC0NN thành từ (01 Chủ … 52 "
            "Thổ địa). Tên tệp X/XNN.wav cho biết người nói X và mã từ NN.",
            "**Bước 2 – Tiền xử lý.** Trừ thành phần DC, cắt lặng bằng `librosa.effects.trim` với "
            "ngưỡng 30 dB và lề 30 ms, chuẩn hóa biên độ theo đỉnh, rồi tiền nhấn với hệ số 0,97.",
            "**Bước 3 – MFCC 39 chiều.** 13 MFCC (Hamming 25/10 ms, N_FFT 512, 40 bộ lọc Mel) cùng với "
            "Δ và ΔΔ (cửa sổ 9 khung). Bước này dùng chung một hàm cho cả hai notebook train và test.",
            "**Bước 4 – Chuẩn hóa toàn cục.** StandardScaler được học trên phần huấn luyện của fold.",
            "**Bước 5 – 52 GMM–HMM trái–phải.** Cấu hình và cách khởi tạo giống Bài 3, tối đa 30 vòng "
            "EM, seed 42. Nhận dạng bằng arg max log-likelihood trên 52 mô hình, tương tự mô-đun nhận dạng từ rời rạc trong @cite:3.",
            "**Bước 6 – Đánh giá.** 5-fold GroupKFold theo người nói (xáo trộn, seed 42) với các fold "
            "{A B P R}, {D F I L}, {C N Q S}, {E J M T}, {G H K O}. Mỗi tệp được dự đoán đúng một lần, "
            "nên mỗi cấu hình có 1040 dự đoán."]),
    ("h2", "Chọn siêu tham số nStates và nMixes"),
    ("p", "Lưới đầu tiên trên quy trình V0 (@tab:b4grid0) cho thấy độ chính xác tăng theo cả số trạng "
          "thái lẫn số Gauss. Cấu hình 7 × 3 tốt nhất với 776/1040 tệp (74,62 %), nhưng fold {G H K O} "
          "chỉ đạt 55,29 %. Trong thăm dò ở notebook EDA, đặt số trạng thái theo số âm vị (2·n_phon + "
          "2) cho 84,42 %, thấp hơn khi dùng số trạng thái chung 10–14 (86,63–86,92 %) trong cùng điều "
          "kiện. Vì vậy nhóm dùng một số trạng thái chung cho cả 52 từ."),
    ("tab", "b4grid0", "Độ chính xác 5-fold (%) của V0 theo nStates × nMixes",
     [0.25, 0.25, 0.25, 0.25],
     ["nStates", "nMixes = 1", "nMixes = 2", "nMixes = 3"],
     [["3", "47,40", "68,46", "72,21"],
      ["5", "62,02", "71,92", "72,98"],
      ["7", "69,90", "72,21", "{g}**74,62**"]]),
    ("p", "Sau khi đổi đặc trưng ở V1–V2 và thêm sàn phương sai, lưới được quét lại quanh 7 trạng thái "
          "(@tab:b4grid3). Ở bước này, 2 Gauss tốt hơn 3 Gauss ở cả ba mức nStates. Cấu hình **7 trạng "
          "thái × 2 Gauss** được giữ cho các bước sau."),
    ("tab", "b4grid3", "Độ chính xác 5-fold (%) theo nStates × nMixes ở V3 (đặc trưng V2-C, sàn phương sai 0,05)",
     [0.25, 0.25, 0.25, 0.25],
     ["nStates", "nMixes = 1", "nMixes = 2", "nMixes = 3"],
     [["6", "78,27", "82,40", "81,35"],
      ["7", "79,04", "{g}**82,60**", "82,21"],
      ["8", "80,77", "82,50", "80,48"]]),
    ("h2", "Các bước cải tiến V1–V5"),
    ("p", "Mỗi phiên bản thay đúng một khâu và được so sánh với phiên bản trước trên cùng 5 fold, theo "
          "từng tệp (@tab:b4ver). Cột \"Sửa / làm sai\" đếm số tệp đổi từ sai sang đúng và từ đúng sang "
          "sai."),
    ("tab", "b4ver", "Các phiên bản của Bài 4 (5-fold theo người nói, 1040 tệp)",
     [0.08, 0.52, 0.16, 0.10, 0.14],
     ["Bản", "Thay đổi", "Accuracy (%)", "Δ (điểm)", "Sửa / làm sai"],
     [["V0", "Cắt lặng trim 30 dB, 7 trạng thái × 3 Gauss, 30 vòng EM", "74,62", "–", "–"],
      ["V1", "VAD thích nghi: nền nhiễu ước lượng từ 150 ms ở hai đầu; ngưỡng bật = nền + 12 dB, ngưỡng "
             "tắt = nền + 7 dB; nối các khoảng ngắt < 120 ms; mỗi vùng cần ≥ 30 ms vượt ngưỡng bật",
       "78,94", "+4,33", "108 / 63"],
      ["V2-C", "Trừ 0,5 × trung bình có trọng số của C1–C12 trong từng tệp; khung biến thiên phổ nhanh có "
               "trọng số lớn hơn. (Thay C0 bằng log-energy chỉ đạt 80,00 %.)",
       "81,73", "+2,79", "57 / 28"],
      ["V3", "Sàn phương sai 0,05, tối đa 60 vòng EM, quét lại lưới và chọn 7 × 2", "82,60", "+0,87", "40 / 31"],
      ["**V4**", "Tăng cường dữ liệu huấn luyện: đổi tốc độ 0,9× và 1,1× bằng lấy mẫu lại, cùng một "
                 "bản trộn nhiễu nền lấy từ khoảng lặng của người nói train ở SNR 20 dB",
       "**86,44**", "+3,85", "64 / 24"],
      ["V5", "VTLN theo từng tệp, α ∈ {0,9; 0,95; 1; 1,05; 1,1} (không chọn)", "86,06", "−0,38", "29 / 33"]]),
    ("p", "Ở V4, nếu chỉ đổi tốc độ thì đạt 85,38 %, chỉ thêm nhiễu thì đạt 83,08 %, kết hợp cả hai thì "
          "đạt 86,44 %. Kết hợp cả hai cải thiện mọi fold so với V3, trong đó fold {G H K O} tăng từ "
          "72,12 % lên 79,81 % (@tab:b4fold). @fig:b4prog tách độ chính xác theo hai nhóm người nói: "
          "nhóm giọng cao gần như không đổi (98–99 %), còn toàn bộ phần tăng đến từ nhóm giọng trầm "
          "(51,0 % → 73,7 %)."),
    ("tab", "b4fold", "Độ chính xác (%) theo fold của V3 và các biến thể tăng cường dữ liệu V4",
     [0.10, 0.18, 0.18, 0.18, 0.18, 0.18],
     ["Fold", "Người nói", "V3", "V4-Tốc độ", "V4-Nhiễu", "V4 (cả hai)"],
     [["1", "A B P R", "89,90", "92,31", "92,31", "92,31"],
      ["2", "D F I L", "79,81", "82,69", "79,33", "82,69"],
      ["3", "C N Q S", "81,25", "83,17", "78,85", "84,62"],
      ["4", "E J M T", "89,90", "91,35", "89,42", "92,79"],
      ["5", "G H K O", "72,12", "77,40", "75,48", "79,81"],
      ["Tổng", "20 người", "82,60", "85,38", "83,08", "**86,44**"]]),
    ("fig", "b4prog", "b4_tien_trinh.png", 0.85,
     "Độ chính xác 5-fold qua các phiên bản V0–V4, tách theo hai nhóm người nói"),
    ("h2", "Kết quả chi tiết của cấu hình được chọn (V4)"),
    ("p", "V4 nhận đúng **899/1040 tệp (86,44 %)**. Nhóm giọng cao đạt 516/520 (99,23 %), trong đó 7 người "
          "đạt 100 %. Nhóm giọng trầm đạt 383/520 (73,65 %). Thấp nhất là người nói I với 16/52 (30,77 %), "
          "sau đó là K (63,46 %) và R (71,15 %) (@fig:b4spkacc). Theo từ, 4 từ đúng 20/20 là Cuối, Xóa, "
          "Mục và Thổ địa; thấp nhất là Kế và Tới (12/20), rồi To (14/20)."),
    ("fig", "b4spkacc", "b4_theo_nguoi_noi.png", 0.85, "Độ chính xác theo người nói của V0 và V4"),
    ("p", "Ma trận nhầm lẫn 52 × 52 gộp từ 5 fold được trình bày ở @fig:b4cm. Cặp nhầm nhiều nhất là "
          "Kế → Tiếp (4 lần). Tiếp theo, mỗi cặp 3 lần, là Một → Bốn, Sai → Xóa, To → Bốn, Tới → Tươi "
          "và Vào → Ba. Phần lớn các cặp này có chung nguyên âm hoặc chung vần, đúng như phân tích dữ "
          "liệu đã dự báo."),
    ("fig", "b4cm", "b4_confusion.png", 0.95,
     "Ma trận nhầm lẫn 52 × 52 của V4 trên 5-fold validation (viền xanh: từ đúng nhiều nhất; viền cam: "
     "cặp nhầm nhiều nhất)"),
    ("h2", "Huấn luyện lại trên toàn bộ tập huấn luyện"),
    ("p", "Nhóm huấn luyện lại 52 HMM (7 trạng thái × 2 Gauss, sàn phương sai 0,05, tối đa 60 vòng EM) "
          "trên cả 20 người nói. Dữ liệu gồm 1040 tệp gốc, 2080 bản đổi tốc độ và 1040 bản thêm nhiễu, "
          "tổng cộng 4160 chuỗi. Gói `model.joblib` lưu bộ chuẩn hóa, 52 HMM, thứ tự nhãn và cấu hình "
          "trích đặc trưng để notebook kiểm thử dùng lại. EM chạy từ 27 đến 60 vòng (trung vị 53), và "
          "log-likelihood tăng chủ yếu trong khoảng 10 vòng đầu (@fig:b4em). 20/52 mô hình dừng ở giới "
          "hạn 60 vòng, nhưng đường cong của chúng đã gần phẳng."),
    ("fig", "b4em", "b4_em.png", 1.0, "Log-likelihood của 52 HMM qua các vòng EM khi huấn luyện lại (V4)"),
    ("h2", "Kiểm thử trên tập của giảng viên"),
    ("todo", "Điền tại buổi thi: đặt dữ liệu vào data/bai4/test, mở test.ipynb trong kernel mới, nạp "
             "model.joblib, dự đoán rồi mới đối chiếu nhãn. Ghi số người nói, số tệp, số tệp đúng, "
             "accuracy (%), chèn ma trận nhầm lẫn 52 × 52 và các cặp nhầm nhiều nhất."),
    ("tab", "b4test", "Kết quả trên tập kiểm thử Bài 4",
     [0.25, 0.25, 0.25, 0.25],
     ["Số người nói", "Số tệp", "Số tệp đúng", "Accuracy (%)"],
     [["[[…]]", "[[…]]", "[[…]]", "[[…]]"]]),

    # ------------------------------------------------------------------ VI
    ("h1", "MÃ CHƯƠNG TRÌNH CÀI ĐẶT CÁC THUẬT TOÁN"),
    ("p", "Mã nguồn đầy đủ nằm trên GitHub tại [[đường dẫn kho mã]]. @tab:code liệt kê các tệp và "
          "hàm tương ứng với từng bước đã mô tả."),
    ("tab", "code", "Vị trí cài đặt các bước trong mã nguồn",
     [0.08, 0.40, 0.52],
     ["Bài", "Tệp", "Hàm / nội dung"],
     [["1", "bai1/fft_baseline.py, fft_v3.py, fft_v4.py; train(_vN).ipynb, test(_vN).ipynb",
       "short_time_energy_db, detect_vowel, segment_vowel (bước 1); fft_magnitudes, recording_vectors "
       "(bước 2–3, chuẩn hóa RMS); recording_vectors_v3, band_mask, choose_weights (V3, V4)"],
      ["2", "bai2/train.ipynb, test.ipynb", "[[bổ sung]]"],
      ["3", "bai3/vowel_audio.py, vowel_hmm.py, vowel_evaluation.py",
       "extract_features (bước 1); fit_hmm, train_recognizer, cross_validate (bước 2–5); evaluate (bước 6)"],
      ["4", "bai4/eda_b4.ipynb; word_audio.py, word_hmm.py, word_v1–v5.py; train.ipynb, test.ipynb",
       "Phân tích dữ liệu; prepare_waveform, _adaptive_bounds, _apply_weighted_cmn, extract_features; "
       "fit_hmm, fit_recognizer, cross_validate, save_model / load_model; tăng cường dữ liệu (V4)"]]),
    ("p", "Đoạn mã dưới đây khởi tạo một GMM–HMM trái–phải từ các chuỗi MFCC của một từ. Bài 3 và Bài 4 "
          "dùng cùng cách khởi tạo này."),
    ("code", '''def fit_hmm(sequences, config, em):
    n_states, n_mixes = config.n_states, config.n_mixes
    lengths = [len(s) for s in sequences]
    model = FlooredGMMHMM(n_components=n_states, n_mix=n_mixes,
                          covariance_type="diag", n_iter=em.max_iterations,
                          tol=0.1, random_state=42,
                          init_params="", params="tmcw")
    model.variance_floor = em.variance_floor
    # Trái–phải: bắt đầu ở trạng thái 1, chỉ ở lại hoặc sang trạng thái kế tiếp
    model.startprob_ = np.eye(n_states)[0]
    model.transmat_ = np.diag(np.full(n_states, 0.8)) \\
                    + np.diag(np.full(n_states - 1, 0.2), 1)
    model.transmat_[-1, -1] = 1.0
    # Khởi tạo phát xạ: chia đều mỗi chuỗi theo thời gian thành n_states đoạn
    segments = [np.array_split(s, n_states) for s in sequences]
    means, variances = [], []
    for parts in zip(*segments):
        frames = np.concatenate(parts)
        centers = (frames.mean(0, keepdims=True) if n_mixes == 1 else
                   KMeans(n_mixes, n_init=3, random_state=42).fit(frames).cluster_centers_)
        means.append(centers)
        variances.append(np.tile(np.maximum(frames.var(0), 0.05), (n_mixes, 1)))
    model.means_, model.covars_ = np.stack(means), np.stack(variances)
    model.weights_ = np.full((n_states, n_mixes), 1 / n_mixes)
    model.fit(np.concatenate(sequences), lengths)   # EM trên mọi bản thu của từ
    return model'''),

    # ------------------------------------------------------------------ VII
    ("h1", "KẾT LUẬN"),
    ("ul", ["**Bài 1:** V5 (chuẩn hóa RMS + nén căn bậc hai, N_FFT = 512) đạt 94,29 % trên tập kiểm thử "
            "và 91,43 % LOSO. N_FFT không ảnh hưởng tới độ chính xác. Chuẩn hóa RMS (+7,14 điểm) và nén "
            "căn (+5,71 điểm so với V2) là hai thay đổi hiệu quả nhất.",
            "**Bài 2:** [[tóm tắt kết quả theo K]].",
            "**Bài 3:** GMM–HMM 26 chiều, 5 trạng thái, 2 Gauss đạt 92,86 % khi 4-fold validation và "
            "97,14 % trên tập kiểm thử, cao hơn so khớp mẫu FFT của Bài 1.",
            "**Bài 4:** 52 GMM–HMM 7 trạng thái × 2 Gauss đạt 86,44 % trên 5-fold theo người nói. Hai "
            "bước đóng góp nhiều nhất là VAD thích nghi (+4,33 điểm) và tăng cường dữ liệu (+3,85 điểm). "
            "Lỗi tập trung ở nhóm giọng trầm và ở các cặp từ cùng vần."]),
    ("p", "Hướng phát triển cho Bài 4: (1) chuẩn hóa cepstrum theo từng người nói khi kiểm thử. Tập "
          "kiểm thử có thư mục riêng cho mỗi người nói, và thăm dò trong notebook EDA cho thấy bước này "
          "nâng độ chính xác từ 80,19 % lên 84,23 % trong cùng điều kiện; (2) VAD lọc dải 150–4000 Hz để "
          "loại tiếng ù tần thấp; (3) hoàn thiện Bài 2 và chạy kiểm thử Bài 4 tại buổi thi."),
]

REFERENCES = [
    "A Second Hands-on Lab on Speech Processing: Frequency-domain Processing, 2021, phần 1. "
    "https://www.csd.uoc.gr/~hy578/2021/Project0_Part2.pdf",
    "K. Prahallad, \"Spectrogram, Cepstrum and Mel-Frequency Analysis\", slide bài giảng, Carnegie "
    "Mellon University, slide 16–49.",
    "Lê Vũ Công Hòa và cộng sự, \"Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo "
    "điện tử cho người khiếm thị\", Hội thảo CITA, 2017.",
    "Ninh Khánh Duy, Nguyễn Bình Thiên, \"So sánh phương pháp dùng đường bao phổ và phương pháp ảnh phổ "
    "trong tìm kiếm âm nhạc\", Hội thảo CITA, 2021.",
    "Ninh Khánh Duy, \"Chapter 6 – Speech Signal Processing\", slide học phần Xử lý tiếng nói.",
    "hmmlearn developers, hmmlearn 0.3.3 documentation. https://hmmlearn.readthedocs.io",
    "B. McFee và cộng sự, librosa 0.11 documentation. https://librosa.org/doc",
    "Prasetio, Widasari, Signals, 2026, mục 3.1, công thức (2) [[bổ sung tên bài, tập, trang]].",
    "J. Hillenbrand và cộng sự, 2011, mục III, hình 7 [[bổ sung tên bài, tạp chí]].",
    "A. Subramanya và cộng sự, 2008, mục 3.1, công thức (1) [[bổ sung tên bài, hội nghị]].",
    "Lambropoulos và cộng sự, Interspeech 2024, mục 2–3 (đặc trưng BLCC theo dải) [[bổ sung tên bài]].",
    "Fan và cộng sự, \"DBHN-Net\", 2026, mục IV.B [[bổ sung tên bài, nơi công bố]].",
]
