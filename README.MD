# Phân tích phổ và nhận dạng tiếng nói

## Thông tin học phần và nhóm thực hiện

- **Tên học phần:** Xử lý tiếng nói
- **Lớp học phần:** 1021693.2610.23.14
- **Tên đề tài (bài báo):** Nhận dạng nguyên âm và từ đơn tiếng Việt không phụ thuộc người nói dùng đặc trưng FFT, MFCC và mô hình Markov ẩn (HMM)
- **Nhóm:** 12
- **Giảng viên hướng dẫn:** TS. Ninh Khánh Duy

### Danh sách thành viên nhóm

- **Theo dõi đóng góp mã nguồn (Contributors):** [Biểu đồ đóng góp của nhóm](https://github.com/haduckien-raccoon/XLTN-CK-2026/graphs/contributors)

| STT | Họ và tên | MSSV | GitHub ID | Lịch sử commit (Contribution) | Phụ trách chính |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | Hà Đức Kiên | 102230194 | [@haduckien-raccoon](https://github.com/haduckien-raccoon) (`144927850`) | [Xem commits](https://github.com/haduckien-raccoon/XLTN-CK-2026/commits?author=haduckien-raccoon) | Bài 1 (FFT) & Bài 4 (HMM 52 từ) |
| 2 | Huỳnh Thảo Nhi | 102230258 | [@dlthaonhi](https://github.com/dlthaonhi) (`156653580`) | [Xem commits](https://github.com/haduckien-raccoon/XLTN-CK-2026/commits?author=dlthaonhi) | Bài 2 (MFCC + K-means) & Bài 4 (HMM 52 từ) |
| 3 | Biện Cao Cường | 102230178 | [@CuongBien](https://github.com/CuongBien) (`216038726`) | [Xem commits](https://github.com/haduckien-raccoon/XLTN-CK-2026/commits?author=CuongBien) | Bài 3 (HMM nguyên âm) & Bài 4 (HMM 52 từ) |

---

Đồ án cuối kỳ môn Xử lý tiếng nói nghiên cứu cách nhận ra âm hoặc từ do một người mới phát âm. Ví dụ, khi nhận một tệp ghi âm có khoảng lặng ở hai đầu và âm /a/ ở giữa, chương trình cần dự đoán nhãn `a` dù người nói chưa xuất hiện trong tập huấn luyện.

Ba bài đầu cùng nhận dạng năm nguyên âm **a, e, i, o, u**. Nhóm sẽ so sánh độ chính xác của ba phương pháp và tìm những cặp nguyên âm dễ nhầm. Bài 4 mở rộng sang **52 từ đơn** và yêu cầu chạy trên dữ liệu thầy cung cấp tại buổi thi. Các notebook hiện là khung để nhóm triển khai thí nghiệm.

## Tóm tắt yêu cầu của bốn bài tập

Mỗi người tự chọn một trong ba bài đầu và làm độc lập trong thư mục tương ứng. “Thành viên 1”, “Thành viên 2” và “Thành viên 3” là cách gọi theo số bài đã chọn. Bài 4 do cả nhóm thực hiện.

| Bài · Trọng số · Phụ trách | Câu hỏi nghiên cứu | Yêu cầu theo đề | Tài liệu nên đọc |
| --- | --- | --- | --- |
| [Bài 1 · FFT](bai1/train.ipynb) · 20% · Thành viên 1 | Số điểm FFT ảnh hưởng thế nào đến khả năng phân biệt nguyên âm? | Tách nguyên âm khỏi khoảng lặng, lấy ⅓ giữa và tính FFT từng khung. Lấy trung bình theo khung rồi theo người nói để có 5 mẫu. Chọn nhãn có khoảng cách Euclid nhỏ nhất. Vẽ 5 mẫu trên cùng đồ thị và lập bảng độ chính xác với FFT 512, 1024 và 2048 điểm. | [[1]][tl1] phần 1 về spectrogram. [[4]][tl4] mục 2 về so khớp mẫu. |
| [Bài 2 · MFCC](bai2/train.ipynb) · 30% · Thành viên 2 | Nhiều mẫu đại diện cho mỗi nguyên âm có cải thiện độ chính xác so với một mẫu trung bình? | Trích 13 hệ số MFCC từ từng khung ở ⅓ giữa vùng nguyên âm, so khớp theo khoảng cách Euclid và vẽ 5 mẫu trung bình trên cùng đồ thị. Phần nâng cao dùng K-means trên các khung của từng nguyên âm với K = 2, 3, 4, 5. Tự cài bước so khớp với 5 × K tâm và lập bảng độ chính xác theo K. | [[2]][tl2] slide 16–49 về đường bao phổ và MFCC. [[4]][tl4] mục 2 và 3.1 về so khớp và K-means. |
| [Bài 3 · HMM nguyên âm](bai3/train.ipynb) · 20% · Thành viên 3 | Khi giữ thứ tự các khung âm, cấu hình mô hình Markov ẩn (HMM) nào nhận dạng tốt nhất người nói mới? | Huấn luyện một HMM cho mỗi nguyên âm. Thử MFCC 13, 26, 39 chiều (thêm đặc trưng động bậc 1, rồi bậc 2), 3–5 trạng thái và 1–3 thành phần Gauss mỗi trạng thái. | [[3]][tl3] mục 2 về HMM và mục 4.2 về huấn luyện. Phần yêu cầu của đề còn dẫn [[4]][tl4] cho mô hình tìm kiếm âm thanh. |
| [Bài 4 · HMM từ đơn](bai4/train.ipynb) · 30% · Cả nhóm | Cần bao nhiêu trạng thái HMM để nhận dạng từng từ trong bộ 52 từ? | Huấn luyện một HMM cho mỗi từ với MFCC cố định 39 chiều. Thử dải số trạng thái phù hợp với số âm vị của từ và 1–3 thành phần Gauss mỗi trạng thái. Kiểm thử tại chỗ trên dữ liệu thầy phát đầu buổi thi. | [[3]][tl3] mục 2.3 về nhận dạng tiếng nói rời rạc và mục 4 về huấn luyện, kiểm thử. |

- **Cả bốn bài** đều xuất nhãn dự đoán cho từng tệp, độ chính xác tổng hợp (%) và ma trận nhầm lẫn của cấu hình tốt nhất. Với bài 1–3, ghi đúng/sai theo nhãn trong tên tệp và làm nổi bật nguyên âm được nhận dạng đúng nhiều nhất cùng trường hợp nhầm nhiều nhất trong ma trận 5 × 5.
- **Riêng bài 3 và 4**, dùng tập xác thực hoặc kiểm định chéo k-fold trên dữ liệu huấn luyện để lập bảng độ chính xác theo bộ siêu tham số. Nhóm chia dữ liệu theo người nói để đánh giá trên giọng mới. Vẽ log-likelihood của mỗi HMM qua các vòng lặp EM. Sau khi chọn cấu hình, huấn luyện lại trên toàn bộ tập huấn luyện rồi mới đánh giá trên tập kiểm thử.

## Dữ liệu tải về

- **Bài 1–3 · Nguyên âm.** Tải cả hai thư mục `NguyenAmHuanLuyen-16k` và `NguyenAmKiemThu-16k` vào `data/`. Tập huấn luyện có 140 tệp của 28 người nói, tập kiểm thử có 70 tệp của 14 người nói. [Tập huấn luyện và kiểm thử nguyên âm trên Google Drive](https://drive.google.com/drive/folders/1SusNXGZsUWVgtVE_mUZZauQDS5zrR7bq)
- **Bài 4 · Từ đơn.** Đặt dữ liệu huấn luyện vào `data/bai4/train/`, giữ nguyên thư mục người nói và tệp nhãn `TextLabels`. Thầy phát tập kiểm thử riêng vào đầu buổi thi. [Tập huấn luyện từ đơn trên Google Drive](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc)

## Bài 4 · Cả nhóm nhận dạng 52 từ đơn

1. **Chuẩn bị dữ liệu và công cụ.** Mỗi người trong số 20 người nói A–T có bản ghi cho 52 từ. Đối chiếu bản ghi với nhãn trong `TextLabels`. Viết hàm đọc âm thanh và trích MFCC 39 chiều để cả hai notebook xử lý một tệp theo cùng cách.
2. **Bàn giao trước buổi thi.** Lưu 52 mô hình đã huấn luyện cùng thứ tự nhãn và cấu hình trích đặc trưng vào `bai4/outputs/model.joblib`.
3. **Kiểm thử độc lập.** Một thành viên khác mở phiên Jupyter mới để chạy thử gói mô hình đã bàn giao. Tại buổi thi, nạp gói này, dự đoán từng tệp thầy phát và xuất độ chính xác cùng ma trận nhầm lẫn 52 × 52. [Notebook kiểm thử](bai4/test.ipynb)

## Tạo và bật môi trường ảo trên máy cá nhân

Dùng Bash (Linux, macOS hoặc WSL trên Windows) và Python 3.12 có `venv`. Mỗi thành viên tạo môi trường riêng cho **bài mình chọn** và **bài 4** trên máy của mình. Các ví dụ dưới đây bắt đầu tại thư mục gốc `CK/` và dùng `bai1`. Thay tên thư mục bằng bài cần mở.

### Cách nhanh bằng script
```bash
bash setup.sh bai1
```

Script tự tạo `bai1/.venv/` ở lần đầu, kích hoạt môi trường cho phiên JupyterLab, cài thư viện của bài rồi mở JupyterLab. Có thể chạy lại lệnh này sau khi `requirements.txt` thay đổi.

### Tạo và bật thủ công trong terminal

Lần đầu trên máy, chạy lần lượt các lệnh sau. File `requirements.txt` của bài đã bao gồm thư viện notebook dùng chung ở thư mục gốc.

```bash
cd bai1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab train.ipynb
```

**Những lần sau**, mở terminal mới tại `CK/`, bật lại môi trường đã tạo rồi mở notebook.

```bash
cd bai1
source .venv/bin/activate
python -m jupyterlab train.ipynb
```

Để kiểm tra môi trường đang bật, chạy `command -v python` sau lệnh `source`. Đường dẫn phải kết thúc bằng `bai1/.venv/bin/python` nếu đang làm bài 1. Khi làm xong, dừng JupyterLab bằng `Ctrl+C`, xác nhận nếu được hỏi, rồi gõ `deactivate` để thoát môi trường đã bật thủ công.

Trước khi bàn giao, khởi động lại kernel và chạy notebook từ đầu. Xem quy ước phối hợp trong [AGENTS.MD](AGENTS.MD). Vị trí đặt dữ liệu, các cấu hình cần thử và cách mở bài 4 trên máy thi được ghi trong [ARCHITECTURE.MD](ARCHITECTURE.MD).

Nhóm nộp mã nguồn trên GitHub, báo cáo PDF tối đa 20 trang và slide PDF. Báo cáo trình bày các bước đã thực hiện kèm hình và số liệu từ thí nghiệm. [Đề gốc của thầy](<require4teacher/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx>)

## Tài liệu tham khảo theo số hiệu trong đề

- **[1]** *A Second Hands-on Lab on Speech Processing: Frequency-domain Processing* (2021). Phần 1.1 trình bày cách biểu diễn tín hiệu theo thời gian và tần số bằng spectrogram. [Bản PDF][tl1]
- **[2]** Kishore Prahallad, *Spectrogram, Cepstrum and Mel-Frequency Analysis*. Đề chỉ định slide 16–49 cho bài 2. [Bản PDF][tl2]
- **[3]** Lê Vũ Công Hòa và cộng sự, *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị*, CITA 2017. [Bản PDF][tl3]
- **[4]** Ninh Khánh Duy và Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021. [Bản PDF][tl4]

Ở bước tách nguyên âm khỏi khoảng lặng của bài 1 và 2, đề còn dẫn slide học phần [Chapter 6 — Speech Signal Processing][chapter6].

[tl1]: <Tai lieu tham khao/Tai lieu tham khao/Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf>
[tl2]: <Tai lieu tham khao/Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>
[tl3]: <Tai lieu tham khao/Tai lieu tham khao/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>
[tl4]: <Tai lieu tham khao/Tai lieu tham khao/CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf>
[chapter6]: <Tai lieu tham khao/Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>
