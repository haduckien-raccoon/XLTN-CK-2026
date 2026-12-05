# Khung dự án xử lý tiếng nói

```text
CK/
├── AGENTS.MD             Quy ước và phân công dự kiến
├── ARCHITECTURE.MD       Cách chạy, bố trí dữ liệu và đầu ra
├── setup.sh              Tạo môi trường của bài và mở JupyterLab
├── requirements.txt      Thư viện notebook dùng chung
├── .gitignore
├── require4teacher/      Đề gốc của thầy
├── bai1/                 requirements.txt, train.ipynb
├── bai2/                 requirements.txt, train.ipynb
├── bai3/                 requirements.txt, train.ipynb
└── bai4/                 requirements.txt, train.ipynb, test.ipynb
```

## Mở một bài trên máy cá nhân

Chuẩn bị Bash và Python 3.12 có mô-đun `venv` (Windows có thể dùng WSL). Từ thư mục `CK/`, chạy lệnh sau, thay `bai1` bằng bài cần mở.

```bash
bash setup.sh bai1
```

Script tạo `.venv/` bên trong bài ở lần đầu, kích hoạt nó, cài `requirements.txt` của bài rồi mở JupyterLab tại thư mục bài. Mỗi file requirements của bài nạp bộ thư viện notebook từ thư mục gốc qua `-r ../requirements.txt`. Những lần chạy sau sẽ dùng lại môi trường đó. Lần cài đầu cần mạng để tải các gói. Dừng JupyterLab bằng `Ctrl+C` trong terminal đã mở nó.

## Dữ liệu và kết quả trên từng máy

| Vị trí tính từ `CK/` | Nội dung |
| --- | --- |
| `data/NguyenAmHuanLuyen-16k/`, `data/NguyenAmKiemThu-16k/` | Dữ liệu chung, chỉ đọc cho bài 1–3. Tập huấn luyện có 28 người (140 tệp), tập kiểm thử có 14 người (70 tệp). |
| `data/bai4/train/` | Dữ liệu bài 4 của 20 người nói A–T, mỗi người đọc 52 từ. Giữ cấu trúc thư mục và tệp `TextLabels` của thầy. |
| `data/bai4/test/` | Tập thầy phát đầu buổi thi, có cùng cấu trúc với tập huấn luyện. Có thể trỏ `TEST_DIR` trong notebook tới vị trí nhận dữ liệu. |
| `baiN/outputs/` | Mô hình, bảng dự đoán, số liệu và hình của riêng bài N. |

Thư mục dữ liệu được tạo khi chép dữ liệu vào máy. Notebook chạy từ thư mục bài nên đọc dữ liệu qua `../data/` và ghi vào `outputs/` khi cần.

## Kết quả cần có theo đề

| Bài | Huấn luyện và đánh giá |
| --- | --- |
| 1 · FFT | Phân đoạn nguyên âm, lấy ⅓ giữa, tính FFT từng khung rồi lấy trung bình theo khung và theo người nói để có 5 vector mẫu. Nhận dạng bằng khoảng cách Euclidean nhỏ nhất. Vẽ 5 vector trên cùng đồ thị, lập bảng accuracy (%) với `N_FFT = 512, 1024, 2048` và xuất ma trận nhầm lẫn cho cấu hình tốt nhất. |
| 2 · MFCC | Dùng 13 hệ số MFCC trên ⅓ giữa vùng nguyên âm, vẽ 5 vector trung bình trên cùng đồ thị và so khớp Euclidean. Phần nâng cao gom các vector **từng khung** theo từng nguyên âm với `K = 2, 3, 4, 5`. Tự cài phần so khớp với 5 × K tâm, lập bảng accuracy (%) theo K và ma trận nhầm lẫn cho K tốt nhất. |
| 3 · HMM nguyên âm | Huấn luyện một HMM cho mỗi nguyên âm. Chọn mô hình trên tập huấn luyện bằng validation hoặc k-fold theo người nói. Lập bảng accuracy (%) theo số chiều MFCC (13, 26, 39, lần lượt thêm Δ và ΔΔ), số trạng thái (3, 4, 5) và số thành phần Gauss mỗi trạng thái (1, 2, 3). Vẽ log-likelihood qua các vòng EM của từng HMM. Huấn luyện lại cấu hình đã chọn trên toàn bộ tập huấn luyện trước khi đánh giá trên tập test. |
| 4 · HMM từ đơn | Huấn luyện một HMM cho mỗi từ với 39 chiều MFCC. Thử dải số trạng thái phù hợp độ dài từ và 1–3 thành phần Gauss. Chọn cấu hình bằng validation hoặc k-fold theo người nói, ghi bảng accuracy (%) và diễn biến log-likelihood, rồi huấn luyện lại trên toàn bộ tập train. Tại buổi thi, xuất dự đoán từng tệp, accuracy (%) và ma trận nhầm lẫn 52 × 52. |

Với bài 1–3, ghi nhãn dự đoán và đúng/sai cho từng tệp. Ma trận nhầm lẫn dùng hàng là nhãn đúng, cột là nhãn dự đoán, theo thứ tự a, e, i, o, u. Làm nổi bật nguyên âm nhận dạng đúng nhiều nhất và trường hợp nhầm nhiều nhất. Chỉ dùng nhãn của tệp test để chấm sau khi dự đoán.

## Bàn giao mô hình bài 4

`train.ipynb` ghi `outputs/model.joblib` chứa 52 mô hình theo nhãn, thứ tự nhãn từ `TextLabels` và cấu hình tiền xử lý, trích MFCC (kèm tham số chuẩn hóa đã học nếu có). Hai notebook dùng cùng hàm Python để biến âm thanh thành chuỗi đặc trưng.

Nếu dùng máy khác để thi, chép gói mô hình vào `bai4/outputs/model.joblib` trên máy đó và cài môi trường bài 4 trước buổi thi. Khi nhận tập test, đặt dữ liệu vào `data/bai4/test/` hoặc sửa `TEST_DIR`. Mở trực tiếp notebook bằng các lệnh sau từ `CK/`, kể cả khi máy thi ngoại tuyến. Notebook nạp mô hình từ đĩa, dự đoán rồi mới đối chiếu nhãn.

```bash
cd bai4
source .venv/bin/activate
python -m jupyterlab test.ipynb
```

Khi tổng hợp kết quả, đề yêu cầu báo cáo PDF tối đa 20 trang, slide PDF và mã nguồn trên GitHub theo hướng dẫn trên Teams. Báo cáo trình bày các bước đã làm, hình và số liệu cụ thể. Hướng dẫn chi tiết nằm trong [thư mục đề gốc](require4teacher/).
