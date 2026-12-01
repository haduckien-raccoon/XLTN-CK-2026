# Quy ước làm việc của nhóm

Mỗi người tự chọn một bài trong số các bài 1–3. Số thành viên trong bảng tương ứng với số bài người đó chọn. Bài 4 do cả nhóm cùng thực hiện.

| Thư mục | Người phụ trách | Nội dung |
| --- | --- | --- |
| `bai1/` | Thành viên 1 | Nhận dạng nguyên âm bằng FFT |
| `bai2/` | Thành viên 2 | Nhận dạng nguyên âm bằng MFCC và K-means |
| `bai3/` | Thành viên 3 | Nhận dạng nguyên âm bằng MFCC và HMM |
| `bai4/` | Cả nhóm | Nhận dạng 52 từ đơn bằng MFCC và HMM |

## Khi làm bài

- Với bài 1–3, mỗi người làm việc trong thư mục của mình và trao đổi với nhóm khi cần hỗ trợ. Mỗi bài phải chạy được bằng mã nguồn và thư viện khai báo trong chính bài đó.
- Trên máy mình, mỗi thành viên chạy `bash setup.sh baiN` cho từng bài mình tham gia. Ví dụ, người chọn bài 2 chạy lệnh cho `bai2` và `bai4`. Khi thêm thư viện, cập nhật `requirements.txt` của bài và chạy lại lệnh cài. Các thay đổi ở thư mục gốc cần được cả nhóm thống nhất.
- Trình bày các bước huấn luyện và kết quả trong `train.ipynb`. Có thể đặt hàm đọc âm thanh, trích đặc trưng hoặc xử lý kết quả trong file `.py` ngay cạnh notebook. Dùng đường dẫn tương đối theo [ARCHITECTURE.MD](ARCHITECTURE.MD).
- Với bài 4, trước mỗi lượt làm, nhóm ghi nhận ai sửa `train.ipynb`, ai phụ trách các hàm Python, ai sửa `test.ipynb`. Mỗi notebook chỉ có một người chỉnh sửa tại một thời điểm. Thống nhất với nhau trước khi đổi định dạng mô hình mà hai notebook cùng dùng.
- Trước khi bàn giao, khởi động lại kernel của bài và chạy notebook từ đầu đến cuối. Riêng bài 4, một thành viên khác mở `test.ipynb` trong kernel mới và chạy thử với mô hình đã bàn giao cùng dữ liệu có cấu trúc như đề.
- Dữ liệu, môi trường ảo và kết quả sinh khi chạy nằm ở các đường dẫn đã khai báo trong `.gitignore`. Khi báo cáo, chọn hình và số liệu từ lần chạy có ghi rõ cấu hình.
