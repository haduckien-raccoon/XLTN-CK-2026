# Hồ sơ số liệu cho slide E5 Viterbi

Bản slide dựa trên `Speech Processing (3).pdf` của người dùng: giữ hệ màu, phong cách chữ Inter và mạch từ EDA đến baseline rồi E5. Nội dung chính gồm27 trang, thêm10 trang báo cáo kết quả ở cuối. Bỏ các trang diễn tiến E1–E4, phần trống và các kết quả không thuộc decoder hiện tại.

- Checkpoint test giữ nguyên: `bai4/nhi/outputs/si_v14_viterbi/refit/model_e5a_viterbi.joblib`, SHA256 `a646167029de9b3cc6884c04313bdda9496161a14d7341d01b434669d61af88c`.
- Test đã chạy:185/260 đúng, Top-3:240/260, Top-5:249/260. Theo speaker:U38,V49,X26,Y38,Z34. Không chấm thử cấu hình mới trên test.
- `test_viterbi_details.csv`: toàn bộ260 dự đoán đã có, ghép đúng nhãn theo tên file để thống kê thứ hạng. Nhãn không tham gia suy luận.
- `viterbi_train_cv_summary.json`: chấm lại cached acoustic checkpoints bằng Viterbi, cùng5 fold cân bằng F0. Cấu hình cố định E5 w=.5 đạt911/1040, baseline905/1040. Chỉ dùng train. Đây không phải một lần nested CV mới. Trọng số và acoustic checkpoint của mô hình test không đổi.
- `viterbi_hyperparameter_grid.csv`: khảo sát bổ sung2 quy tắc nStates (cố định7/R3) × nMixes1–3 ×5 speaker folds cũ. MFCC39, scaler fit riêng từng training fold, khởi tạo split, EM tối đa60. R3-M2 đạt915/1040, không thay mô hình test. Không so mức tăng với baseline trên split cân bằng F0.
- Khảo sát bổ sung này là phân tích train sau nghiên cứu trước, không được diễn giải thành lần chọn mô hình mù mới sau khi đã xem test.
- EM lấy từ log acoustic refit52 HMM hiện có. Trung vị đạt98.7038% mức tăng cuối tại vòng20. Có1 sai phân âm nhỏ nên không dùng tuyên bố tăng tuyệt đối ở mọi bước.
- Hình chuyển động Gaussian giữ từ PDF mẫu, ghi rõ minh họa Một/16speaker/7state/1Gaussian. Nó không phải snapshot của checkpoint test E5.
- PCA chỉ fit trên1040 WAV train, hiển thị6 từ ×20WAV; hai chiều giữ17.184% phương sai, không tham gia nhận dạng.
-5 mẫu Viterbi lấy từ hồ sơ Viterbi đúng decoder, seed42, không lọc theo đúng/sai. Hai đường nhánh được kiểm tra khớp điểm Viterbi và MAP penalty của từ thắng.

Không sửa checkpoint, không gom thống kê speaker test, không chọn lại w/alpha-range/VAD/augmentation theo test. E5 vẫn có SAT ở train, MAP bias theo một WAV và VTLN chọn alpha theo chính WAV, đúng thiết kế gốc. Giao thức SI là suy luận độc lập từng WAV trên người nói mới.
