# Tiến độ LungScan-AI

**Cập nhật:** 2026-12-15  
Tài liệu phản ánh workspace dự án tại thời điểm kiểm tra, không phải báo cáo tiến độ riêng của thành viên khác.

## Đã có

- Repo đang ở nhánh `nguyen`; `.gitignore` và README đã có.
- Cây thư mục khung được tạo cho `configs/`, `data/`, `docs/`, `models/`, `notebooks/`, `reports/`, `scripts/`, `src/` và `tests/`.
- IQ-OTH/NCCD Patient-Level Annotated đã được giải nén ở `data/raw/iq_oth_patient_level/`.
- Đối chiếu tại workspace: 1.102 file ảnh khớp 1.102 dòng trong `Dataset_Metadata.csv`; metadata có 89 bệnh nhân và khớp 89 dòng trong `Patient_Summary.csv`.
- SHA-256 trên bộ ảnh hiện có cho thấy 29 nhóm ảnh trùng, các nhóm nối nhiều Patient_ID nhưng không đi qua nhiều nhãn.
- Bốn tài liệu nền trong `docs/` đã được hiệu chỉnh theo repo hiện tại.

## Chưa có trong repo

- Chưa có `requirements.txt` hoặc môi trường `.venv` trong thư mục dự án.
- `scripts/`, `tests/`, `configs/`, `notebooks/`, `src/` hiện mới là thư mục giữ chỗ; chưa có script audit, loader, preprocessing, splitter, model, API, UI hay recommender.
- Chưa có fold manifest, kết quả audit được sinh bằng script, metric, biểu đồ hoặc checkpoint.
- Chưa có IQ-OTH Original, Advanced Imaging hoặc Federated trong `data/raw/`.
- Chưa huấn luyện mô hình trên IQ-OTH hiện tại; chưa có kết quả thực nghiệm của nhánh `nguyen`.

## Ghi chú về dữ liệu

Thư mục lớp giữ nguyên tên nguồn `BENGIN`, `MALIGMNET`, `NORMAL`. Cần ánh xạ sang nhãn chuẩn trong code và giữ bảng ánh xạ ở cấu hình/tài liệu. Vì SHA-256 trùng giữa các Patient_ID, không chia bệnh nhân độc lập một cách đơn giản trước khi gộp các nhóm trùng; phải giữ mọi nhóm liên thông trong cùng một split.

Các số liệu 1.933 ảnh và kết quả baseline 80,36% trong bản tài liệu Vinh là thử nghiệm trên bộ Advanced khác và split theo ảnh. Chúng không phải kết quả của workspace này nên không được dùng như kết quả chính của đồ án.

## Các bước tiếp theo

1. Tạo môi trường dự án Python 3.12 và chốt dependency tối thiểu.
2. Viết script audit tái lập được để kiểm tra ảnh, metadata, nhãn và SHA-256; lưu đầu ra dưới dạng báo cáo/manifest có thể tái tạo.
3. Xây dựng manifest và nhóm chia dữ liệu theo Patient_ID cùng các liên kết duplicate.
4. Thiết kế chia train/validation/test theo nhóm; kiểm tra phân bố nhãn và không leakage trước khi train.
5. Huấn luyện baseline đơn giản, ghi cấu hình, seed, metrics và giới hạn dữ liệu.
6. Sau khi Module A chạy ổn định, mới triển khai Grad-CAM, recommender và tích hợp ứng dụng nếu thời gian cho phép.

Tiến độ chỉ chuyển sang “đã hoàn thành” khi artifact hoặc mã tương ứng có mặt trong repo và có thể kiểm tra lại. Các mục trên là kế hoạch, chưa phải cam kết về lịch tuần cụ thể.
