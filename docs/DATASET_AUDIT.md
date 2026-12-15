# Kiểm tra dữ liệu hiện có

**Cập nhật theo workspace ngày 2026-12-15.** Tài liệu này chỉ ghi những gì đã quan sát trực tiếp trong `data/raw/iq_oth_patient_level/`. Các bộ dữ liệu khác và các đặc tính ảnh chưa được kiểm tra không được xem là đã audit.

## 1. Cây dữ liệu đang có

```text
data/raw/iq_oth_patient_level/
├── Dataset/
│   ├── BENGIN/<Patient_ID>/*.jpg
│   ├── MALIGMNET/<Patient_ID>/*.jpg
│   └── NORMAL/<Patient_ID>/*.jpg
├── Metadata/
│   ├── Dataset_Metadata.csv
│   └── Patient_Summary.csv
├── Data Describtion/
└── Papers/
```

Tên thư mục và giá trị nhãn trong CSV giữ nguyên cách viết của bộ dữ liệu (`BENGIN`, `MALIGMNET`, `NORMAL`). Khi viết code cần ánh xạ nhất quán sang nhãn chuẩn `Benign`, `Malignant`, `Normal`; không sửa tên dữ liệu gốc.

## 2. Kết quả kiểm tra tại workspace

| Lớp trong dữ liệu | Ảnh | Bệnh nhân |
|---|---:|---:|
| `NORMAL` | 420 | 41 |
| `BENGIN` | 115 | 15 |
| `MALIGMNET` | 567 | 33 |
| **Tổng** | **1.102** | **89** |

Đã kiểm tra đối chiếu metadata với cấu trúc file:

- Hai file có đuôi `.csv` nhưng dữ liệu hiện được phân tách bằng tab.
- `Dataset_Metadata.csv`: 1.102 dòng ảnh, 89 `Patient_ID` duy nhất.
- `Patient_Summary.csv`: 89 dòng bệnh nhân.
- Tất cả 1.102 đường dẫn ảnh được tạo từ `Category/Patient_ID/Image_ID` trong metadata đều tồn tại.
- SHA-256 trên 1.102 file cho thấy **29 nhóm hash trùng**, và các nhóm này liên kết các `Patient_ID` khác nhau. Không phát hiện nhóm hash nào đi qua nhiều lớp trong bộ hiện có.

SHA-256 chỉ phát hiện ảnh giống hệt từng byte; kết quả này chưa loại trừ ảnh gần giống sau khi resize/nén. Chưa kiểm tra ảnh hỏng bằng decoder ảnh, kích thước, mode màu, chất lượng hình ảnh, hay điều kiện cấp phép.

## 3. Những dữ liệu chưa có trong workspace

Trong `data/raw/` hiện chỉ thấy `iq_oth_patient_level/`. Chưa có thư mục local cho IQ-OTH Original, Advanced Imaging hoặc Federated. Vì thế các thống kê cũ về bộ Advanced 1.933 ảnh, duplicate của bộ đó và kết quả baseline trên bộ đó **không mô tả dataset IQ-OTH hiện tại**.

## 4. Cách dùng dữ liệu an toàn cho pipeline

1. Giữ nguyên `data/raw/`; `.gitignore` chặn theo dõi dữ liệu thô.
2. Tạo manifest từ metadata với đường dẫn ảnh, nhãn chuẩn, `Patient_ID`, `Image_ID` và SHA-256.
3. Vì ảnh trùng SHA nối các bệnh nhân khác nhau, gom bệnh nhân liên thông bởi các hash trùng thành cùng một nhóm chia dữ liệu. Không để nhóm đó tách qua train/validation/test.
4. Kiểm tra phân bố theo **bệnh nhân** ở mỗi fold; lớp `BENGIN` chỉ có 15 bệnh nhân nên kết quả sẽ có độ bất định cao.
5. Chỉ sau đó mới tạo fold và huấn luyện. Chưa có audit script hay fold CSV trong repo hiện tại.

## 5. Nguồn dữ liệu

- IQ-OTH/NCCD Patient-Level Annotated: <https://data.mendeley.com/datasets/dhzdww85gy/1>
- Metadata cục bộ: `data/raw/iq_oth_patient_level/Metadata/`

Số đếm ở trên là kiểm tra lại trên workspace này; không phải kết quả của script audit đã commit.
