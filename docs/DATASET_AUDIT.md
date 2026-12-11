# Kiểm toán Dữ liệu (Dataset Audit) — LungScan-AI

Tài liệu này ghi nhận kết quả khảo sát, đối chiếu siêu dữ liệu công bố và kiểm toán thực tế trên ổ đĩa đối với các bộ dữ liệu ảnh CT phổi sử dụng trong dự án **LungScan-AI**. Toàn bộ số liệu kiểm toán cục bộ được trích xuất trực tiếp từ ổ đĩa; các bộ dữ liệu chưa tải về được đánh dấu trạng thái rõ ràng và tuyệt đối không giả lập thông số.

---

## 1. Bảng tổng hợp các Dataset & Tham chiếu Future Work

| Trường thông tin | Dataset 1: IQ-OTH/NCCD Patient-Level Annotated | Dataset 2: IQ-OTH/NCCD Original | Dataset 3: Advanced Imaging Techniques for Lung Cancer Diagnosis | Dataset 4: Lung Cancer CT Scan Image for Federated Learning | Tham chiếu Future Work: LUNA16 (từ LIDC-IDRI) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tên dataset** | IQ-OTH/NCCD Lung Cancer Dataset (Patient-Level Annotated) | The IQ-OTH/NCCD Lung Cancer Dataset (Original) | An Image Dataset of Advanced Imaging Techniques for Lung Cancer Diagnosis | Lung Cancer CT Scan Image for Federated Learning | LUNA16 (Lung Nodule Analysis 2016) |
| **Source URL** | `https://data.mendeley.com/datasets/dhzdww85gy/1` | `https://data.mendeley.com/datasets/bhmdr45bh2` | `https://data.mendeley.com/datasets/zr4fddh833/1` | `https://data.mendeley.com/datasets/2tp26b6bzw/2` | `https://luna16.grand-challenge.org/` (Zenodo Parts 1–2) |
| **DOI** | `10.17632/dhzdww85gy.1` *(cần xác minh lại trực tiếp trên Mendeley khi tải về)* | `10.17632/bhmdr45bh2` (v2–v4: `.2`–`.4`) | `10.17632/zr4fddh833.1` | `10.17632/2tp26b6bzw` (v2: `10.17632/2tp26b6bzw.2`) | `10.5281/zenodo.2596479` (Part 1), `10.5281/zenodo.4121926` (Part 2) |
| **License** | `[Cần xác minh trực tiếp trên Mendeley khi tải về]` | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 (kế thừa từ LIDC-IDRI CC BY 3.0) |
| **Số lượng ảnh** | 1.102 lát cắt CT *(theo công bố/README dự án)* | 1.190 lát cắt CT | 1.933 lát cắt CT *(đã xác minh thực tế trên ổ đĩa)* | 3.200 lát cắt CT | 888 CT volumes 3D (lọc độ dày lát cắt $\le 2.5\text{ mm}$ từ 1.018 ca LIDC-IDRI) |
| **Số lượng bệnh nhân / ca bệnh** | 89 bệnh nhân (`Normal`: 41, `Benign`: 15, `Malignant`: 33) | 110 trường hợp (ca bệnh) | Không có thông tin bệnh nhân (lưu phẳng theo 3 thư mục lớp) | Không có `patient_id` (lưu theo lát cắt 2D) | 888 CT scans (1.186 nốt phổi chuẩn $\ge 3\text{ mm}$ được $\ge 3/4$ bác sĩ đồng thuận) |
| **Phân bố lớp** | `Normal`: 420 ảnh (41 BN); `Benign`: 115 ảnh (15 BN); `Malignant`: 567 ảnh (33 BN) | `Normal`: ~416 ảnh (55 ca); `Benign`: ~120 ảnh (15 ca); `Malignant`: ~561+ ảnh (40 ca) *(tùy phiên bản)* | `Normal`: 416 ảnh; `Bengin` (`Benign`): 467 ảnh; `Malignant`: 1.050 ảnh *(xác minh trên ổ đĩa)* | `Normal`: 985 ảnh; `Benign`: 905 ảnh; `Malignant`: 1.310 ảnh | Nhị phân/tọa độ nốt phổi (1.186 nốt $\ge 3\text{ mm}$ kèm danh sách ứng viên `candidates_V2.csv`) |
| **Định dạng file** | Ảnh lát cắt 2D (`.jpg`/`.png`) kèm `Dataset_Metadata.csv`, `Patient_Summary.csv` *(chưa kiểm tra cục bộ)* | Ảnh lát cắt 2D (`.jpg`) xuất từ DICOM gốc | `.JPG` (1.517 file) và `.jpg` (416 file) | Ảnh 2D tiền xử lý (`.jpg`/`.png`) | Volumetric `.mhd` / `.raw` + file CSV tọa độ (`annotations.csv`, `candidates_V2.csv`) |
| **Kích thước ảnh** | `[Chưa tải về ổ đĩa — xác minh khi nạp Dataset 1]` | Kích thước gốc không đồng nhất trước resize (đa số ~512×512) | 1.932 ảnh `512 × 512` RGB; 1 ảnh `506 × 331` RGB | `224 × 224` Grayscale | Volumes 3D (thường $512 \times 512 \times Z$ slices) |
| **Có `patient_id` hay không** | **Có** (cung cấp qua `Dataset_Metadata.csv` & `Patient_Summary.csv`) | Không có cột ánh xạ `patient_id` tường minh trong cấu trúc tải về mặc định | **Không** | **Không** | **Có** (`seriesuid` định danh từng CT scan 3D) |
| **Nguồn nhãn** | Bác sĩ chuyên khoa hô hấp/ung bướu tại IQ-OTH/NCCD | Bác sĩ chuyên khoa tại bệnh viện IQ-OTH/NCCD (Iraq) | Tổng hợp/mở rộng từ ảnh CT phổi lâm sàng (cùng hệ lớp IQ-OTH) | Tổng hợp chuẩn hóa từ các nguồn CT phổi công khai | 4 bác sĩ X-quang ngực đọc 2 pha (blinded + unblinded) trong LIDC-IDRI |
| **Tình trạng annotation** | Chỉ có nhãn phân loại cấp bệnh nhân/lát cắt; **không** có bounding box hay segmentation mask | Chỉ có nhãn lớp ở cấp thư mục; **không** có bounding box hay segmentation mask | Chỉ có nhãn lớp ở cấp thư mục; **không** có bounding box hay segmentation mask | Chỉ có nhãn lớp ở cấp thư mục; **không** có bounding box hay segmentation mask | **Có** tọa độ tâm $(x, y, z)$, đường kính nốt (và contour trong LIDC-IDRI gốc) |
| **Hạn chế đã biết** | Cỡ mẫu lớp `Benign` rất nhỏ (chỉ 15 bệnh nhân / 115 ảnh), dễ gây phương sai cao khi đánh giá 5-fold | Thiếu file mapping `patient_id` chuẩn hóa; dễ rò rỉ dữ liệu nếu chia ngẫu nhiên theo lát cắt | Không có `patient_id`; chứa 48 nhóm trùng SHA-256, trong đó có **4 cặp trùng ảnh giữa `Bengin` và `Malignant`**; tên thư mục viết sai chính tả (`Bengin cases`) | Ảnh đã bị resize/nén sẵn về `224 × 224`, không có `patient_id`, nguy cơ trùng nguồn với IQ-OTH | Bài toán Detection/Localization 3D đòi hỏi tài nguyên GPU lớn, nằm ngoài phạm vi MVP 8 tuần CPU |
| **Vai trò trong đồ án** | **Primary** (Huấn luyện & đánh giá 5-fold Stratified Patient-Level CV) | **Provenance Check** (Đối chiếu trùng lặp SHA-256 với Dataset 1, tuyệt đối không gộp chung) | **External Evaluation** (Kiểm thử khả năng khái quát hóa sau khi khử trùng lặp SHA-256) | **Supplementary** (Chỉ kiểm thử mở rộng nếu đã khử trùng lặp chéo nguồn) | **Future Work** (Ngoài phạm vi MVP 8 tuần) |
| **Trạng thái kiểm tra cục bộ** | `[Chưa tải về ổ đĩa — Bắt buộc xác minh CSV & SHA-256 trước khi chia 5-fold Tuần 2]` | `[Chưa tải về ổ đĩa — Bắt buộc xác minh CSV & SHA-256 trước khi chia 5-fold Tuần 2]` | **Đã kiểm toán thực tế trên ổ đĩa** (hiện đang nằm nhầm tại `data/raw/iq_oth_patient_level/`) | `[Chưa tải về ổ đĩa — Bắt buộc xác minh CSV & SHA-256 trước khi chia 5-fold Tuần 2]` | Ngoài phạm vi tải dữ liệu MVP |

---

## 2. Kết quả kiểm toán thực tế trên ổ đĩa (Empirical Disk Audit)

### 2.1. Phát hiện sai lệch vị trí dữ liệu (Critical Finding)
Khi quét trực tiếp thư mục `data/raw/iq_oth_patient_level/` trên ổ đĩa:
- **Thực tế quan sát được:** Thư mục chỉ gồm 3 thư mục con phẳng là `Normal cases`, `Bengin cases` và `Malignant cases`, tổng cộng **1.933 file ảnh** (`Normal`: 416, `Bengin`: 467, `Malignant`: 1.050).
- **Đối chiếu:** Số lượng và phân bố này khớp với **Dataset 3 (*Advanced Imaging Techniques for Lung Cancer Diagnosis*)**, **không phải Dataset 1 (*IQ-OTH/NCCD Patient-Level Annotated* — 1.102 ảnh, 89 bệnh nhân)**.
- **Thiếu sót metadata:** Không tìm thấy file `Dataset_Metadata.csv`, `Patient_Summary.csv` hay thư mục con theo `patient_id` trên ổ đĩa. Vì vậy, pipeline chạy thử nghiệm Tuần 1 đã tự động ghi cảnh báo `[WARNING] Khong tim thay patient_id, su dung Stratified Image-Level Split 80/20` và không tự bịa `patient_id` giả.

### 2.2. Thống kê kỹ thuật bộ 1.933 ảnh hiện có trên ổ đĩa
Kết quả chạy script kiểm tra trực tiếp toàn bộ 1.933 file bằng Pillow (`PIL.Image`) và `hashlib.sha256`:

- **Tổng số file & định dạng:** `1.933` file ảnh hợp lệ:
  - `Normal cases`: `416` file (100% đuôi `.jpg`)
  - `Bengin cases`: `467` file (100% đuôi `.JPG` — lưu ý tên thư mục gốc viết là `Bengin cases`)
  - `Malignant cases`: `1.050` file (100% đuôi `.JPG`)
- **Kiểm tra ảnh hỏng (Corrupted Files):** `0` file hỏng (`1.933 / 1.933` ảnh mở và gọi `im.verify()` thành công).
- **Số kênh màu (Color Mode):** `1.933 / 1.933` ảnh ở chế độ `RGB` (3 kênh màu).
- **Phân bố kích thước ảnh (Width × Height):**
  - `(512, 512)`: `1.932` ảnh (`Bengin cases`: 467/467, `Malignant cases`: 1.050/1.050, `Normal cases`: 415/416).
  - `(506, 331)`: `1` ảnh duy nhất là `Normal case (344).jpg` trong thư mục `Normal cases`.
- **Kiểm toán trùng lặp bằng mã băm SHA-256:**
  - Số mã băm SHA-256 duy nhất: **`1.885`** trên tổng số `1.933` file.
  - Phát hiện **`48` nhóm trùng lặp SHA-256** (tương đương **`48` file ảnh dư thừa giống hệt nhau về từng byte**).
  - **Phát hiện nghiêm trọng — 4 cặp ảnh trùng lặp xuyên lớp (Cross-Class Duplicates):** Có 4 cặp ảnh giống hệt nhau về mã SHA-256 nhưng lại bị gán đồng thời vào cả `Bengin cases` và `Malignant cases`:
    1. SHA-256 `202d1cf54c2c...`: `Bengin cases/Benign (101).JPG` $\equiv$ `Malignant cases/Malignant (838).JPG`
    2. SHA-256 `04718d7bbc32...`: `Bengin cases/Benign (102).JPG` $\equiv$ `Malignant cases/Malignant (839).JPG`
    3. SHA-256 `620b6bcdf89b...`: `Bengin cases/Benign (103).JPG` $\equiv$ `Malignant cases/Malignant (840).JPG`
    4. SHA-256 `0327b9c1e0d2...`: `Bengin cases/Benign (22).JPG` $\equiv$ `Malignant cases/Malignant (72).JPG`
  - **Ý nghĩa thực nghiệm:** Việc tồn tại 44 ảnh trùng nội lớp và 4 cặp xung đột nhãn giữa `Benign` và `Malignant` trong Dataset 3 cho thấy bộ dữ liệu này **không đạt chuẩn làm tập huấn luyện chính** nếu chưa được làm sạch, đồng thời lý giải một phần nguyên nhân mô hình baseline gặp nhầm lẫn giữa 2 lớp `Benign` và `Malignant`.

---

## 3. Kế hoạch khắc phục bắt buộc đầu Tuần 2

Để tuân thủ nguyên tắc *Zero Patient Leakage* trước khi chia 5-fold chính thức ở Tuần 2, nhóm cần thực hiện ngay 4 bước sau:
1. **Di chuyển đúng vai trò Dataset 3:** Chuyển toàn bộ bộ 1.933 ảnh hiện tại từ `data/raw/iq_oth_patient_level/` sang `data/raw/external_eval_1933/` để giữ đúng vai trò *External Evaluation*, đồng thời loại bỏ 48 bản sao trùng lặp (đặc biệt xử lý 4 cặp xung đột nhãn `Benign`/`Malignant`) và đối chiếu SHA-256 loại bỏ ảnh trùng với tập huấn luyện trước khi đánh giá mở rộng.
2. **Tải đúng Dataset 1 (Primary):** Tải bộ **IQ-OTH/NCCD Patient-Level Annotated** (`dhzdww85gy/1` — 1.102 ảnh, 89 bệnh nhân) kèm đầy đủ 2 file metadata `Dataset_Metadata.csv` và `Patient_Summary.csv` vào `data/raw/iq_oth_patient_level/`.
3. **Tải Dataset 2 đối chiếu nguồn gốc (Provenance Check):** Tải Dataset 2 (`bhmdr45bh2`) để chạy đối chiếu SHA-256 với Dataset 1 nhằm đảm bảo không gộp trùng ảnh khi thử nghiệm.
4. **Cập nhật script chia dữ liệu:** Chạy lại kiểm toán trên Dataset 1 thật, xác minh cột `patient_id` hợp lệ cho cả 1.102 ảnh / 89 bệnh nhân và triển khai chia **5-fold StratifiedGroupKFold** theo `patient_id`.

---

## 4. Quy tắc bảo vệ dữ liệu & Git Hygiene

Kiểm tra cấu hình trong `.gitignore` và trạng thái `git status --short` xác nhận toàn bộ dữ liệu nhạy cảm dung lượng lớn và artifact sinh ra đã được chặn theo dõi trên Git:
- `/data/raw/**` (ngoại trừ `!/data/raw/.gitkeep`)
- `/data/processed/**` (ngoại trừ `!/data/processed/.gitkeep`) — hiện chứa `train_split.csv` (170.134 bytes) và `test_split.csv` (42.634 bytes) sinh từ lần chạy thử nghiệm bộ 1.933 ảnh.
- `/data/corpus/**` (ngoại trừ `!/data/corpus/.gitkeep`)
- `/models/checkpoints/**`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx` (ngoại trừ `!/models/checkpoints/.gitkeep`)
- `/reports/figures/**`, `/reports/metrics/**` (ngoại trừ các file `.gitkeep`)

Nhờ quy tắc này, các tệp dữ liệu thô, file split CSV và trọng số `.pth` không bị commit lên repository.
