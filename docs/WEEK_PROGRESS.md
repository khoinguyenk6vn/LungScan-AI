# Nhật ký Tiến độ Tuần (Week Progress) — LungScan-AI

**Giai đoạn báo cáo:** Tuần 1 — *Research, Thiết lập môi trường & Dataset Audit*  
**Môi trường thực thi:** Windows, PowerShell, Python 3.12 (`.venv`), CPU (16GB RAM, không GPU NVIDIA)

---

## 1. Completed (Đã hoàn thành trong Tuần 1)

- **Thiết lập cấu trúc dự án & bảo vệ Git:**
  - Hoàn thiện cấu trúc thư mục chuẩn trong `README.md` (`configs/`, `data/`, `docs/`, `models/checkpoints/`, `reports/`, `scripts/`, `src/`, `tests/`), phân công 4 thành viên và lộ trình 8 tuần.
  - Xác nhận `.gitignore` chặn hoàn toàn `/data/raw/**`, `/data/processed/**`, `/data/corpus/**`, `/models/checkpoints/**`, `/reports/figures/**`, `/reports/metrics/**` (kiểm tra thực tế qua `git status --short`).
  - Thiết lập môi trường ảo `.venv` với Python 3.12.10 và cập nhật [requirements.txt](file:///c:/Users/Vinh/source/repos/LungScan-AI/requirements.txt) gồm `torch-2.15.0+cpu`, `torchvision-0.29.2+cpu`, `pytest-9.2.0` cùng các thư viện xử lý ảnh/dữ liệu.
- **Xây dựng pipeline tiền xử lý, cân bằng 3 lớp & Baseline `CustomCNN`:**
  - Xây dựng [splitting.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/data/splitting.py): quét tự động kiểm tra `patient_id` (hỗ trợ `StratifiedGroupKFold` nếu có `patient_id` thực, tự động fallback kèm cảnh báo `[WARNING] Khong tim thay patient_id, su dung Stratified Image-Level Split 80/20` nếu thiếu metadata, tuyệt đối không bịa `patient_id` giả).
  - Xây dựng [preprocessing.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/data/preprocessing.py) (resize $224 \times 224$, RGB, chuẩn hóa ImageNet, augmentation chỉ cho Train) và [dataset_loader.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/data/dataset_loader.py) tích hợp `WeightedRandomSampler` ($w_c = 1/N_c$, `num_samples = 3 * max_train_class_count`, `num_workers=0`).
  - Xây dựng [custom_cnn.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/cv/custom_cnn.py), [train.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/cv/train.py), [evaluate.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/src/cv/evaluate.py) và script chạy trọn gói [run_quick_baseline.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/scripts/run_quick_baseline.py).
  - Viết và chạy thành công unit test [test_data_pipeline.py](file:///c:/Users/Vinh/source/repos/LungScan-AI/tests/test_data_pipeline.py): **2/2 passed** (không trùng đường dẫn giữa Train/Test và tỷ lệ lấy mẫu 3 lớp mỗi epoch cân bằng $1:1:1$ sai lệch $\le 10\%$).
- **Kiểm toán thực tế ổ đĩa & Hoàn thiện 4 tài liệu Tuần 1:**
  - Chạy kiểm toán thực tế toàn bộ 1.933 file trong `data/raw/iq_oth_patient_level/` (kiểm tra định dạng, 0 ảnh hỏng, kích thước, kênh màu RGB và mã băm SHA-256).
  - Hoàn thành đầy đủ 4 tài liệu nền tảng: [DATASET_AUDIT.md](file:///c:/Users/Vinh/source/repos/LungScan-AI/docs/DATASET_AUDIT.md), [LITERATURE_REVIEW.md](file:///c:/Users/Vinh/source/repos/LungScan-AI/docs/LITERATURE_REVIEW.md) (đủ 9 bài báo bắt buộc), [PROJECT_SCOPE.md](file:///c:/Users/Vinh/source/repos/LungScan-AI/docs/PROJECT_SCOPE.md) và [WEEK_PROGRESS.md](file:///c:/Users/Vinh/source/repos/LungScan-AI/docs/WEEK_PROGRESS.md).

---

## 2. In Progress (Đang thực hiện)

- **Chuẩn hóa nguồn dữ liệu đầu vào cho Tuần 2:** Chuyển bộ 1.933 ảnh hiện có sang đúng vai trò *External Evaluation* và chuẩn bị tải **Dataset 1 (*IQ-OTH/NCCD Patient-Level Annotated*)** cùng **Dataset 2 (*IQ-OTH/NCCD Original*)** để kiểm tra SHA-256 đối chiếu nguồn gốc.

---

## 3. Not Started (Chưa bắt đầu — Theo lộ trình Tuần 2–8)

- **Tuần 2:** Hoàn thiện `scripts/audit_dataset.py`, chia 5-fold Stratified Patient-Level Cross-Validation theo `patient_id` (`tests/test_no_patient_leakage.py`) trên Dataset 1 thật, và lập báo cáo EDA (`notebooks/01_dataset_exploration.ipynb`).
- **Tuần 3–4:** Huấn luyện và đối chứng 5 folds trên `Custom CNN`, `ResNet50` và `EfficientNetB0` với đầy đủ Patient-level và Image-level metrics.
- **Tuần 5–6:** Tích hợp `Grad-CAM` (`layer4[-1]`), thu thập 500–2.000 bài báo PubMed/Europe PMC, xây dựng `Sentence-BERT + Knowledge-Based Filtering + Hybrid Ranking` và đánh giá trên $\ge 30$ truy vấn chuẩn hóa.
- **Tuần 7–8:** Xây dựng Database (`SQLite`/`SQL Server`), REST API (`FastAPI`), giao diện `Streamlit` (9 màn hình), kiểm thử End-to-End và hoàn thiện báo cáo tổng kết.

---

## 4. Experimental Results (Kết quả chạy thử nghiệm sớm trên bộ 1.933 ảnh / 5 epochs `CustomCNN`)

> **Lưu ý bối cảnh thực nghiệm:** Lần chạy này thực hiện trên bộ **1.933 ảnh hiện có trên ổ đĩa** (thực chất là Dataset 3, không có `patient_id`, chia Stratified Image-Level 80/20) nhằm kiểm chứng tính đúng đắn kỹ thuật của pipeline cân bằng 3 lớp bằng `WeightedRandomSampler` trên CPU. Đây **chưa phải** kết quả benchmark Patient-Level 5-fold chính thức trên Dataset 1.

- **Thiết lập & Cân bằng dữ liệu Train:**
  - Tập Train gốc: `1.546` ảnh (`Normal`: 333, `Benign`: 373, `Malignant`: 840).
  - `WeightedRandomSampler` mỗi epoch: `2.520` mẫu (kỳ vọng 840 mẫu/lớp). Thực tế số mẫu được rút qua 5 epochs:
    - Epoch 1: `Normal=818, Benign=860, Malignant=842` (`Train Loss=0.5351`, `Train Acc=0.6786`)
    - Epoch 2: `Normal=845, Benign=839, Malignant=836` (`Train Loss=0.4454`, `Train Acc=0.7389`)
    - Epoch 3: `Normal=797, Benign=863, Malignant=860` (`Train Loss=0.4156`, `Train Acc=0.7877`)
    - Epoch 4: `Normal=860, Benign=808, Malignant=852` (`Train Loss=0.3938`, `Train Acc=0.7988`)
    - Epoch 5 (Checkpoint tốt nhất): `Normal=837, Benign=835, Malignant=848` (`Train Loss=0.3650`, `Train Acc=0.8143`)
- **Kết quả đánh giá trên tập Test (387 ảnh, phân bố tự nhiên — trích từ [balanced_baseline_metrics.csv](file:///c:/Users/Vinh/source/repos/LungScan-AI/reports/metrics/balanced_baseline_metrics.csv)):**
  - **Accuracy:** `0.8036` (`0.803618`)
  - **Balanced Accuracy:** `0.7814` (`0.781425`)
  - **Macro Precision:** `0.8050` (`0.804965`)
  - **Macro Recall:** `0.7814` (`0.781425`)
  - **Macro F1:** `0.7885` (`0.788471`)

| Lớp | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Normal` | `1.0000` | `1.0000` | `1.0000` | 83 |
| `Benign` | `0.6286` | `0.4681` | `0.5366` | 94 |
| `Malignant` | `0.7863` | `0.8762` | `0.8288` | 210 |

- **Confusion Matrix** (hàng = Thực tế, cột = Dự đoán `[Normal, Benign, Malignant]` — lưu tại [balanced_baseline_cm.png](file:///c:/Users/Vinh/source/repos/LungScan-AI/reports/figures/balanced_baseline_cm.png)):
  ```text
  [[ 83   0   0]
   [  0  44  50]
   [  0  26 184]]
  ```
- **Phân tích lỗi ban đầu:**
  - Lớp `Normal` được phân tách hoàn toàn (`83/83`).
  - Mô hình `CustomCNN` nông (4 block, train 5 epochs) còn nhầm lẫn đáng kể giữa hai lớp bệnh lý: **`50/94` ảnh `Benign` bị dự đoán nhầm thành `Malignant`** và **`26/210` ảnh `Malignant` bị dự đoán nhầm thành `Benign`**.
  - Ngoài yếu tố kiến trúc nông và chỉ huấn luyện 5 epochs, kết quả kiểm toán SHA-256 trên bộ 1.933 ảnh cũng phát hiện **4 cặp ảnh giống hệt nhau về từng byte nhưng nằm ở cả `Bengin cases` và `Malignant cases`**, làm nhiễu ranh giới phân tách giữa 2 lớp này.

---

## 5. Blockers & Hành động khắc phục

| Blocker hiện tại | Mức độ | Hành động khắc phục bắt buộc |
| :--- | :---: | :--- |
| Thư mục `data/raw/iq_oth_patient_level/` hiện đang chứa **Dataset 3 (1.933 ảnh, không có `patient_id`)**, chưa có **Dataset 1 (`dhzdww85gy/1` — 1.102 ảnh, 89 bệnh nhân kèm `Dataset_Metadata.csv` & `Patient_Summary.csv`)**. | **Cao (Chặn Tuần 2)** | Di chuyển bộ 1.933 ảnh sang `data/raw/external_eval_1933/` (kèm bước lọc trùng SHA-256) và tải đúng Dataset 1 kèm 2 file CSV về `data/raw/iq_oth_patient_level/` trước khi chạy chia 5-fold chính thức. |
| Dataset 3 chứa 48 nhóm trùng lặp SHA-256 (gồm 4 cặp trùng xuyên lớp `Bengin`/`Malignant`). | **Trung bình** | Viết logic khử trùng lặp và loại bỏ cặp xung đột nhãn trong `scripts/audit_dataset.py` trước khi dùng Dataset 3 cho *External Evaluation*. |

---

## 6. Next Week Tasks (Kế hoạch Tuần 2 — Tiền xử lý & Chia dữ liệu Patient-Level)

1. **Chuẩn hóa dữ liệu thô:** Chuyển bộ 1.933 ảnh sang `data/raw/external_eval_1933/`; tải Dataset 1 (`dhzdww85gy/1`) và Dataset 2 (`bhmdr45bh2`) về đúng thư mục.
2. **Hoàn thiện kiểm toán & chống trùng nguồn (`scripts/audit_dataset.py`):** Chạy kiểm tra SHA-256 trên Dataset 1, kiểm tra chéo với Dataset 2 và bộ 1.933 ảnh, xác minh ánh xạ `patient_id` cho toàn bộ 1.102 ảnh / 89 bệnh nhân.
3. **Nâng cấp `src/data/splitting.py`:** Triển khai chia **5-fold Stratified Cross-Validation theo `patient_id`** (`StratifiedGroupKFold`) lưu đầy đủ 5 folds vào `data/processed/`.
4. **Kiểm thử tự động chống rò rỉ (`tests/test_no_patient_leakage.py`):** Đảm bảo giao tập `patient_id` giữa Train, Validation và Test ở mọi fold đều bằng rỗng (`100% pass`).
5. **Khám phá dữ liệu trực quan (`notebooks/01_dataset_exploration.ipynb`):** Thống kê số lát cắt trên mỗi bệnh nhân, phân bố lớp và trực quan hóa mẫu CT của 3 lớp (`Normal`, `Benign`, `Malignant`).
