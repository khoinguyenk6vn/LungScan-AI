# Tổng quan tài liệu nghiên cứu

## Mục đích và giới hạn

Tài liệu này tóm lược các hướng nghiên cứu liên quan đến hai mục tiêu dự kiến của LungScan-AI: phân loại ảnh CT phổi và tìm/gợi ý tài liệu y khoa. Đây là cơ sở tham khảo, không phải bằng chứng rằng các mô hình hay chức năng đã được triển khai trong repo.

Repo hiện mới có cây thư mục khung; mã nguồn còn đặt giữ chỗ trong `src/`. Vì vậy, các liên hệ bên dưới là **định hướng thiết kế**, không phải kết quả thực nghiệm của nhóm. Trước khi nộp báo cáo, cần kiểm tra lại thông tin thư mục và nội dung từng bài từ nguồn gốc, đồng thời chỉ trích dẫn kết quả mà nhóm đã đọc và xác nhận.

## I. CT phổi và thị giác máy tính

### 1. LIDC-IDRI — cơ sở dữ liệu CT có chú thích nốt phổi

Armato III et al. mô tả cơ sở dữ liệu CT ngực LIDC-IDRI và quy trình chú thích của nhiều bác sĩ. Công trình giúp phân biệt dữ liệu có vị trí/đường bao tổn thương với bộ dữ liệu chỉ có nhãn lớp. IQ-OTH đang có trong workspace không kèm bounding box hoặc mask, nên phạm vi hiện tại phù hợp hơn với phân loại ảnh. [Bài báo](https://pmc.ncbi.nlm.nih.gov/articles/PMC3041807/) · [DOI](https://doi.org/10.1118/1.3528204)

### 2. LUNA16 — benchmark phát hiện nốt phổi

LUNA16 là benchmark cho phát hiện nốt phổi trên CT 3D, với tọa độ nốt và cách đánh giá chuyên biệt cho detection. Đây là tham khảo cho hướng mở rộng tương lai, không phải dataset thay thế trực tiếp cho IQ-OTH 2D đang có. [Bài báo](https://pubmed.ncbi.nlm.nih.gov/28732268/) · [DOI](https://doi.org/10.1016/j.media.2017.06.015)

### 3. ResNet — học đặc trưng ảnh sâu

He et al. giới thiệu mạng residual để huấn luyện mạng sâu cho phân loại ảnh. ResNet50 là một ứng viên transfer learning để thử nghiệm sau khi hoàn tất audit và chia dữ liệu theo bệnh nhân; repo hiện chưa có model hay checkpoint. [Bài báo](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

### 4. Grad-CAM — giải thích dự đoán bằng bản đồ nhiệt

Selvaraju et al. đề xuất dùng gradient để tạo bản đồ vùng ảnh có ảnh hưởng đến dự đoán của mạng. Nếu thêm vào `src/xai/`, cần trình bày đây là lời giải thích thô cho mô hình, không phải segmentation hoặc vị trí tổn thương đã được xác nhận. [Bài báo](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

## II. Biểu diễn văn bản và hệ gợi ý tài liệu

### 5. Sentence-BERT — embedding câu/văn bản

Reimers và Gurevych xây dựng Sentence-BERT để tạo embedding câu có thể so sánh bằng độ tương đồng. Đây là ứng viên cho tìm kiếm ngữ nghĩa trên tiêu đề/tóm tắt bài báo, nhưng cần so sánh với baseline đơn giản và kiểm tra chất lượng truy xuất trên truy vấn được gán nhãn. [Bài báo](https://aclanthology.org/D19-1410/)

### 6. SPECTER — biểu diễn tài liệu khoa học

Cohan et al. nghiên cứu biểu diễn bài báo khoa học có sử dụng tín hiệu trích dẫn. Đây là một lựa chọn tham khảo cho corpus học thuật; chưa quyết định dùng trong đồ án và chưa có corpus trong `data/corpus/`. [Bài báo](https://aclanthology.org/2020.acl-main.207/)

### 7. Tổng quan hệ gợi ý trong y tế

Sun et al. tổng hợp các hệ gợi ý sức khỏe và cách đánh giá chúng. Tài liệu này có thể giúp xác định loại hệ gợi ý và nguy cơ khi đánh giá; không tự nó xác lập công thức ranking phù hợp cho LungScan-AI. [Bài báo](https://www.jmir.org/2023/1/e38184/) · [DOI](https://doi.org/10.2196/38184)

### 8. Emati — gợi ý tài liệu y sinh

Kart et al. mô tả Emati, hệ gợi ý tài liệu y sinh dựa trên học có giám sát. Đây là tham khảo cho bước thu thập, chuẩn hóa và xếp hạng bài báo. Đồ án cần xác định corpus và dữ liệu đánh giá riêng, không suy ra chất lượng của hệ thống từ bài báo này. [Bài báo](https://pubmed.ncbi.nlm.nih.gov/36484479/) · [DOI](https://doi.org/10.1093/database/baac104)

## III. Chia dữ liệu theo bệnh nhân

### 9. Đánh giá CT phổi ở cấp bệnh nhân

Ahmad et al. (2026) trình bày giao thức đánh giá IQ-OTH/NCCD theo bệnh nhân và báo cáo ảnh hưởng của cách chia dữ liệu đến ước lượng hiệu năng. Bài báo mô tả dataset 110 bệnh nhân; workspace hiện tại có metadata của biến thể Patient-Level với 89 bệnh nhân. Cần giữ rõ hai con số này thuộc các phiên bản/nguồn dữ liệu khác nhau, không gộp chúng thành cùng một dataset. [Bài báo trên Wiley](https://onlinelibrary.wiley.com/doi/10.1002/eng2.71054) · [DOI](https://doi.org/10.1002/eng2.71054)

## IV. Liên hệ với cấu trúc repo hiện tại

| Hướng nghiên cứu | Vị trí dự kiến trong repo | Trạng thái hiện tại |
|---|---|---|
| Đọc metadata, tiền xử lý và chia theo bệnh nhân | `src/data/` | Thư mục giữ chỗ; chưa có mã nguồn |
| CNN và đánh giá | `src/cv/` | Thư mục giữ chỗ; chưa có mã nguồn/checkpoint |
| Grad-CAM | `src/xai/` | Thư mục giữ chỗ |
| Thu thập/embedding bài báo | `src/nlp/` | Thư mục giữ chỗ; `data/corpus/` chưa có corpus |
| Xếp hạng/gợi ý | `src/recommender/` | Thư mục giữ chỗ |
| API, giao diện và cơ sở dữ liệu | `src/api/`, `src/ui/`, `src/database/` | Thư mục giữ chỗ |
| Thí nghiệm và kiểm thử | `notebooks/`, `reports/`, `tests/` | Chưa có notebook, metric, biểu đồ hay test |

### Nguyên tắc rút ra

- Chọn bài toán theo annotation thật: với dữ liệu hiện có, nghiên cứu phân loại; không tuyên bố detection/segmentation.
- Chia dữ liệu theo `Patient_ID`. Vì audit cục bộ tìm được ảnh trùng SHA-256 giữa các bệnh nhân, cần gom các bệnh nhân nối bởi ảnh trùng trước khi chia fold.
- Chỉ dùng train split để học và cân bằng lớp; validation dùng chọn mô hình; test giữ lại để đánh giá.
- So sánh hệ gợi ý bằng baseline và truy vấn có nhãn liên quan; chưa đặt sẵn số lượng corpus, trọng số ranking hay metric mục tiêu như thể đã được xác nhận.
- Các kết quả từ bài báo là kết quả của tác giả trên thiết lập của họ, không phải kết quả của LungScan-AI.
