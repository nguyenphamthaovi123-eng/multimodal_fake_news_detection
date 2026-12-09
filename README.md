# Thực nghiệm Phát hiện Tin giả Đa phương thức & Phân loại Mức độ Thiệt hại (CrisisMMD)

Kho lưu trữ chứa mã nguồn thực nghiệm và các tập dữ liệu phục vụ bài toán phân loại đa phương thức (văn bản và hình ảnh) trên bộ dữ liệu CrisisMMD kết hợp khung mô hình MDF-FND.

## Thành phần trong kho lưu trữ

- `multimodal_fake_news_detection.py`: Mã nguồn PyTorch thực hiện trích xuất đặc trưng (BERT & ResNet-50), xây dựng kiến trúc mô hình MDF-FND (UEM, GAT, hợp nhất động Dempster-Shafer), huấn luyện đối chứng với các mô hình cơ sở và vẽ biểu đồ đánh giá.
- `crisismmd_damage_train.csv`: Tập dữ liệu huấn luyện (2.468 mẫu; gồm các cột: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`).
- `crisismmd_damage_dev.csv`: Tập dữ liệu kiểm định / validation (529 mẫu).
- `crisismmd_damage_test.csv`: Tập dữ liệu kiểm thử (529 mẫu).

## Ghi chú về dữ liệu và mã nguồn

- Ba tệp `crisismmd_damage_*.csv` gồm tổng cộng 3.526 mẫu thuộc 7 sự kiện thiên tai (`california_wildfires`, `hurricane_harvey`, `hurricane_irma`, `hurricane_maria`, `iraq_iran_earthquake`, `mexico_earthquake`, `srilanka_floods`) với các nhãn số nguyên `0`, `1` và `2`.
- Các tệp hình ảnh tương ứng với cột `image_path` (`data_image/...`) được lưu trữ riêng ngoài kho lưu trữ này (https://drive.google.com/file/d/1yNnVgqI8lJj7FYJcNOCmXQxlUFth6L0t/view?usp=sharing).
- Tệp `multimodal_fake_news_detection.py` hiện đang hỗ trợ nạp đặc trưng lưu sẵn hoặc tải trực tiếp cấu hình `informative` của `QCRI/CrisisMMD` từ Hugging Face; có thể điều chỉnh lại đường dẫn đọc CSV/ảnh cục bộ và số lớp đầu ra (`num_classes`) tùy theo kịch bản thực nghiệm.
