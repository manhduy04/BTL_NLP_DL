# Data Card: VSEC Vietnamese Spell Correction Dataset

## 1. Dataset Summary

Dataset được sử dụng cho bài toán sửa lỗi chính tả tiếng Việt (Vietnamese Spell Correction).

Tổng số mẫu: 9341 câu.

Mỗi mẫu bao gồm:

* noisy_text: câu chứa lỗi chính tả
* clean_text: câu đã được sửa đúng

---

## 2. Motivation and Intended Use

Dataset được sử dụng để huấn luyện và đánh giá hệ thống sửa lỗi chính tả tiếng Việt.

Ứng dụng:

* Kiểm tra chính tả
* Hỗ trợ nhập liệu
* Tiền xử lý dữ liệu NLP

---

## 3. Dataset Sources

Nguồn:

https://huggingface.co/datasets/nguyenthanhasia/vsec-vietnamese-spell-correction

Ngày truy cập: [ghi ngày tải]

---

## 4. Dataset Composition

Tổng số mẫu: 9341

Train: 7472

Validation: 934

Test: 935

---

## 5. Data Collection Process

Dataset được xây dựng từ văn bản tiếng Việt có chứa lỗi chính tả và phiên bản đã được hiệu chỉnh.

---

## 6. Annotation Process

Mỗi câu lỗi được gán nhãn với câu đúng tương ứng.

---

## 7. Preprocessing

* Loại bỏ cột không cần thiết
* Đổi tên:

  * text → noisy_text
  * corrected_text → clean_text
* Chia train/dev/test

---

## 8. Train/Validation/Test Split

Train: 80%

Validation: 10%

Test: 10%

---

## 9. Label Distribution

Error Type:

* spelling_error

---

## 10. Data Quality Checks

Kiểm tra:

* Missing values
* Duplicate rows
* Encoding UTF-8

---

## 11. Ethical Considerations

Dataset chỉ sử dụng cho mục đích học tập và nghiên cứu.

---

## 12. Biases and Limitations

* Chủ yếu là văn bản tiếng Việt chuẩn.
* Có thể chưa bao phủ đầy đủ ngôn ngữ mạng xã hội hoặc teencode.

---

## 13. License and Access

Theo giấy phép và điều kiện của nguồn dữ liệu gốc.

---

## 14. Recommended Uses

* Spell Correction
* Text Normalization
* NLP Research

---

## 15. Prohibited or Risky Uses

Không sử dụng cho các mục đích vi phạm pháp luật hoặc tạo nội dung sai lệch.
