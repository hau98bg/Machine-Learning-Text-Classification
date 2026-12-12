# NewsAI – Phân loại tin tức thông minh

## Giới thiệu đề tài

Ứng dụng thuật toán Multinomial Naive Bayes trong bài toán phân loại văn bản tin tức tiếng Anh.

Dự án sử dụng phương pháp Bag of Words để biểu diễn văn bản và thuật toán Multinomial Naive Bayes để phân loại tin tức thành 5 nhóm chủ đề:

- Business – Kinh doanh
- Entertainment – Giải trí
- Politics – Chính trị
- Sport – Thể thao
- Tech – Công nghệ

## Chức năng chính

- Giao diện Dashboard hiện đại.
- Phân loại văn bản nhập từ bàn phím.
- Phân loại một hoặc nhiều file TXT.
- Phân loại hàng loạt từ file ZIP.
- Hiển thị biểu đồ xác suất dự đoán.
- Lưu lịch sử phân loại bằng SQLite.
- Tìm kiếm, lọc và xóa lịch sử.
- Xuất kết quả dưới dạng CSV.
- Trực quan hóa kết quả đánh giá mô hình.

## Công nghệ sử dụng

- Python
- Scikit-learn
- Streamlit
- Pandas
- Plotly
- SQLite
- Joblib

## Kết quả đánh giá mô hình

| Chỉ số | Kết quả |
|---|---:|
| Tổng số văn bản sau loại trùng | 2.126 |
| Tập huấn luyện | 1.700 |
| Tập kiểm thử | 426 |
| Dự đoán chính xác | 419 |
| Dự đoán sai | 7 |
| Accuracy | 98,36% |

Các số liệu được ghi nhận từ lần huấn luyện và kiểm thử trước đó.

