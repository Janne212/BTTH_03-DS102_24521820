# BTTH_03-DS102_24521820
Bài tập thực hành 03 lớp DS102.R11.CNVN.1

# Thông tin người thực hiện
Họ và Tên: Phan Thị Thùy Trang

MSSV: 24521820

Gmail: 24521820@gm.uit.edu.vn

# Bố cục tổ chức folder
`data`: Lưu dữ liệu được sử dụng trong bài thực hành (dữ liệu crawl từ BTTH 01, chỉ giữ lại hai nhãn *architecture* và *art*)

`docs`: Lưu yêu cầu thực hiện của BTTH 03

`src`: Lưu tất cả file thực hiện yêu cầu của BTTH 03

`results`: Lưu thông tin độ đo của từng mô hình ở từng assignment trên hai tập train và test

# Nội dung bài thực hành
## 0. So sánh kết quả trên tập test của từng trường hợp
| Model Version | MSE | RMSE | MAE | R2 Score | 
|---|---|---|---|---|
| LR tự cài đặt | 0.41397 | 0.64340 | 0.50984 | -0.66856 |
| LR tự cài đặt + Chuẩn hóa | 0.37522 | 0.61255 | 0.48749 | -0.51240 | 
| LR tự cài đặt + Feature Extraction | 0.39978 | 0.63228 | 0.49327 | -0.61137 |
| LR-Sklearn | **0.37477** | **0.61218** | **0.48661** | **-0.51056** |
| LR-Sklearn + Chuẩn hóa | 0.37522 | 0.61255 | 0.48749 | -0.51240 | 
| LR-Sklearn + Feature Extraction | 0.39977 | 0.63228 | 0.49326 | -0.61136 | 

## 1. Lập trình Linear Regression sử dụng thư viện Numpy
Thực hiện tự lập trình lại Linear Regression và chạy kiểm thử với dữ liệu ảnh đã cào từ BTTH 01 gồm hai nhãn (bài toán phân loại nhị phân):
1. Cài đặt Linear Regression: `linear_regression.py`
2. Kiểm thử trên dữ liệu ảnh: `assignment_1.py`
3. Kết quả thực hiện: `result_1.csv`

- Thực hiện tự cài đặt Linear Regression và kiểm thử

## 2. Chuẩn hóa dữ liệu và so sánh ảnh hưởng của nó lên hiệu quả mô hình tự thiết kế
Tương tự với assignment 1 chỉ khác là bổ sung thêm hàm Normalize:
1. Cài đặt Linear Regression: `linear_regression.py`
2. Kiểm thử trên dữ liệu ảnh + chuẩn hóa: `assignment_2.py`
3. Kết quả thực hiện: `result_2.csv`

- Thực hiện tự cài đặt Linear Regression và kiểm thử với dữ liệu qua chuẩn hóa

## 3. Feature Engineering và so sánh ảnh hưởng của nó lên hiệu quả mô hình tự thiết kế
Tương tự với assignment 1 chỉ khác là bổ sung thêm hàm ExtractMergedFeature:
1. Cài đặt Linear Regression: `linear_regression.py`
2. Cài đặt phương pháp rút trích đặc trưng ảnh (HOG kết hợp Histogram HSV): `feature_extraction.py`
3. Kiểm thử trên dữ liệu ảnh + chuẩn hóa: `assignment_3.py`
4. Kết quả thực hiện: `result_3.csv`

- Thực hiện tự cài đặt Linear Regression và kiểm thử với dữ liệu qua rút trích đặc trưng

## 4. Lập trình Linear Regression sử dụng thư viện Sklearn và so sánh với mô hình tự thiết kế
Cài đặt Linear Regression sử dụng thư viện Sklearn kết hợp kiểm thử thêm 2 version là có chuẩn hóa và có rút trích đặc trưng:
1. Cài đặt, Kiểm thử trên dữ liệu ảnh + chuẩn hóa / rút trích đặc trưng ảnh: `assignment_4.py`
4. Kết quả thực hiện: `result_4.csv`

- Thực hiện cài đặt Linear Regression với Sklearn và kiểm thử với 3 version dữ liệu: "none": không có gì, "normalization": chuẩn hóa, "feature": rút trích đặc trưng