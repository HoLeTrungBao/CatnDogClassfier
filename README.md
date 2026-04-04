# Cat and Dog Classifier - Web Application

Dự án sử dụng Convolutional Neural Network (CNN) để phân loại hình ảnh chó và mèo, được triển khai dưới dạng ứng dụng web sử dụng Flask.

## 📌 Tính năng
- Tải lên hình ảnh từ máy tính.
- Dự đoán chính xác hình ảnh là Chó (Dog) hay Mèo (Cat).
- Giao diện web trực quan, dễ sử dụng.

## 🛠 Công nghệ sử dụng
- **Ngôn ngữ:** Python
- **Thư viện AI:** TensorFlow, Keras, NumPy
- **Web Framework:** Flask
- **Xử lý ảnh:** Pillow (PIL)

## 📂 Cấu trúc dự án
- `app.py`: File chính để chạy web server Flask.
- `training.py`: Script huấn luyện mô hình CNN.
- `cat_dog_model.h5`: File lưu trữ mô hình đã được huấn luyện.
- `templates/`: Chứa các file giao diện HTML.
- `static/uploads/`: Thư mục lưu trữ ảnh người dùng tải lên để dự đoán.
- `clean_images.py` & `split_data.py`: Các công cụ tiền xử lý dữ liệu.

## 🚀 Hướng dẫn cài đặt và chạy

1. **Clone repository:**
   ```bash
   git clone [https://github.com/HoLeTrungBao/CatnDogClassfier.git](https://github.com/HoLeTrungBao/CatnDogClassfier.git)
   cd CatnDogClassfier
   Cài đặt thư viện:

Bash
pip install flask tensorflow numpy pillow
Chạy ứng dụng:

Bash
python app.py
Sau đó truy cập vào đường dẫn http://127.0.0.1:5000 trên trình duyệt.

📋 Ghi chú
Đảm bảo bạn đã có file cat_dog_model.h5 trong thư mục gốc.

Nếu muốn huấn luyện lại mô hình, hãy chuẩn bị dữ liệu trong thư mục dataset và chạy python training.py.

Cảm ơn bạn đã quan tâm đến dự án!

