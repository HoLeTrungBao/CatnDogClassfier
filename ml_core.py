"""Cấu hình và các hàm dùng chung cho toàn dự án.

Mục tiêu: tránh viết lặp lại logic tiền xử lý ảnh / nạp model ở nhiều file.
Mỗi luồng (web, training, kiểm tra dữ liệu) chỉ cần import và gọi ra dùng.
"""
import os
import numpy as np
from tensorflow.keras.preprocessing import image

# ================== CẤU HÌNH DÙNG CHUNG ==================
IMG_WIDTH, IMG_HEIGHT = 150, 150
IMG_SIZE = (IMG_WIDTH, IMG_HEIGHT)

# '255' -> chia 255.0 ; ngược lại dùng chuẩn hoá kiểu MobileNet (-1..1)
SCALE_METHOD = '255'

MODEL_PATH = 'cat_dog_model.h5'

BASE_DIR = './dataset'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VAL_DIR = os.path.join(BASE_DIR, 'validation')

# Cache model: chỉ nạp 1 lần rồi tái sử dụng cho mọi request.
_model = None


def get_model():
    """Nạp model 1 lần duy nhất rồi trả về từ cache cho các lần gọi sau."""
    global _model
    if _model is None:
        from tensorflow.keras.models import load_model
        _model = load_model(MODEL_PATH)
    return _model


def preprocess_image(file_path):
    """Đọc ảnh từ đường dẫn và chuẩn hoá thành tensor sẵn sàng dự đoán."""
    img = image.load_img(file_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    if SCALE_METHOD == '255':
        img_array = img_array / 255.0
    else:
        img_array = img_array / 127.5 - 1.0

    return img_array


def predict_image(file_path):
    """Dự đoán nhãn cho 1 ảnh, trả về dict {class, confidence}."""
    img_array = preprocess_image(file_path)
    prediction = get_model().predict(img_array, verbose=0)[0][0]

    if prediction >= 0.5:
        return {"class": "Dog", "confidence": f"{prediction * 100:.2f}%"}
    return {"class": "Cat", "confidence": f"{(1 - prediction) * 100:.2f}%"}
