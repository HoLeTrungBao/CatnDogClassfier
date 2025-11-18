from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# ================== CẤU HÌNH ==================
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = 'cat_dog_model.h5'  # sửa đúng tên model của bạn
model = load_model(MODEL_PATH)

IMG_WIDTH, IMG_HEIGHT = 150, 150  # giống khi training
SCALE_METHOD = '255'  # nếu MobileNetV2 thì dùng 'mobilenet'

# ================== TRANG CHỦ ==================
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    image_url = None

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            return render_template('index.html', prediction_result=None)

        # Lưu ảnh
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        image_url = file_path

        # Dự đoán
        try:
            img = image.load_img(file_path, target_size=(IMG_WIDTH, IMG_HEIGHT))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)

            # Chuẩn hóa ảnh
            if SCALE_METHOD == '255':
                img_array = img_array / 255.0
            else:
                img_array = img_array / 127.5 - 1.0

            prediction = model.predict(img_array, verbose=0)[0][0]

            # Xác định class
            if prediction >= 0.5:
                result_class = "Dog"
                confidence = f"{prediction*100:.2f}%"
            else:
                result_class = "Cat"
                confidence = f"{(1 - prediction)*100:.2f}%"

            prediction_result = {"class": result_class, "confidence": confidence}

        except Exception as e:
            prediction_result = {"class": "Lỗi", "confidence": str(e)}

    return render_template('index.html', prediction_result=prediction_result, image_url=image_url)

# ================== CHẠY SERVER ==================
if __name__ == '__main__':
    app.run(debug=True)
