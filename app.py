from flask import Flask, render_template, request
import os

from ml_core import get_model, predict_image

# ================== CẤU HÌNH ==================
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Nạp sẵn model 1 lần khi khởi động (các request sau dùng lại từ cache)
get_model()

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

        # Dự đoán (tái sử dụng hàm dùng chung)
        try:
            prediction_result = predict_image(file_path)
        except Exception as e:
            prediction_result = {"class": "Lỗi", "confidence": str(e)}

    return render_template('index.html', prediction_result=prediction_result, image_url=image_url)

# ================== CHẠY SERVER ==================
if __name__ == '__main__':
    app.run(debug=True)
