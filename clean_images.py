import os
from PIL import Image
import tensorflow as tf

# Đường dẫn đến thư mục dataset (chứa các thư mục train và validation)
BASE_DIR = './dataset'
count_deleted = 0

def clean_directory(root_dir):
    """Quét và xóa các file ảnh bị hỏng trong thư mục đã cho."""
    global count_deleted
    
    for subdir, dirs, files in os.walk(root_dir):
        print(f"Kiểm tra thư mục: {subdir}...")
        
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(subdir, file)
                
                try:
                    # Cố gắng mở file bằng Pillow và load dữ liệu để kiểm tra tính hợp lệ
                    img = Image.open(file_path)
                    img.verify() 
                    img.close()
                    
                    # Kiểm tra thêm bằng TensorFlow (để đảm bảo file không gây lỗi decode)
                    # Mặc dù bước này là tùy chọn, nó giúp phát hiện các lỗi decode phức tạp hơn
                    # Nếu TensorFlow vẫn báo lỗi, ta sẽ bỏ qua bước này để script chạy nhanh hơn
                    # tf.io.read_file(file_path)python clean_images.py
                    
                except Exception as e:
                    # Nếu xảy ra bất kỳ lỗi nào, file được coi là bị hỏng
                    print(f"  ❌ File bị hỏng/lỗi: {file_path}")
                    os.remove(file_path)
                    count_deleted += 1

if __name__ == "__main__":
    
    # Kiểm tra tập huấn luyện và đánh giá
    if os.path.exists(BASE_DIR):
        print("Bắt đầu dọn dẹp file ảnh bị hỏng...")
        clean_directory(BASE_DIR)
        print(f"\n✅ Dọn dẹp hoàn tất. Tổng cộng {count_deleted} file đã bị xóa.")
    else:
        print(f"🚨 LỖI: Thư mục '{BASE_DIR}' không tồn tại. Vui lòng chạy split_data.py trước.")