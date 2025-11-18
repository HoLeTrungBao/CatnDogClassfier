import os
import shutil
import random

# --- CẤU HÌNH ---
# Dựa trên cấu trúc thư mục của bạn: Thư mục chứa Cat/Dog
BASE_SOURCE_DIR = './kaggle_data/train/kaggle_data' 

# Thư mục đích chính
BASE_DEST_DIR = './dataset'

# Tỷ lệ phân chia (80% train, 20% validation)
SPLIT_RATIO = 0.8
CLASSES = ['Cat', 'Dog'] # Tên thư mục lớp nguồn

# --- KHỞI TẠO CẤU TRÚC THƯ MỤC ĐÍCH ---
def setup_directories():
    """Xóa và tạo lại các thư mục đích là 'cat' và 'dog' (số ít, chữ thường)."""
    print("Thiết lập cấu trúc thư mục đích...")
    
    # Xóa thư mục dataset cũ
    if os.path.exists(BASE_DEST_DIR):
        print(f"  -> Xóa thư mục cũ: {BASE_DEST_DIR}")
        try:
            shutil.rmtree(BASE_DEST_DIR)
        except OSError as e:
            print(f"🚨 LỖI KHÔNG THỂ XÓA: {e}. Vui lòng đảm bảo không có file nào đang mở từ thư mục này.")
            return False
        
    # Tạo cấu trúc train/cat, train/dog, validation/cat, validation/dog
    for set_name in ['train', 'validation']:
        # Dùng tên thư mục đích là số ít và chữ thường
        for class_name in ['cat', 'dog']: 
            dir_path = os.path.join(BASE_DEST_DIR, set_name, class_name)
            os.makedirs(dir_path, exist_ok=True)
            
    print(f"  -> Đã tạo cấu trúc mới trong: {BASE_DEST_DIR}")
    return True

# --- HÀM PHÂN CHIA VÀ DI CHUYỂN FILE ---
def split_and_move():
    print("\nBắt đầu phân chia và di chuyển file...")
    
    total_moved = 0
    
    for class_folder in CLASSES: # Ví dụ: 'Cat', 'Dog'
        
        # Tên thư mục đích là chữ thường và số ít ('cat', 'dog')
        dest_class_name = class_folder.lower() 
        source_path = os.path.join(BASE_SOURCE_DIR, class_folder)
        
        if not os.path.exists(source_path):
            print(f"🚨 LỖI: Thư mục nguồn '{source_path}' không tồn tại. Bỏ qua.")
            continue
            
        # Lấy danh sách TẤT CẢ file, chỉ giữ lại file (tối ưu hóa bộ lọc)
        all_files = [f for f in os.listdir(source_path) if os.path.isfile(os.path.join(source_path, f))]
        random.shuffle(all_files) # Xáo trộn ngẫu nhiên
        
        if not all_files:
            print(f"⚠️ Thư mục '{class_folder}' rỗng hoặc không chứa file.")
            continue

        # Phân chia tập huấn luyện và kiểm tra
        num_train = int(len(all_files) * SPLIT_RATIO)
        train_set = all_files[:num_train]
        validation_set = all_files[num_train:]
        
        print(f"  [{class_folder}] Tổng: {len(all_files)}, Train: {len(train_set)}, Validation: {len(validation_set)}")
        
        # Di chuyển file
        for set_type, file_list in [('train', train_set), ('validation', validation_set)]:
            for fname in file_list:
                src = os.path.join(source_path, fname)
                dst = os.path.join(BASE_DEST_DIR, set_type, dest_class_name, fname)
                
                try:
                    shutil.move(src, dst)
                    total_moved += 1
                except Exception as e:
                    print(f"🚨 Lỗi di chuyển file {fname} đến {dst}: {e}")
            
    print(f"\n✅ Phân chia dữ liệu hoàn tất! Tổng cộng {total_moved} file đã được di chuyển.")

# --- CHẠY CHƯƠNG TRÌNH CHÍNH ---
if __name__ == "__main__":
    if not os.path.exists(BASE_SOURCE_DIR):
        print(f"🚨 LỖI NGHIÊM TRỌNG: Thư mục nguồn gốc '{BASE_SOURCE_DIR}' không tồn tại.")
        print("Vui lòng kiểm tra lại đường dẫn và đảm bảo ảnh gốc nằm trong cấu trúc: /kaggle_data/train/kaggle_data/ (chứa Cat/Dog)")
    else:
        if setup_directories():
            split_and_move()