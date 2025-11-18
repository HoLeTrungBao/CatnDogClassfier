import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

# ================= 1️⃣ DATASET =================
train_dir = r'D:\DSS\HoLeTrungBao_2374802010030_lab9\dataset\train'
val_dir   = r'D:\DSS\HoLeTrungBao_2374802010030_lab9\dataset\validation'

# Kiểm tra folder
if not os.path.exists(train_dir) or not os.path.exists(val_dir):
    raise FileNotFoundError("Folder train hoặc validation không tồn tại!")

# Tăng cường dữ liệu cho train
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='binary'
)

# ================= 2️⃣ BUILD MODEL =================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # 0=cat, 1=dog
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ================= 3️⃣ TRAIN MODEL =================
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=val_generator
)

# ================= 4️⃣ SAVE MODEL =================
model.save('cat_dog_model.h5')
print("Training hoàn tất, model được lưu là cat_dog_model.h5")
