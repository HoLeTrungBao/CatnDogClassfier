import os
from ml_core import TRAIN_DIR as train_dir, VAL_DIR as test_dir

print("Train folder exists:", os.path.exists(train_dir))
print("Test folder exists:", os.path.exists(test_dir))
