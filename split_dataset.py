import os
import random
import shutil

# Original dataset path
source_dir = r"C:\Users\USER\OneDrive\Desktop\URE_Project\DATA_SET\The IQ-OTHNCCD lung cancer dataset"

# Target base path
base_dir = r"C:\Users\USER\OneDrive\Desktop\URE_Project\URE_Project\lung_cancer_detection\data"

classes = ["BENIGN", "MALIGNANT", "NORMAL"]

for cls in classes:
    files = os.listdir(os.path.join(source_dir, cls))
    random.shuffle(files)

    train_split = int(0.7 * len(files))
    val_split = int(0.85 * len(files))

    train_files = files[:train_split]
    val_files = files[train_split:val_split]
    test_files = files[val_split:]

    for file in train_files:
        shutil.copy(
            os.path.join(source_dir, cls, file),
            os.path.join(base_dir, "train", cls.lower(), file)
        )

    for file in val_files:
        shutil.copy(
            os.path.join(source_dir, cls, file),
            os.path.join(base_dir, "val", cls.lower(), file)
        )

    for file in test_files:
        shutil.copy(
            os.path.join(source_dir, cls, file),
            os.path.join(base_dir, "test", cls.lower(), file)
        )

print("Dataset split completed!")