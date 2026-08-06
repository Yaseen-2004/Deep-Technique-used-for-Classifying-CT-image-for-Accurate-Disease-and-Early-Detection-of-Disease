import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import random

from models.cnn_model import LungCNN

# ---------------- CONFIG ----------------
MODEL_PATH = "best_model.pth"
DATA_DIR = "data/test"

CLASSES = ["normal", "benign", "malignant"]
LABELS = ["Normal", "Benign", "Malignant"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
model = LungCNN(num_classes=3).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- AUTO IMAGE PICK ----------------
def get_random_image():
    while True:
        class_name = random.choice(CLASSES)
        class_path = os.path.join(DATA_DIR, class_name)

        if not os.path.exists(class_path):
            continue

        images = os.listdir(class_path)
        if len(images) == 0:
            continue

        image_name = random.choice(images)
        return os.path.join(class_path, image_name), class_name

# ---------------- PREDICTION FUNCTION ----------------
def predict_image(img_path):
    try:
        image = Image.open(img_path).convert("L")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None, None

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, pred_class = torch.max(probs, 1)

    return pred_class.item(), confidence.item()

# ---------------- MAIN ----------------
if __name__ == "__main__":

    print("\n🔹 Choose mode:")
    print("1. Random Image")
    print("2. Manual Image Path")

    choice = input("Enter choice (1 or 2): ")

    if choice == "1":
        img_path, true_class = get_random_image()
        print(f"\nSelected Image: {img_path}")
        print(f"Actual Class: {true_class}")

    elif choice == "2":
        img_path = input("Enter full image path: ")
        if not os.path.exists(img_path):
            print("❌ Invalid path!")
            exit()

        true_class = "Unknown"

    else:
        print("❌ Invalid choice!")
        exit()

    # ---------------- PREDICT ----------------
    pred_class, confidence = predict_image(img_path)

    if pred_class is None:
        print("❌ Prediction failed.")
    else:
        print("\n===== RESULT =====")
        print(f"Prediction: {LABELS[pred_class]}")
        print(f"Confidence: {confidence*100:.2f}%")