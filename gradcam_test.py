import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import time
from torchvision import transforms
from PIL import Image

from models.cnn_model import LungCNN

# ---------------- CONFIG ----------------
DATA_DIR = "data/test"
OUTPUT_DIR = "outputs/heatmaps"

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = ["normal", "benign", "malignant"]
LABELS = ["Normal", "Benign", "Malignant"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
model = LungCNN(num_classes=3).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

# ---------------- AUTO IMAGE PICK ----------------
def get_random_image():
    while True:
        class_name = random.choice(CLASSES)
        class_path = os.path.join(DATA_DIR, class_name)

        images = os.listdir(class_path)
        if len(images) == 0:
            continue

        image_name = random.choice(images)
        img_path = os.path.join(class_path, image_name)

        return img_path, class_name

img_path, true_class = get_random_image()

print(f"Selected Image: {img_path}")
print(f"Actual Class: {true_class}")

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- LOAD IMAGE ----------------
image = Image.open(img_path).convert("L")
input_tensor = transform(image).unsqueeze(0).to(device)

# ---------------- HOOK STORAGE ----------------
gradients = []
activations = []

def forward_hook(module, inp, out):
    activations.clear()
    activations.append(out)

def backward_hook(module, grad_input, grad_output):
    gradients.clear()
    gradients.append(grad_output[0])

# ---------------- TARGET LAYER ----------------
target_layer = model.features[-1]

forward_handle = target_layer.register_forward_hook(forward_hook)

if hasattr(target_layer, "register_full_backward_hook"):
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
else:
    backward_handle = target_layer.register_backward_hook(backward_hook)

# ---------------- FORWARD ----------------
output = model(input_tensor)
pred_class = torch.argmax(output, dim=1).item()

# ---------------- BACKWARD ----------------
model.zero_grad()
output[0, pred_class].backward()

# ---------------- REMOVE HOOKS ----------------
forward_handle.remove()
backward_handle.remove()

# ---------------- GRAD-CAM ----------------
grads = gradients[0].detach().cpu().numpy()[0]
acts = activations[0].detach().cpu().numpy()[0]

weights = np.mean(grads, axis=(1, 2))
cam = np.zeros(acts.shape[1:], dtype=np.float32)

for i, w in enumerate(weights):
    cam += w * acts[i]

# Apply ReLU
cam = np.maximum(cam, 0)

# Smooth heatmap
cam = cv2.GaussianBlur(cam, (15, 15), 0)

# Normalize
cam -= cam.min()
cam /= (cam.max() + 1e-8)

# Resize
cam = cv2.resize(cam, (224, 224))

# ---------------- HEATMAP ----------------
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

# ---------------- ORIGINAL IMAGE ----------------
orig = cv2.imread(img_path)
orig = cv2.resize(orig, (224, 224))

# ---------------- OVERLAY ----------------
overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)

# ---------------- LABEL FIX ----------------
true_idx = CLASSES.index(true_class)
true_label = LABELS[true_idx]
pred_label = LABELS[pred_class]

# ---------------- SAVE FILES ----------------
timestamp = int(time.time())

overlay_path = os.path.join(OUTPUT_DIR, f"overlay_{pred_label}_{timestamp}.jpg")
original_path = os.path.join(OUTPUT_DIR, f"original_{timestamp}.jpg")
combined_path = os.path.join(OUTPUT_DIR, f"comparison_{timestamp}.jpg")

cv2.imwrite(overlay_path, overlay)
cv2.imwrite(original_path, orig)

# Side-by-side comparison
combined = np.hstack((orig, overlay))
cv2.imwrite(combined_path, combined)

print("\nSaved files:")
print(f"Overlay: {overlay_path}")
print(f"Original: {original_path}")
print(f"Comparison: {combined_path}")

# ---------------- DISPLAY ----------------
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title(f"Pred: {pred_label} | Actual: {true_label}")
plt.axis("off")

plt.tight_layout()
plt.show()