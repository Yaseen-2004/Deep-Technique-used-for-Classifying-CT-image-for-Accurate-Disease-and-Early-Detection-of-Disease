import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

from models.cnn_model import LungCNN

# ---------------- CONFIG ----------------
MODEL_PATH = "best_model.pth"

CLASSES = ["normal", "benign", "malignant"]
LABELS = ["Normal", "Benign", "Malignant"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = LungCNN(num_classes=3).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model

model = load_model()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- GRAD-CAM FUNCTION ----------------
def generate_gradcam(model, input_tensor):

    gradients = []
    activations = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.features[-1]

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    output = model(input_tensor)
    pred_class = torch.argmax(output, dim=1).item()

    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    grads = gradients[0].detach().cpu().numpy()[0]
    acts = activations[0].detach().cpu().numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cv2.GaussianBlur(cam, (15, 15), 0)

    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    cam = cv2.resize(cam, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    return heatmap

# ---------------- SIDEBAR ----------------
st.sidebar.title("📘 Project Information")

st.sidebar.markdown("""
### 🧠 Lung Cancer Detection System

This project uses a **Convolutional Neural Network (CNN)** to classify lung CT scan images into:

- Normal  
- Benign  
- Malignant  

### ⚙️ Technologies Used
- PyTorch  
- OpenCV  
- Streamlit  

### 🔍 Key Features
- Automatic classification  
- Grad-CAM visualization  
- Confidence score  

### 📊 Model Info
- Input Size: 224 × 224  
- Classes: 3  
- Architecture: CNN  

### 🎯 Objective
To assist in early detection of lung cancer using AI.
""")

# ---------------- MAIN UI ----------------
st.title("🧠 Lung Cancer Detection System")
st.write("Upload a CT scan image to get prediction and heatmap visualization.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg", "jfif"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, pred_class = torch.max(probs, 1)

    pred_label = LABELS[pred_class.item()]
    confidence_val = confidence.item() * 100

    # Grad-CAM
    heatmap = generate_gradcam(model, input_tensor)

    # Prepare overlay
    orig = np.array(image.resize((224, 224)))
    orig = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)

    # ---------------- DISPLAY ----------------
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Original Image", use_column_width=True)

    with col2:
        st.image(overlay, caption="Grad-CAM Heatmap", use_column_width=True)

    # ---------------- PREDICTION ----------------
    st.subheader("🔍 Prediction Result")
    st.write(f"**Class:** {pred_label}")
    st.write(f"**Confidence:** {confidence_val:.2f}%")

    # Confidence bar
    st.progress(int(confidence_val))

    # ---------------- REPORT ----------------
    st.subheader("📄 Result Report")

    report = f"""
LUNG CANCER DETECTION REPORT

Predicted Class: {pred_label}
Confidence Score: {confidence_val:.2f}%

Interpretation:
The model has classified the CT scan as {pred_label}.

Clinical Insight:
- Normal: No abnormalities detected.
- Benign: Non-cancerous growth.
- Malignant: Possible cancerous region.

Explanation:
Grad-CAM highlights the regions influencing the prediction.

Note:
This system is for educational purposes only and not a substitute for medical diagnosis.
"""

    st.text(report)

    # Download report
    st.download_button(
        label="📥 Download Report",
        data=report,
        file_name="lung_cancer_report.txt",
        mime="text/plain"
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("Developed by **Syed Mohammed Yaseen** | Presidency University")