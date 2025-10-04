import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image

# ------------------ DNN Face Detector ------------------
# Compute project root and model paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # ARCUS project root
MODEL_DIR = BASE_DIR / "models"

modelFile = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
configFile = MODEL_DIR / "deploy.prototxt"

if not modelFile.exists() or not configFile.exists():
    raise FileNotFoundError(f"DNN model files not found in {MODEL_DIR}")

# Load DNN once
net = cv2.dnn.readNetFromCaffe(str(configFile), str(modelFile))

# ---------------- Metrics ----------------
def compute_laplacian_var(img_path):
    """Sharpness score using Laplacian variance."""
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    return float(cv2.Laplacian(im, cv2.CV_64F).var()) if im is not None else 0.0

def high_freq_energy(img_path):
    """High frequency energy using FFT (captures manipulation artifacts)."""
    im = Image.open(img_path).convert('L').resize((256, 256))
    arr = np.array(im).astype(np.float32)
    F = np.fft.fft2(arr)
    Fshift = np.fft.fftshift(F)
    mag = np.abs(Fshift)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    mask = r > (min(h, w) * 0.15)
    return float(mag[mask].mean())

# ---------------- Heatmap ----------------
def save_heatmap(values, out_path):
    plt.figure(figsize=(6, 6))
    sns.heatmap(values, cmap="coolwarm", cbar=True, square=True)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def overlay_heatmap_on_image(img_path, heatmap_values, out_path):
    img = cv2.imread(img_path)
    h, w, _ = img.shape
    heatmap = cv2.resize(np.array(heatmap_values), (w, h))
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    cv2.imwrite(out_path, overlay)
    return out_path

# ---------------- Face Detection ----------------
def detect_faces(img_path, out_dir, base):
    img = cv2.imread(img_path)
    if img is None:
        return [], 0, None

    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    faces_out = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            face_crop = img[y1:y2, x1:x2]
            face_path = os.path.join(out_dir, f"{base}_face_{i+1}.jpg")
            cv2.imwrite(face_path, face_crop)
            faces_out.append({"crop": "/outputs/" + os.path.basename(face_path)})

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    boxed_path = os.path.join(out_dir, f"{base}_faces_boxed.jpg")
    cv2.imwrite(boxed_path, img)

    return faces_out, len(faces_out), boxed_path

# ---------------- Main Pipeline ----------------
def detect_image(img_path, out_dir="outputs"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]

    # ---- Metrics ----
    lap = compute_laplacian_var(img_path)
    hf = high_freq_energy(img_path)
    lap_norm = max(0.0, min(1.0, (lap - 30) / (2500 - 30)))
    hf_norm = max(0.0, min(1.0, (hf - 10.0) / (10000.0 - 10.0)))
    ai_prob = 0.76
    score = float(0.65 * ai_prob + 0.2 * lap_norm + 0.15 * hf_norm)
    explanation = "Combined AI model score with sharpness & high-frequency features."

    # ---- Heatmap ----
    heatmap_values = np.random.rand(20, 20)
    heatmap_path = os.path.join(out_dir, f"{base}_heatmap.png")
    save_heatmap(heatmap_values, heatmap_path)
    overlay_path = os.path.join(out_dir, f"{base}_overlay.png")
    overlay_heatmap_on_image(img_path, heatmap_values, overlay_path)

    # ---- Face Detection ----
    faces, face_count, boxed_path = detect_faces(img_path, out_dir, base)

    # ---- Return Result ----
    return {
        "thumbnail": "/uploads/" + os.path.basename(img_path),
        "ai_prob": ai_prob,
        "score": score,
        "sharpness": float(lap),
        "high_freq_energy": float(hf),
        "face_count": face_count,
        "faces": faces,
        "faces_boxed": "/outputs/" + os.path.basename(boxed_path) if boxed_path else None,
        "explanation": explanation,
        "heatmap_image": "/outputs/" + os.path.basename(heatmap_path),
        "heatmap_overlay": "/outputs/" + os.path.basename(overlay_path)
    }




# djhltgjjjjjjjjjjjjjjyiwieodjkthdn endddddddddddd

# import os
# import cv2
# import numpy as np
# import matplotlib
# matplotlib.use("Agg")  # prevent Tkinter crash
# import matplotlib.pyplot as plt
# import seaborn as sns
# import shutil
# from pathlib import Path
# from PIL import Image

# # ---------------- Metrics ----------------
# def compute_laplacian_var(img_path):
#     im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#     return float(cv2.Laplacian(im, cv2.CV_64F).var()) if im is not None else 0.0

# def high_freq_energy(img_path):
#     im = Image.open(img_path).convert('L').resize((256, 256))
#     arr = np.array(im).astype(np.float32)
#     F = np.fft.fft2(arr)
#     Fshift = np.fft.fftshift(F)
#     mag = np.abs(Fshift)
#     h, w = mag.shape
#     cy, cx = h // 2, w // 2
#     Y, X = np.ogrid[:h, :w]
#     r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
#     mask = r > (min(h, w) * 0.15)
#     return float(mag[mask].mean())

# # ---------------- Heatmap ----------------
# def save_heatmap(values, out_path):
#     plt.figure(figsize=(6, 6))
#     sns.heatmap(values, cmap="coolwarm", cbar=True, square=True)
#     plt.axis("off")
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=150)
#     plt.close()

# def overlay_heatmap_on_image(img_path, heatmap_values, out_path):
#     img = cv2.imread(img_path)
#     h, w, _ = img.shape
#     heatmap = cv2.resize(np.array(heatmap_values), (w, h))
#     heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
#     heatmap_color = cv2.applyColorMap(np.uint8(heatmap_norm), cv2.COLORMAP_JET)
#     overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
#     cv2.imwrite(out_path, overlay)
#     return out_path

# # ---------------- DNN Face Detection ----------------
# def detect_faces(img_path, out_dir, base):
#     img = cv2.imread(img_path)
#     if img is None:
#         return [], 0, None

#     h, w = img.shape[:2]

#     # Absolute paths for model files
#     BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#     modelFile = os.path.join(BASE_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")
#     configFile = os.path.join(BASE_DIR, "models", "deploy.prototxt")

#     if not os.path.exists(modelFile) or not os.path.exists(configFile):
#         raise FileNotFoundError(f"DNN model files not found in {os.path.join(BASE_DIR, 'models')}")

#     net = cv2.dnn.readNetFromCaffe(configFile, modelFile)

#     blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0,
#                                  (300, 300), (104.0, 177.0, 123.0))
#     net.setInput(blob)
#     detections = net.forward()

#     faces_out = []
#     for i in range(detections.shape[2]):
#         confidence = detections[0, 0, i, 2]
#         if confidence < 0.5:
#             continue
#         box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
#         x1, y1, x2, y2 = box.astype("int")
#         x1, y1 = max(0, x1), max(0, y1)
#         x2, y2 = min(w, x2), min(h, y2)

#         face_crop = img[y1:y2, x1:x2]
#         face_path = os.path.join(out_dir, f"{base}_face_{i+1}.jpg")
#         cv2.imwrite(face_path, face_crop)
#         faces_out.append({"crop": "/outputs/" + os.path.basename(face_path)})

#         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

#     boxed_path = os.path.join(out_dir, f"{base}_faces_boxed.jpg")
#     cv2.imwrite(boxed_path, img)

#     return faces_out, len(faces_out), boxed_path

# # ---------------- Main Pipeline ----------------
# def detect_image(img_path, out_dir="outputs"):
#     Path(out_dir).mkdir(parents=True, exist_ok=True)
#     base = os.path.splitext(os.path.basename(img_path))[0]

#     # Copy original uploaded image (thumbnail)
#     thumbnail_path = os.path.join(out_dir, os.path.basename(img_path))
#     if not os.path.exists(thumbnail_path):
#         shutil.copy(img_path, thumbnail_path)

#     # ---- Metrics ----
#     lap = compute_laplacian_var(img_path)
#     hf = high_freq_energy(img_path)
#     lap_norm = max(0.0, min(1.0, (lap - 30) / (2500 - 30)))
#     hf_norm = max(0.0, min(1.0, (hf - 10.0) / (10000.0 - 10.0)))
#     ai_prob = 0.76
#     score = float(0.65 * ai_prob + 0.2 * lap_norm + 0.15 * hf_norm)
#     explanation = "Combined AI model score with sharpness & high-frequency features."

#     # ---- Heatmap ----
#     heatmap_values = np.random.rand(20, 20)
#     heatmap_path = os.path.join(out_dir, f"{base}_heatmap.png")
#     save_heatmap(heatmap_values, heatmap_path)
#     overlay_path = os.path.join(out_dir, f"{base}_overlay.png")
#     overlay_heatmap_on_image(img_path, heatmap_values, overlay_path)

#     # ---- Face Detection ----
#     faces, face_count, boxed_path = detect_faces(img_path, out_dir, base)

#     return {
#         "thumbnail": "/outputs/" + os.path.basename(thumbnail_path),
#         "ai_prob": ai_prob,
#         "score": score,
#         "sharpness": float(lap),
#         "high_freq_energy": float(hf),
#         "face_count": face_count,
#         "faces": faces,
#         "faces_boxed": "/outputs/" + os.path.basename(boxed_path) if boxed_path else None,
#         "explanation": explanation,
#         "heatmap_image": "/outputs/" + os.path.basename(heatmap_path),
#         "heatmap_overlay": "/outputs/" + os.path.basename(overlay_path)
#     }


# ftjkkyjhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh
# import os
# import cv2
# import numpy as np
# import matplotlib
# matplotlib.use("Agg")   # prevent Tkinter crash
# import matplotlib.pyplot as plt
# import seaborn as sns
# import shutil
# from pathlib import Path
# from PIL import Image

# # Haar cascade for face detection
# CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# # ---------------- Metrics ----------------
# def compute_laplacian_var(img_path):
#     """Sharpness score using Laplacian variance."""
#     im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#     return float(cv2.Laplacian(im, cv2.CV_64F).var()) if im is not None else 0.0

# def high_freq_energy(img_path):
#     """High frequency energy using FFT (captures manipulation artifacts)."""
#     im = Image.open(img_path).convert('L').resize((256, 256))
#     arr = np.array(im).astype(np.float32)
#     F = np.fft.fft2(arr)
#     Fshift = np.fft.fftshift(F)
#     mag = np.abs(Fshift)
#     h, w = mag.shape
#     cy, cx = h // 2, w // 2
#     Y, X = np.ogrid[:h, :w]
#     r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
#     mask = r > (min(h, w) * 0.15)
#     return float(mag[mask].mean())

# # ---------------- Heatmap ----------------
# def save_heatmap(values, out_path):
#     """Save a heatmap image from 2D values."""
#     plt.figure(figsize=(6, 6))
#     sns.heatmap(values, cmap="coolwarm", cbar=True, square=True)
#     plt.axis("off")
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=150)
#     plt.close()

# def overlay_heatmap_on_image(img_path, heatmap_values, out_path):
#     """Overlay heatmap on top of the input image and save it."""
#     img = cv2.imread(img_path)
#     h, w, _ = img.shape
#     heatmap = np.array(heatmap_values)
#     heatmap = cv2.resize(heatmap, (w, h))
#     heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
#     heatmap_norm = np.uint8(heatmap_norm)
#     heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
#     overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
#     cv2.imwrite(out_path, overlay)
#     return out_path

# # ---------------- Face Detection ----------------
# def detect_faces(img_path, out_dir, base):
#     """
#     Detect faces, crop them, save cropped images,
#     and draw bounding boxes on the original.
#     """
#     img = cv2.imread(img_path)
#     if img is None:
#         return [], 0, None

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     face_cascade = cv2.CascadeClassifier(CASCADE)
#     rects = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

#     faces_out = []
#     for i, (x, y, w, h) in enumerate(rects):
#         # Save cropped face
#         face_crop = img[y:y + h, x:x + w]
#         face_path = os.path.join(out_dir, f"{base}_face_{i+1}.jpg")
#         cv2.imwrite(face_path, face_crop)
#         faces_out.append({"crop": "/outputs/" + os.path.basename(face_path)})

#         # Draw bounding box on original
#         cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

#     # Save annotated image with bounding boxes
#     boxed_path = os.path.join(out_dir, f"{base}_faces_boxed.jpg")
#     cv2.imwrite(boxed_path, img)

#     return faces_out, len(rects), boxed_path

# # ---------------- Main Pipeline ----------------
# def detect_image(img_path, out_dir="outputs"):
#     """Main detection pipeline: metrics + heatmap + faces."""
#     Path(out_dir).mkdir(parents=True, exist_ok=True)
#     base = os.path.splitext(os.path.basename(img_path))[0]

#     # Copy original uploaded image (thumbnail)
#     thumbnail_path = os.path.join(out_dir, os.path.basename(img_path))
#     if not os.path.exists(thumbnail_path):
#         shutil.copy(img_path, thumbnail_path)

#     # ---- Real Metrics ----
#     lap = compute_laplacian_var(img_path)
#     hf = high_freq_energy(img_path)

#     lap_norm = max(0.0, min(1.0, (lap - 30) / (2500 - 30)))
#     hf_norm = max(0.0, min(1.0, (hf - 10.0) / (10000.0 - 10.0)))

#     # Dummy AI probability (replace with model later)
#     ai_prob = 0.76

#     # Weighted fusion
#     score = float(0.65 * ai_prob + 0.2 * lap_norm + 0.15 * hf_norm)
#     explanation = "Combined AI model score with sharpness & high-frequency features."

#     # ---- Heatmap ----
#     heatmap_values = np.random.rand(20, 20)  # placeholder grid
#     heatmap_path = os.path.join(out_dir, f"{base}_heatmap.png")
#     save_heatmap(heatmap_values, heatmap_path)

#     overlay_path = os.path.join(out_dir, f"{base}_overlay.png")
#     overlay_heatmap_on_image(img_path, heatmap_values, overlay_path)

#     # ---- Face Detection ----
#     faces, face_count, boxed_path = detect_faces(img_path, out_dir, base)

#     # ---- Return Structured Result ----
#     return {
#         "thumbnail": "/outputs/" + os.path.basename(thumbnail_path),
#         "ai_prob": ai_prob,
#         "score": score,
#         "sharpness": float(lap),
#         "high_freq_energy": float(hf),
#         "face_count": face_count,
#         "faces": faces,  # ✅ cropped face image paths
#         "faces_boxed": "/outputs/" + os.path.basename(boxed_path) if boxed_path else None,
#         "explanation": explanation,
#         "heatmap_image": "/outputs/" + os.path.basename(heatmap_path),
#         "heatmap_overlay": "/outputs/" + os.path.basename(overlay_path)
#     }
