import os
import cv2
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections


# ------------------------------------------------------------
# Load YOLOv8 face detection model (PyTorch, no TensorFlow)
# ------------------------------------------------------------
model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
model = YOLO(model_path)


def is_black_white(img, threshold=5):
    """Reject black & white images based on color variance."""
    if img is None or img.ndim < 3:
        return True
    b, g, r = cv2.split(img)
    diff1 = cv2.absdiff(b, g).mean()
    diff2 = cv2.absdiff(g, r).mean()
    diff3 = cv2.absdiff(r, b).mean()
    return (diff1 + diff2 + diff3) / 3 < threshold


def detect_face_yolo(image, conf_thresh=0.7):
    """Detects largest face using YOLOv8 face detector."""
    output = model(image)[0]  # inference
    results = Detections.from_ultralytics(output)

    if len(results.xyxy) == 0:
        return None

    # filter by confidence
    faces = []
    for i, box in enumerate(results.xyxy):
        conf = results.confidence[i]
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = box.astype(int)
        faces.append((x1, y1, x2, y2, conf))

    if not faces:
        return None

    # pick the largest face
    x1, y1, x2, y2, _ = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
    return (x1, y1, x2, y2)


def face_crop_resize_recursive(input_dir, output_dir, size=(512, 512), padding_ratio=0.2):
    os.makedirs(output_dir, exist_ok=True)

    for root, _, files in os.walk(input_dir):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue

            input_path = os.path.join(root, filename)
            relative_path = os.path.relpath(root, input_dir)
            output_subdir = os.path.join(output_dir, relative_path)
            os.makedirs(output_subdir, exist_ok=True)
            output_path = os.path.join(output_subdir, filename)

            try:
                img = cv2.imread(input_path)
                if img is None:
                    print(f"Unreadable: {input_path}")
                    continue

                # Reject black & white
                if is_black_white(img):
                    print(f"❌ Skipped (B/W): {input_path}")
                    continue

                # Face detection
                face_box = detect_face_yolo(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                if not face_box:
                    print(f"❌ No face: {input_path}")
                    continue

                x1, y1, x2, y2 = face_box
                w, h = x2 - x1, y2 - y1
                if w < 50 or h < 50:  # reject too small faces
                    print(f"❌ Face too small: {input_path}")
                    continue

                # Add padding
                max_dim = max(w, h)
                pad = int(max_dim * padding_ratio)
                cx, cy = x1 + w // 2, y1 + h // 2

                left = max(cx - (max_dim // 2 + pad), 0)
                top = max(cy - (max_dim // 2 + pad), 0)
                right = min(cx + (max_dim // 2 + pad), img.shape[1])
                bottom = min(cy + (max_dim // 2 + pad), img.shape[0])

                cropped = img[top:bottom, left:right]

                # Save resized face
                pil_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
                pil_img = pil_img.resize(size, Image.LANCZOS)
                pil_img.save(output_path)

                print(f"✅ Face saved: {input_path} → {output_path}")
            except Exception as e:
                print(f"❌ Error on {input_path}: {e}")


# Example usage
if __name__ == "__main__":
    input_dir = "/home/aarish/search_api/images"
    output_dir = "/home/aarish/search_api/faces512"
    face_crop_resize_recursive(input_dir, output_dir)
