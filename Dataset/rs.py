import os
import cv2
from PIL import Image
import numpy as np

# Load OpenCV DNN face detector
model_path = "models/res10_300x300_ssd_iter_140000.caffemodel"
config_path = "models/deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(config_path, model_path)


def is_black_white(img, threshold=5):
    """Reject black & white images based on color variance."""
    if img is None or img.ndim < 3:
        return True
    b, g, r = cv2.split(img)
    diff1 = cv2.absdiff(b, g).mean()
    diff2 = cv2.absdiff(g, r).mean()
    diff3 = cv2.absdiff(r, b).mean()
    return (diff1 + diff2 + diff3) / 3 < threshold


def detect_face_dnn(image, min_size=50):
    """Detects largest valid face using OpenCV DNN and returns (x, y, w, h)."""
    h, w = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    max_area = 0
    best_box = None
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < 0.5:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype("int")
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        bw, bh = x2 - x1, y2 - y1
        if bw < min_size or bh < min_size:
            continue

        area = bw * bh
        if area > max_area:
            max_area = area
            best_box = (x1, y1, bw, bh)
    return best_box


def is_cartoon_like(img, texture_thresh=50):
    """Reject cartoon-like images based on texture sharpness (Laplacian variance)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < texture_thresh


def has_realistic_skin(img, min_ratio=0.15):
    """Check if image has enough realistic skin pixels."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Broad skin-tone range
    lower = np.array([0, 40, 60], dtype=np.uint8)
    upper = np.array([25, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    ratio = cv2.countNonZero(mask) / (img.shape[0] * img.shape[1])
    return ratio > min_ratio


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

                face = detect_face_dnn(img)
                if not face:
                    print(f"❌ No face: {input_path}")
                    continue

                x, y, w, h = face
                cropped_face = img[y:y+h, x:x+w]

                # Reject cartoons/unrealistic faces
                if is_cartoon_like(cropped_face) or not has_realistic_skin(cropped_face):
                    print(f"❌ Skipped (cartoon/unrealistic): {input_path}")
                    continue

                # Add padding
                max_dim = max(w, h)
                pad = int(max_dim * padding_ratio)
                cx, cy = x + w // 2, y + h // 2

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
    input_dir = "/home/aarish/final_dataset/wikimedia_extraction/images"
    output_dir = "/home/aarish/final_dataset/faces512_wikimedia"
    face_crop_resize_recursive(input_dir, output_dir)
    # input_dir = "/home/aarish/final_dataset/search_api/images"
    # output_dir = "/home/aarish/final_dataset/faces512_search_api"
    # face_crop_resize_recursive(input_dir, output_dir)
