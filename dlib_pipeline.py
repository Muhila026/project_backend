"""
Dlib Face Recognition Pipeline
================================
Handles:
  1. Loading pre-trained models (shape predictor + ResNet descriptor)
  2. Face detection (HOG-based + optional CNN)
  3. Face alignment via 68 landmark predictor
  4. 128-dimensional embedding extraction
  5. Euclidean distance comparison

Model files expected in: ./models/
  - shape_predictor_68_face_landmarks.dat
  - dlib_face_recognition_resnet_model_v1.dat
"""
import os
import base64
import json
import numpy as np
from io import BytesIO
from PIL import Image
import cv2

# ── Dlib import (with helpful error message) ────────────────────────────────
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("[DLIB] WARNING: dlib not installed. Run util/autoInstallDlib.py first.")

# ── Model paths ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SHAPE_PRED_PATH = os.path.join(MODELS_DIR, "shape_predictor_68_face_landmarks.dat")
FACE_REC_PATH   = os.path.join(MODELS_DIR, "dlib_face_recognition_resnet_model_v1.dat")

# ── Globals (loaded once at startup) ────────────────────────────────────────
detector       = None
shape_predictor = None
face_rec_model  = None


def load_models():
    """Load Dlib models into module-level globals. Call once at startup."""
    global detector, shape_predictor, face_rec_model

    if not DLIB_AVAILABLE:
        print("[DLIB] Models NOT loaded — dlib unavailable.")
        return False

    os.makedirs(MODELS_DIR, exist_ok=True)

    missing = []
    if not os.path.exists(SHAPE_PRED_PATH):
        missing.append("shape_predictor_68_face_landmarks.dat")
    if not os.path.exists(FACE_REC_PATH):
        missing.append("dlib_face_recognition_resnet_model_v1.dat")

    if missing:
        print(f"[DLIB] Missing model files in {MODELS_DIR}: {missing}")
        print("[DLIB] Run: python download_models.py")
        return False

    detector        = dlib.get_frontal_face_detector()
    shape_predictor = dlib.shape_predictor(SHAPE_PRED_PATH)
    face_rec_model  = dlib.face_recognition_model_v1(FACE_REC_PATH)

    print(f"[DLIB] ✓ HOG face detector loaded")
    print(f"[DLIB] ✓ 68-point shape predictor loaded")
    print(f"[DLIB] ✓ ResNet-34 face descriptor loaded (128-dim)")
    return True


def models_loaded() -> bool:
    return detector is not None and shape_predictor is not None and face_rec_model is not None


# ── Image decode helpers ─────────────────────────────────────────────────────
def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64 data-URL or raw base64 string into an OpenCV BGR image."""
    if b64_string.startswith("data:"):
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    pil_img   = Image.open(BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Core pipeline ────────────────────────────────────────────────────────────
def detect_faces(img_bgr: np.ndarray):
    """Return list of dlib rectangles for detected faces."""
    if not models_loaded():
        return []
    img_rgb = bgr_to_rgb(img_bgr)
    return detector(img_rgb, 1)


def get_embedding(img_bgr: np.ndarray, face_rect) -> list:
    """
    Given a BGR image and a dlib face rectangle,
    extract the 128-dimensional face embedding.
    Returns a Python list of 128 floats.
    """
    img_rgb = bgr_to_rgb(img_bgr)
    shape   = shape_predictor(img_rgb, face_rect)
    descriptor = face_rec_model.compute_face_descriptor(img_rgb, shape)
    return list(descriptor)


def euclidean_distance(vec1: list, vec2: list) -> float:
    """Compute Euclidean distance between two 128-dim embeddings."""
    a = np.array(vec1)
    b = np.array(vec2)
    return float(np.linalg.norm(a - b))


def extract_embedding_from_image(img_bgr: np.ndarray):
    """
    High-level: detect all faces, return list of (embedding, bounding_box_dict).
    Returns: (faces_list, faces_count)
      faces_list = [{"embedding": [...128 floats...], "box": {x,y,w,h}}, ...]
    """
    faces = detect_faces(img_bgr)
    results = []
    for rect in faces:
        embedding = get_embedding(img_bgr, rect)
        box = {
            "x": rect.left(),
            "y": rect.top(),
            "w": rect.width(),
            "h": rect.height()
        }
        results.append({"embedding": embedding, "box": box})
    return results, len(faces)


def find_best_match(query_embedding: list, db_users: list, threshold: float = 0.6):
    """
    Compare query_embedding against all users in db.
    db_users: list of dicts with keys: user_id, user_name, dlib_score (JSON string)
    Returns: (best_user_dict, best_distance) or (None, None)
    """
    best_dist = float("inf")
    best_user = None

    for user in db_users:
        try:
            stored_vec = json.loads(user.get("dlib_score", "[]"))
            if not stored_vec or len(stored_vec) != 128:
                continue
            dist = euclidean_distance(query_embedding, stored_vec)
            if dist < best_dist:
                best_dist = dist
                best_user = user
        except Exception:
            continue

    if best_user and best_dist < threshold:
        return best_user, best_dist
    return None, best_dist


# ── Fallback simulation (when dlib not available) ────────────────────────────
def simulate_embedding(seed_name: str = "") -> list:
    """
    Generate a deterministic pseudo-embedding for demo/testing
    when Dlib models are not loaded.
    """
    seed = sum(ord(c) for c in seed_name) if seed_name else 42
    rng  = np.random.default_rng(seed)
    vec  = rng.normal(0, 0.3, 128).tolist()
    return vec
