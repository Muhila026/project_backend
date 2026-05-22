"""
POST /api/enroll
================
Accepts a JSON body with:
  - user_name  (str)
  - role       (str, optional)
  - metadata   (str, optional)
  - image_base64 (str) — data:image/jpeg;base64,... from webcam snapshot

Pipeline:
  1. Decode base64 image
  2. Run Dlib face detection
  3. Extract 128-dim embedding
  4. Save user + image + embedding to MongoDB
"""
import json
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from database import get_db
from dlib_pipeline import (
    decode_base64_image,
    extract_embedding_from_image,
    simulate_embedding,
    models_loaded,
)
from models import EnrollResponse

router = APIRouter()


class EnrollRequest(BaseModel):
    user_name: str
    role: Optional[str] = "Staff"
    metadata: Optional[str] = ""
    image_base64: Optional[str] = None   # can be empty for testing


@router.post("/enroll", response_model=EnrollResponse)
async def enroll_user(req: EnrollRequest):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")

    user_name = req.user_name.strip()
    if not user_name:
        raise HTTPException(status_code=400, detail="user_name is required")

    embedding = None
    face_detected = False
    image_base64 = req.image_base64 or ""

    # ── Run Dlib pipeline ──────────────────────────────────────────────────
    if image_base64 and models_loaded():
        try:
            img_bgr = decode_base64_image(image_base64)
            faces, count = extract_embedding_from_image(img_bgr)
            if faces:
                embedding = faces[0]["embedding"]   # use first detected face
                face_detected = True
            else:
                # No face detected — still save the user but flag it
                embedding = simulate_embedding(user_name)
                face_detected = False
        except Exception as e:
            print(f"[ENROLL] Dlib pipeline error: {e}")
            embedding = simulate_embedding(user_name)
            face_detected = False
    else:
        # Dlib models not loaded → use simulation for demo
        embedding = simulate_embedding(user_name)
        face_detected = False

    dlib_score_json = json.dumps(embedding)
    user_id = str(uuid.uuid4())

    doc = {
        "user_id":    user_id,
        "user_name":  user_name,
        "role":       req.role or "Staff",
        "metadata":   req.metadata or "",
        "image_path": image_base64,     # store the data-URL directly
        "dlib_score": dlib_score_json,
        "created_at": datetime.utcnow().isoformat(),
    }

    try:
        await db.users.insert_one(doc)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB insert failed: {e}")

    return EnrollResponse(
        success=True,
        message=f"User '{user_name}' enrolled successfully.",
        user_id=user_id,
        dlib_score=dlib_score_json,
        face_detected=face_detected,
    )
