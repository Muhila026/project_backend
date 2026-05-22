"""
POST /api/recognize
===================
Accepts a base64 image frame from the View Panel.
Pipeline:
  1. Decode image
  2. Detect faces → extract embeddings
  3. Compare each face against all DB users (Euclidean distance)
  4. Return match results + bounding boxes for canvas overlay
"""
import json
from datetime import datetime

from fastapi import APIRouter, HTTPException
from database import get_db
from dlib_pipeline import (
    decode_base64_image,
    extract_embedding_from_image,
    find_best_match,
    simulate_embedding,
    models_loaded,
    euclidean_distance,
)
from models import RecognizeRequest, RecognizeResponse

router = APIRouter()

THRESHOLD = 0.6


@router.post("/recognize", response_model=RecognizeResponse)
async def recognize_face(req: RecognizeRequest):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")

    image_b64 = req.image_base64
    if not image_b64:
        raise HTTPException(status_code=400, detail="image_base64 is required")

    # Fetch all users from DB for comparison
    cursor = db.users.find({}, {"_id": 0, "user_id": 1, "user_name": 1, "dlib_score": 1})
    db_users = await cursor.to_list(length=1000)

    if not models_loaded():
        # Demo mode — return no recognition but still valid response
        return RecognizeResponse(
            recognized=False,
            faces_detected=0,
            threshold=THRESHOLD,
            dlib_score="[]",
            bounding_boxes=[],
        )

    try:
        img_bgr = decode_base64_image(image_b64)
        faces, face_count = extract_embedding_from_image(img_bgr)
    except Exception as e:
        print(f"[RECOGNIZE] Image decode error: {e}")
        return RecognizeResponse(
            recognized=False,
            faces_detected=0,
            threshold=THRESHOLD,
            dlib_score="[]",
            bounding_boxes=[],
        )

    if face_count == 0:
        return RecognizeResponse(
            recognized=False,
            faces_detected=0,
            threshold=THRESHOLD,
            dlib_score="[]",
            bounding_boxes=[],
        )

    # ── Match each detected face against DB ──────────────────────────────
    bounding_boxes = []
    best_overall_user = None
    best_overall_dist = float("inf")
    primary_embedding = faces[0]["embedding"] if faces else []

    for face_data in faces:
        embedding = face_data["embedding"]
        box       = face_data["box"]

        matched_user, dist = find_best_match(embedding, db_users, THRESHOLD)

        label = matched_user["user_name"] if matched_user else "Unknown"
        bounding_boxes.append({
            **box,
            "label":    label,
            "distance": round(dist, 4) if dist != float("inf") else None,
            "matched":  matched_user is not None,
        })

        if matched_user and dist < best_overall_dist:
            best_overall_dist = dist
            best_overall_user = matched_user

    recognized = best_overall_user is not None

    return RecognizeResponse(
        recognized=recognized,
        user_name=best_overall_user["user_name"] if recognized else None,
        user_id=best_overall_user["user_id"] if recognized else None,
        distance=round(best_overall_dist, 4) if recognized else None,
        threshold=THRESHOLD,
        faces_detected=face_count,
        dlib_score=json.dumps([round(v, 6) for v in primary_embedding]),
        bounding_boxes=bounding_boxes,
    )
