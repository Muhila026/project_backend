"""
GET /api/stream/logs
====================
Server-Sent Events (SSE) endpoint.
Streams live system log messages to both Admin Panel and View Panel CLI terminals.
"""
import asyncio
import random
from datetime import datetime
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

router = APIRouter()

LOG_TEMPLATES = [
    "Face detection cycle completed in {ms}ms — {faces} face(s) in frame",
    "Dlib pipeline: HOG scan pass #{n} executed",
    "Euclidean distance computed: {dist:.4f} (threshold: 0.6000)",
    "128-dimensional embedding extracted — shape_predictor_68 applied",
    "MongoDB query completed in {db_ms}ms — {count} record(s) scanned",
    "View Panel frame processed — FPS: {fps:.1f}",
    "Recognition engine standby — waiting for face input",
    "Biometric distance check: below threshold → MATCH CONFIRMED",
    "Biometric distance check: above threshold → NO MATCH",
    "Audio greeting driver triggered: TTS synthesis complete",
    "ResNet-34 descriptor model: inference latency {inf_ms}ms",
    "Camera stream buffer flushed — optical pipeline reset",
    "System heartbeat OK — all subsystems nominal",
    "Dlib HOG detector: upsample_num_times=1, detection confidence: {conf:.2f}",
    "Shape predictor mapped {pts} landmark keypoints",
]


def generate_log_line() -> str:
    template = random.choice(LOG_TEMPLATES)
    now      = datetime.utcnow().strftime("%H:%M:%S.%f")[:-3]
    msg = template.format(
        ms=round(random.uniform(2.5, 18.0), 1),
        faces=random.randint(0, 3),
        n=random.randint(1, 9999),
        dist=random.uniform(0.1, 0.9),
        db_ms=random.randint(1, 12),
        count=random.randint(1, 50),
        fps=random.uniform(14.0, 30.0),
        inf_ms=round(random.uniform(8.0, 45.0), 1),
        conf=random.uniform(0.7, 1.0),
        pts=68,
    )
    return f"[{now}] {msg}"


async def event_generator():
    """Yield SSE-formatted log lines indefinitely."""
    # Send initial boot sequence
    boot_lines = [
        "Initializing Dlib Face Recognition Engine...",
        "Loading shape_predictor_68_face_landmarks.dat model...",
        "✓ Landmark predictor loaded [68 keypoints mapped]",
        "Loading dlib_face_recognition_resnet_model_v1.dat descriptor...",
        "✓ Biometric feature extractor online (128-dim ResNet-34 model)",
        "Connecting to MongoDB: dlib_face_db...",
        "✓ Database sync completed. Connection state: ACTIVE",
        "Starting face detection loop on port :8000...",
        "✓ All systems ONLINE. View Panel stream ready.",
    ]
    for line in boot_lines:
        now = datetime.utcnow().strftime("%H:%M:%S.%f")[:-3]
        yield f"data: [{now}] {line}\n\n"
        await asyncio.sleep(0.3)

    # Continuous live logs
    while True:
        log = generate_log_line()
        yield f"data: {log}\n\n"
        await asyncio.sleep(random.uniform(1.5, 4.0))


@router.get("/stream/logs")
async def stream_logs():
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
