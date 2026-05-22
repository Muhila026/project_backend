"""
FastAPI Backend — AI Face Recognition System
============================================
Entry point: uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
  POST   /api/enroll          — Register new user with face image
  GET    /api/users           — List all enrolled users
  GET    /api/users/{id}      — Get single user
  DELETE /api/users/{id}      — Delete user
  POST   /api/recognize       — Identify face in a video frame
  GET    /api/stream/logs     — SSE live system log stream
  GET    /api/health          — Health check
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from database import connect_db, close_db
from dlib_pipeline import load_models
from routes import enroll, users, recognize, stream


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────────────────
    print("=" * 60)
    print("  AI Face Recognition System — Backend Starting")
    print("=" * 60)

    await connect_db()
    loaded = load_models()
    if loaded:
        print("[STARTUP] Dlib pipeline ready.")
    else:
        print("[STARTUP] Dlib models NOT loaded — running in demo/simulation mode.")
    print("[STARTUP] Server online at http://localhost:8000")

    yield

    # ── Shutdown ─────────────────────────────────────────────────────────
    await close_db()
    print("[SHUTDOWN] Backend stopped.")


app = FastAPI(
    title="AI Face Recognition API",
    description="Dlib-powered biometric enrollment & real-time face recognition",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS — allow both frontends ────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",   # Admin Panel
        "http://localhost:3001",   # View Panel
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register routes ────────────────────────────────────────────────────────
app.include_router(enroll.router,    prefix="/api", tags=["Enrollment"])
app.include_router(users.router,     prefix="/api", tags=["Users"])
app.include_router(recognize.router, prefix="/api", tags=["Recognition"])
app.include_router(stream.router,    prefix="/api", tags=["Stream"])


@app.get("/api/health", tags=["System"])
async def health_check():
    from dlib_pipeline import models_loaded, DLIB_AVAILABLE
    from database import get_db
    db = get_db()
    return {
        "status": "online",
        "dlib_available": DLIB_AVAILABLE,
        "models_loaded": models_loaded(),
        "db_connected": db is not None,
    }
