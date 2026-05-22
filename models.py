"""
Pydantic models / schemas for the face recognition system.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
import uuid


class UserCreate(BaseModel):
    user_name: str
    role: Optional[str] = "Staff"
    metadata: Optional[str] = ""


class UserRecord(BaseModel):
    user_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_name: str
    role: Optional[str] = "Staff"
    metadata: Optional[str] = ""
    image_path: Optional[str] = ""       # base64 data-URL or file path
    dlib_score: Optional[str] = "[]"     # JSON-serialized 128-dim float array
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EnrollResponse(BaseModel):
    success: bool
    message: str
    user_id: Optional[str] = None
    dlib_score: Optional[str] = None
    face_detected: bool = False


class RecognizeRequest(BaseModel):
    image_base64: str          # data:image/jpeg;base64,...  or raw base64


class RecognizeResponse(BaseModel):
    recognized: bool
    user_name: Optional[str] = None
    user_id: Optional[str] = None
    distance: Optional[float] = None
    threshold: float = 0.6
    faces_detected: int = 0
    dlib_score: Optional[str] = None   # current frame's embedding (for CLI display)
    bounding_boxes: Optional[List[dict]] = None  # [{x,y,w,h,label,distance}]
