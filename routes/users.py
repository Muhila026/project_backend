"""
GET  /api/users          — Fetch all enrolled users
GET  /api/users/{user_id} — Get single user
DELETE /api/users/{user_id} — Remove user record
"""
from fastapi import APIRouter, HTTPException
from database import get_db

router = APIRouter()


def _sanitize(doc: dict) -> dict:
    """Remove MongoDB _id and return clean dict."""
    doc.pop("_id", None)
    return doc


@router.get("/users")
async def get_users():
    db = get_db()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")

    cursor = db.users.find({}, {"_id": 0}).sort("created_at", -1)
    users  = await cursor.to_list(length=1000)
    return {"users": users, "count": len(users)}


@router.get("/users/{user_id}")
async def get_user(user_id: str):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")

    user = await db.users.find_one({"user_id": user_id}, {"_id": 0})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.delete("/users/{user_id}")
async def delete_user(user_id: str):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")

    result = await db.users.delete_one({"user_id": user_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="User not found")

    return {"success": True, "message": f"User {user_id} deleted."}
