"""
MongoDB async connection using motor.
Database: dlib_face_db
Collection: users
"""
import os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "dlib_face_db")

client: AsyncIOMotorClient = None
db = None


async def connect_db():
    global client, db
    client = AsyncIOMotorClient(MONGO_URI)
    db = client[DB_NAME]
    # Create index on user_id for fast lookups
    await db.users.create_index("user_id", unique=True)
    print(f"[DB] Connected to MongoDB: {MONGO_URI} / {DB_NAME}")


async def close_db():
    global client
    if client:
        client.close()
        print("[DB] MongoDB connection closed.")


def get_db():
    return db
