# api/health.py
from fastapi import APIRouter
from services.face_service import get_face_service

router = APIRouter()
face_service = get_face_service()

@router.get("/health")
async def health_check():
    healthy, message = face_service.health_check()
    return {
        "status": "healthy" if healthy else "unhealthy",
        "message": message,
        "version": "1.0.0"
    }