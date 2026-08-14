# app.py - Vercel Compatible
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import os
import json
import math
import time
from pydantic import BaseModel
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("API_KEY", "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58")
MODEL_NAME = os.getenv("MODEL_NAME", "buffalo_s")
DETECTION_SIZE = int(os.getenv("DETECTION_SIZE", "320"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
EMBEDDINGS_FILE = "/tmp/embeddings.json"

class EmbeddingData(BaseModel):
    student_id: int
    student_name: str
    embedding: List[float]

_face_app = None

def get_face_app():
    global _face_app
    if _face_app is None:
        try:
            from insightface.app import FaceAnalysis
            logger.info(f"Loading face model: {MODEL_NAME}")
            _face_app = FaceAnalysis(name=MODEL_NAME)
            _face_app.prepare(ctx_id=-1, det_size=(DETECTION_SIZE, DETECTION_SIZE))
            logger.info("Face model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load face model: {e}")
            raise
    return _face_app

@app.get("/")
async def root():
    return {
        "service": "Face Recognition API",
        "status": "running",
        "version": "1.0.0",
        "model": MODEL_NAME
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": _face_app is not None,
        "model_name": MODEL_NAME
    }

@app.post("/api/enroll")
async def enroll(data: EmbeddingData, api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    embeddings = []
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, 'r') as f:
            embeddings = json.load(f)
    
    embeddings = [e for e in embeddings if e['student_id'] != data.student_id]
    embeddings.append(data.dict())
    
    with open(EMBEDDINGS_FILE, 'w') as f:
        json.dump(embeddings, f)
    
    return {"success": True, "message": f"Enrolled {data.student_name}"}

@app.post("/api/recognize")
async def recognize(request: dict):
    embeddings_data = request.get('embeddings', [])
    query_embedding = request.get('query_embedding', [])
    
    if not embeddings_data or not query_embedding:
        return {"success": False, "message": "Missing embeddings data"}
    
    def cosine_similarity(a, b):
        dot = sum(x*y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x*x for x in a))
        norm_b = math.sqrt(sum(y*y for y in b))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0
    
    best_match = None
    best_score = -1
    
    for emb in embeddings_data:
        score = cosine_similarity(query_embedding, emb['embedding'])
        if score > best_score:
            best_score = score
            best_match = emb
    
    if best_match and best_score >= CONFIDENCE_THRESHOLD:
        return {
            "success": True,
            "student_id": best_match['student_id'],
            "student_name": best_match['student_name'],
            "confidence": best_score
        }
    
    return {"success": False, "message": f"No match found (best: {best_score:.2f})"}

@app.get("/api/list_embeddings")
async def list_embeddings(api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, 'r') as f:
            return json.load(f)
    return []

@app.get("/api/ping")
async def ping():
    return {"status": "alive", "timestamp": time.time()}