# app.py
import os
import json
import time
import numpy as np
import cv2
import logging
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Face Recognition API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Read from environment variables (your .env)
API_KEY = os.getenv("API_KEY", "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58")
MODEL_NAME = os.getenv("MODEL_NAME", "buffalo_l")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
CTX_ID = int(os.getenv("CTX_ID", "-1"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

logger.info(f"API_KEY set: {API_KEY[:20]}...")
logger.info(f"MODEL_NAME: {MODEL_NAME}")
logger.info(f"CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
logger.info(f"CTX_ID: {CTX_ID}")

_face_app = None

def get_face_app():
    global _face_app
    if _face_app is None:
        try:
            from insightface.app import FaceAnalysis
            logger.info(f"Loading InsightFace model: {MODEL_NAME}...")
            _face_app = FaceAnalysis(name=MODEL_NAME)
            _face_app.prepare(ctx_id=CTX_ID, det_size=(640, 640))
            logger.info("Face model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            _face_app = None
            raise
    return _face_app

class EmbeddingData(BaseModel):
    student_id: int
    student_name: str
    embedding: List[float]

class RecognizeRequest(BaseModel):
    embeddings: List[EmbeddingData]
    query_embedding: List[float]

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
    try:
        face_app = get_face_app()
        return {
            "status": "healthy",
            "model_loaded": face_app is not None,
            "model_name": MODEL_NAME
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }

@app.get("/api/ping")
async def ping():
    return {"status": "alive", "timestamp": time.time()}

@app.post("/api/extract")
async def extract_embedding(image: UploadFile = File(...), api_key: str = Form(...)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        face_app = get_face_app()
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": "Could not decode image"}
            )
        
        faces = face_app.get(img)
        if len(faces) == 0:
            return JSONResponse(
                status_code=404,
                content={"success": False, "message": "No face detected in the image"}
            )
        
        embedding = faces[0].embedding.tolist()
        
        return {
            "success": True,
            "embedding": embedding,
            "face_count": len(faces),
            "detection_score": float(faces[0].det_score)
        }
        
    except Exception as e:
        logger.error(f"Error extracting embedding: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": str(e)}
        )

@app.post("/api/enroll")
async def enroll(data: EmbeddingData, api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    embeddings_file = "/tmp/embeddings.json"
    embeddings = []
    
    if os.path.exists(embeddings_file):
        with open(embeddings_file, 'r') as f:
            embeddings = json.load(f)
    
    embeddings = [e for e in embeddings if e.get('student_id') != data.student_id]
    embeddings.append(data.dict())
    
    with open(embeddings_file, 'w') as f:
        json.dump(embeddings, f)
    
    return {
        "success": True,
        "message": f"Student {data.student_name} enrolled successfully",
        "student_id": data.student_id
    }

@app.post("/api/recognize")
async def recognize(request: RecognizeRequest):
    try:
        embeddings_data = [e.dict() for e in request.embeddings]
        query_embedding = request.query_embedding
        
        if not embeddings_data or not query_embedding:
            return {"success": False, "message": "Missing embeddings data"}
        
        def cosine_similarity(a, b):
            dot = sum(x*y for x, y in zip(a, b))
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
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
        
        return {
            "success": False,
            "message": f"No match found (best: {best_score:.2f})"
        }
        
    except Exception as e:
        logger.error(f"Recognition error: {e}")
        return {"success": False, "message": str(e)}

@app.get("/api/list")
async def list_embeddings(api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    embeddings_file = "/tmp/embeddings.json"
    if os.path.exists(embeddings_file):
        with open(embeddings_file, 'r') as f:
            return json.load(f)
    return []

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host=HOST, port=port)