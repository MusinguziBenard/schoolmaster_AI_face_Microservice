# app.py - Gradio SDK compatible
import gradio as gr
import os
import json
import time
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58"
CONFIDENCE_THRESHOLD = 0.85

# Lazy load InsightFace
_face_app = None

def get_face_app():
    global _face_app
    if _face_app is None:
        try:
            from insightface.app import FaceAnalysis
            logger.info("Loading InsightFace model...")
            _face_app = FaceAnalysis(name='buffalo_l')
            _face_app.prepare(ctx_id=-1, det_size=(640, 640))
            logger.info("✅ Face model loaded!")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    return _face_app

# FastAPI endpoints
@app.get("/")
async def root():
    return {"service": "Face Recognition", "status": "running"}

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "model_loaded": _face_app is not None}

@app.post("/api/extract")
async def extract_embedding(image: bytes, api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        face_app = get_face_app()
        nparr = np.frombuffer(image, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"success": False, "message": "Could not decode image"}
        
        faces = face_app.get(img)
        if len(faces) == 0:
            return {"success": False, "message": "No face detected"}
        
        embedding = faces[0].embedding.tolist()
        return {"success": True, "embedding": embedding}
    except Exception as e:
        return {"success": False, "message": str(e)}

# Gradio UI (optional web interface)
def greet(name):
    return f"Hello {name}! Face Recognition API is running."

iface = gr.Interface(
    fn=greet,
    inputs=gr.Textbox(label="Your Name"),
    outputs=gr.Textbox(label="Response"),
    title="Face Recognition API",
    description="SchoolMaster Face Recognition Service"
)

# For Gradio SDK, we need to expose the FastAPI app
# and the Gradio interface