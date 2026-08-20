import streamlit as st
import os
import json
import time
import numpy as np
import logging
from PIL import Image
from threading import Thread

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# LOAD CONFIG FROM SECRETS
# ============================================
API_KEY = st.secrets.get("API_KEY", "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58")
CONFIDENCE_THRESHOLD = float(st.secrets.get("CONFIDENCE_THRESHOLD", 0.85))
MODEL_NAME = st.secrets.get("MODEL_NAME", "buffalo_s")

# ============================================
# LOAD MODEL (CACHED - ONCE PER SESSION)
# ============================================
@st.cache_resource
def load_model():
    try:
        from insightface.app import FaceAnalysis
        logger.info(f"Loading InsightFace {MODEL_NAME} model...")
        face_app = FaceAnalysis(name=MODEL_NAME)
        face_app.prepare(ctx_id=int(st.secrets.get("CTX_ID", -1)), det_size=(320, 320))
        logger.info("Model loaded successfully!")
        return face_app
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None

# ============================================
# FASTAPI APP
# ============================================
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
async def health():
    face_app = load_model()
    return {"status": "healthy", "model_loaded": face_app is not None}

@app.get("/api/ping")
async def ping():
    return {"status": "alive", "timestamp": time.time()}

@app.post("/api/extract")
async def extract(image: bytes, api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        # Import cv2 HERE to avoid startup errors
        import cv2
        face_app = load_model()
        if face_app is None:
            return {"success": False, "message": "Model not loaded"}
        
        nparr = np.frombuffer(image, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "message": "Could not decode image"}
        
        faces = face_app.get(img)
        if len(faces) == 0:
            return {"success": False, "message": "No face detected"}
        
        return {
            "success": True,
            "embedding": faces[0].embedding.tolist(),
            "detection_score": float(faces[0].det_score)
        }
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.post("/api/enroll")
async def enroll(data: dict, api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        file_path = "/tmp/embeddings.json"
        embeddings = []
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                embeddings = json.load(f)
        
        embeddings = [e for e in embeddings if e.get('student_id') != data.get('student_id')]
        embeddings.append(data)
        
        with open(file_path, 'w') as f:
            json.dump(embeddings, f)
        
        return {"success": True, "message": f"Student {data.get('student_name')} enrolled"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.post("/api/recognize")
async def recognize(request: dict):
    try:
        embeddings_data = request.get('embeddings', [])
        query_embedding = request.get('query_embedding', [])
        
        if not embeddings_data or not query_embedding:
            return {"success": False, "message": "Missing data"}

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            return dot / (na * nb) if na and nb else 0

        best = None
        best_score = -1
        
        for e in embeddings_data:
            score = cosine(query_embedding, e.get('embedding', []))
            if score > best_score:
                best_score = score
                best = e

        if best and best_score >= CONFIDENCE_THRESHOLD:
            return {
                "success": True,
                "student_id": best.get('student_id'),
                "student_name": best.get('student_name'),
                "confidence": best_score
            }
        
        return {"success": False, "message": "No match found"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.get("/api/list")
async def list_emb(api_key: str):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        file_path = "/tmp/embeddings.json"
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return json.load(f)
        return []
    except Exception as e:
        return {"error": str(e)}

# ============================================
# RUN FASTAPI IN BACKGROUND
# ============================================
def run_fastapi():
    port = int(st.secrets.get("PORT", 8000))
    host = st.secrets.get("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port, log_level="error")

if 'fastapi_started' not in st.session_state:
    thread = Thread(target=run_fastapi, daemon=True)
    thread.start()
    st.session_state['fastapi_started'] = True

# ============================================
# STREAMLIT UI
# ============================================
st.set_page_config(page_title="Face Recognition API", page_icon="🧠", layout="wide")

st.title("🧠 Face Recognition API")
st.markdown(f"### Powered by InsightFace ({MODEL_NAME})")

with st.sidebar:
    st.header("📋 API Info")
    st.markdown(f"**Model:** {MODEL_NAME}")
    st.markdown(f"**Threshold:** {CONFIDENCE_THRESHOLD}")
    st.markdown("**Status:** ✅ Running")
    st.divider()
    st.header("📚 Endpoints")
    st.markdown("""
    | Endpoint | Method |
    |----------|--------|
    | `/api/health` | GET |
    | `/api/ping` | GET |
    | `/api/extract` | POST |
    | `/api/enroll` | POST |
    | `/api/recognize` | POST |
    | `/api/list` | GET |
    """)

with st.spinner("Loading model..."):
    face_app = load_model()

if face_app is None:
    st.error("❌ Failed to load model")
    st.info("💡 Try refreshing the page")
    st.stop()

st.success("✅ Model loaded!")

# ============================================
# UI FEATURES
# ============================================
st.subheader("🔍 Extract Face Embedding")
uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    col1, col2 = st.columns(2)
    with col1:
        st.image(uploaded_file, width=300)
    with col2:
        if st.button("Extract Embedding"):
            try:
                import cv2
                img = np.array(Image.open(uploaded_file))
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                faces = face_app.get(img)
                if len(faces) == 0:
                    st.error("No face detected")
                else:
                    embedding = faces[0].embedding.tolist()
                    st.success(f"Face detected! Confidence: {faces[0].det_score:.2f}")
                    st.info(f"Embedding length: {len(embedding)}")
                    st.session_state['current_embedding'] = embedding
            except Exception as e:
                st.error(f"Error: {str(e)}")

st.divider()
st.subheader("📚 Enroll Student")

col3, col4 = st.columns(2)

with col3:
    student_id = st.number_input("Student ID", min_value=1, step=1)
    student_name = st.text_input("Student Name")
    
    if st.button("Enroll Student"):
        if 'current_embedding' not in st.session_state:
            st.error("Extract a face first")
        else:
            file_path = "/tmp/embeddings.json"
            embeddings = []
            if os.path.exists(file_path):
                with open(file_path, 'r') as f:
                    embeddings = json.load(f)
            embeddings = [e for e in embeddings if e.get('student_id') != student_id]
            embeddings.append({
                "student_id": int(student_id),
                "student_name": student_name,
                "embedding": st.session_state['current_embedding']
            })
            with open(file_path, 'w') as f:
                json.dump(embeddings, f)
            st.success(f"Student {student_name} enrolled!")

with col4:
    st.markdown("#### Enrolled Students")
    file_path = "/tmp/embeddings.json"
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            enrolled = json.load(f)
        for e in enrolled:
            st.write(f"• {e.get('student_name')} (ID: {e.get('student_id')})")

st.divider()
st.subheader("🎯 Recognize Face")

recognize_file = st.file_uploader("Upload face to recognize", type=["jpg", "jpeg", "png"], key="recognize")

if recognize_file:
    col5, col6 = st.columns(2)
    with col5:
        st.image(recognize_file, width=300)
    with col6:
        if st.button("Recognize"):
            try:
                import cv2
                img = np.array(Image.open(recognize_file))
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                faces = face_app.get(img)
                if len(faces) == 0:
                    st.error("No face detected")
                else:
                    query = faces[0].embedding.tolist()
                    file_path = "/tmp/embeddings.json"
                    if not os.path.exists(file_path):
                        st.error("No students enrolled")
                    else:
                        with open(file_path, 'r') as f:
                            data = json.load(f)
                        def cosine(a, b):
                            dot = sum(x*y for x,y in zip(a,b))
                            na = np.linalg.norm(a)
                            nb = np.linalg.norm(b)
                            return dot/(na*nb) if na and nb else 0
                        best, best_score = None, -1
                        for e in data:
                            score = cosine(query, e.get('embedding', []))
                            if score > best_score:
                                best_score = score
                                best = e
                        if best and best_score >= CONFIDENCE_THRESHOLD:
                            st.success(f"Match! {best.get('student_name')}")
                            st.info(f"Confidence: {best_score:.2%}")
                        else:
                            st.error(f"No match (best: {best_score:.2%})")
            except Exception as e:
                st.error(f"Error: {str(e)}")

st.caption(" Powered by Streamlit Cloud")