import streamlit as st
import os
import json
import time
import numpy as np
import cv2
import logging
from PIL import Image
import io
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from threading import Thread

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# LOAD MODEL (CACHED - ONCE PER SESSION)
# ============================================
@st.cache_resource
def load_model():
    """Load InsightFace model once and cache it."""
    try:
        from insightface.app import FaceAnalysis
        logger.info("Loading InsightFace buffalo_l model...")
        face_app = FaceAnalysis(name='buffalo_s')
        face_app.prepare(ctx_id=-1, det_size=(320, 320))
        logger.info("Face model loaded successfully!")
        return face_app
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None

# ============================================
# API KEY
# ============================================
API_KEY = "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58"
CONFIDENCE_THRESHOLD = 0.85

# ============================================
# FASTAPI APP (REST API)
# ============================================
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
    
    face_app = load_model()
    if face_app is None:
        return {"success": False, "message": "Model not loaded"}
    
    try:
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
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="error")

# Start FastAPI in a background thread
if 'fastapi_started' not in st.session_state:
    thread = Thread(target=run_fastapi, daemon=True)
    thread.start()
    st.session_state['fastapi_started'] = True

# ============================================
# STREAMLIT UI
# ============================================
st.set_page_config(
    page_title="Face Recognition API",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Face Recognition API")
st.markdown("### Powered by InsightFace buffalo_l")

# Sidebar for API info
with st.sidebar:
    st.header("📋 API Info")
    st.markdown(f"""
    **API Key:** `{API_KEY}`
    
    **Model:** buffalo_l
    
    **Status:** ✅ Running
    """)
    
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
    
    st.divider()
    st.caption("🌐 API running on port 8000")

# Load model
with st.spinner("Loading face recognition model..."):
    face_app = load_model()

if face_app is None:
    st.error("❌ Failed to load model. Please check the logs.")
    st.info("💡 Try switching to a smaller model like 'buffalo_s' or 'antelope'")
    st.stop()

st.success("✅ Model loaded successfully!")

# ============================================
# FEATURE: Extract Embedding
# ============================================
st.subheader("🔍 Extract Face Embedding")

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"],
        key="extract_upload"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=300)

with col2:
    if uploaded_file is not None and st.button("🔄 Extract Embedding", type="primary"):
        try:
            img = np.array(Image.open(uploaded_file))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            faces = face_app.get(img)
            
            if len(faces) == 0:
                st.error("❌ No face detected in the image")
            else:
                embedding = faces[0].embedding.tolist()
                st.success(f"✅ Face detected! Confidence: {faces[0].det_score:.2f}")
                st.info(f"📊 Embedding length: {len(embedding)}")
                
                st.text_area(
                    "Embedding preview (first 10 values)",
                    str(embedding[:10]),
                    height=100
                )
                
                st.session_state['current_embedding'] = embedding
                st.session_state['current_image'] = uploaded_file.name
                
        except Exception as e:
            st.error(f"Error: {str(e)}")

# ============================================
# FEATURE: Enroll Student
# ============================================
st.divider()
st.subheader("📚 Enroll Student")

col3, col4 = st.columns(2)

with col3:
    student_id = st.number_input("Student ID", min_value=1, step=1, key="enroll_id")
    student_name = st.text_input("Student Name", key="enroll_name")
    
    enroll_embedding = st.text_area(
        "Paste Embedding (from extraction above)",
        height=100,
        key="enroll_embedding"
    )
    
    if st.button("📚 Enroll Student", type="primary"):
        try:
            embedding_data = json.loads(enroll_embedding) if enroll_embedding else []
            
            if not embedding_data and 'current_embedding' in st.session_state:
                embedding_data = st.session_state['current_embedding']
            
            if not embedding_data:
                st.error("❌ No embedding provided. Extract a face first.")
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
                    "embedding": embedding_data
                })
                
                with open(file_path, 'w') as f:
                    json.dump(embeddings, f)
                
                st.success(f"✅ Student {student_name} enrolled successfully!")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")

with col4:
    st.markdown("#### 📋 Currently Enrolled Students")
    file_path = "/tmp/embeddings.json"
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            enrolled = json.load(f)
        if enrolled:
            for e in enrolled:
                st.write(f"• {e.get('student_name')} (ID: {e.get('student_id')})")
        else:
            st.info("No students enrolled yet")
    else:
        st.info("No students enrolled yet")

# ============================================
# FEATURE: Recognize Face
# ============================================
st.divider()
st.subheader("🎯 Recognize Face")

col5, col6 = st.columns(2)

with col5:
    recognize_file = st.file_uploader(
        "Upload a face to recognize",
        type=["jpg", "jpeg", "png"],
        key="recognize_upload"
    )
    
    if recognize_file is not None:
        img = Image.open(recognize_file)
        st.image(img, caption="Face to recognize", width=300)

with col6:
    if recognize_file is not None and st.button("🎯 Recognize", type="primary"):
        try:
            img = np.array(Image.open(recognize_file))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            faces = face_app.get(img)
            
            if len(faces) == 0:
                st.error("❌ No face detected in the image")
            else:
                query_embedding = faces[0].embedding.tolist()
                
                file_path = "/tmp/embeddings.json"
                if not os.path.exists(file_path):
                    st.error("❌ No students enrolled yet")
                else:
                    with open(file_path, 'r') as f:
                        embeddings_data = json.load(f)
                    
                    if not embeddings_data:
                        st.error("❌ No students enrolled yet")
                    else:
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
                            st.success(f"✅ Match found!")
                            st.info(f"**Student:** {best.get('student_name')}")
                            st.info(f"**ID:** {best.get('student_id')}")
                            st.info(f"**Confidence:** {best_score:.2%}")
                        else:
                            st.error(f"❌ No match found (best: {best_score:.2%})")
                            
        except Exception as e:
            st.error(f"Error: {str(e)}")

st.caption("Powered by Streamlit Community Cloud | Face Recognition API v1.0")