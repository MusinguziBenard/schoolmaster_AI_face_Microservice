# services/face_service.py
import cv2
import numpy as np
import logging
from config import Config

logger = logging.getLogger(__name__)

class FaceService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FaceService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._initialize()
    
    def _initialize(self):
        try:
            from insightface.app import FaceAnalysis
            logger.info(f"Loading InsightFace model: {Config.MODEL_NAME}")
            self.app = FaceAnalysis(name=Config.MODEL_NAME)
            self.app.prepare(ctx_id=Config.CTX_ID, det_size=Config.DETECTION_SIZE)
            self.ready = True
            logger.info("Face model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load face model: {e}")
            self.ready = False
            raise
    
    def health_check(self):
        if self.ready:
            return True, "Face model is ready"
        return False, "Face model not loaded"
    
    def extract_face(self, image_bytes):
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return None, "Could not decode image"
            
            faces = self.app.get(img)
            
            if len(faces) == 0:
                return None, "No face detected"
            
            face = faces[0]
            embedding = face.embedding.tolist()
            
            return {
                'embedding': embedding,
                'detection_score': float(face.det_score)
            }, None
            
        except Exception as e:
            logger.error(f"Face extraction error: {e}")
            return None, str(e)
    
    def compare_faces(self, query_embedding, stored_embeddings):
        try:
            query = np.array(query_embedding)
            best_match = None
            best_score = -1
            
            for emb in stored_embeddings:
                if 'embedding' not in emb:
                    continue
                
                stored = np.array(emb['embedding'])
                norm_query = query / (np.linalg.norm(query) + 1e-8)
                norm_stored = stored / (np.linalg.norm(stored) + 1e-8)
                score = np.dot(norm_query, norm_stored)
                
                if score > best_score:
                    best_score = score
                    best_match = emb
            
            return best_match, best_score
            
        except Exception as e:
            logger.error(f"Face comparison error: {e}")
            return None, 0

_face_service_instance = None

def get_face_service():
    global _face_service_instance
    if _face_service_instance is None:
        _face_service_instance = FaceService()
    return _face_service_instance