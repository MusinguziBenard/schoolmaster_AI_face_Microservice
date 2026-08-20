# config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Model settings
    MODEL_NAME = os.getenv("MODEL_NAME", "buffalo_l")
    DETECTION_SIZE = (640, 640)
    CTX_ID = int(os.getenv("CTX_ID", "-1"))
    
    # Recognition settings
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
    
    # Server - Hugging Face uses port 7860
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 7860))
    
    # API Key
    API_KEY = os.getenv("API_KEY", "dfdfZrvRjrAGx-27fxp0P0aqS9W5Bb-mT9DFDq_FR58")
    
    # File paths
    UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads", "temp")

os.makedirs(Config.UPLOAD_DIR, exist_ok=True)