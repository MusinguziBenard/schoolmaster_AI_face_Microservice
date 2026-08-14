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
    
    # Server - Render will override HOST and PORT
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8000))
    
    # API Key
    API_KEY = os.getenv("API_KEY")
    
    # File paths
    UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads", "temp")

os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

if not Config.API_KEY:
    raise RuntimeError(
        "API_KEY is not set. Create a .env file with a strong, random API_KEY "
        "before starting the service."
    )