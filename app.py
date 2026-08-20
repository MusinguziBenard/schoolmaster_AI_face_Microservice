# app.py
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import time

from api.health import router as health_router
from api.extract import router as extract_router
from api.enroll import router as enroll_router
from api.recognize import router as recognize_router

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="SchoolMaster Face Recognition Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {time.time()-start_time:.3f}s")
    return response

@app.get("/")
async def root():
    return {
        "service": "SchoolMaster Face Recognition",
        "status": "running",
        "version": "1.0.0",
        "endpoints": ["GET /api/health", "POST /api/extract", "POST /api/enroll", "POST /api/recognize"]
    }

app.include_router(health_router, prefix="/api", tags=["Health"])
app.include_router(extract_router, prefix="/api", tags=["Extraction"])
app.include_router(enroll_router, prefix="/api", tags=["Enrollment"])
app.include_router(recognize_router, prefix="/api", tags=["Recognition"])

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "message": exc.detail})

if __name__ == "__main__":
    import uvicorn
    import os
    # Railway injects PORT dynamically - must bind to it, not a fixed port.
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
