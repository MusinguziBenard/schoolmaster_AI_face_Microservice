# api/ping.py
from fastapi import APIRouter, Request
import time

router = APIRouter()

# Track last ping time
last_ping_time = time.time()
ping_count = 0

@router.get("/ping")
async def ping(request: Request):
    """
    Simple ping endpoint to keep the service alive.
    Returns minimal response for fast health checks.
    """
    global last_ping_time, ping_count
    
    last_ping_time = time.time()
    ping_count += 1
    
    return {
        "status": "alive",
        "timestamp": last_ping_time,
        "ping_count": ping_count
    }

@router.get("/ping/stats")
async def ping_stats():
    """
    Get ping statistics.
    """
    return {
        "last_ping": last_ping_time,
        "total_pings": ping_count,
        "uptime_seconds": time.time() - last_ping_time
    }

@router.post("/ping/keepalive")
async def keepalive():
    """
    Simple keepalive endpoint - same as GET ping but for POST requests.
    Useful for automated uptime monitoring.
    """
    global last_ping_time, ping_count
    
    last_ping_time = time.time()
    ping_count += 1
    
    return {"status": "alive", "timestamp": last_ping_time}