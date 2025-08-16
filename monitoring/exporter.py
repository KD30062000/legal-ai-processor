from fastapi import FastAPI
from fastapi.responses import JSONResponse
import psutil
import os
import time

app = FastAPI()

@app.get("/metrics")
async def get_metrics():
    """Simple metrics endpoint that exposes system and application metrics"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    metrics = {
        "process_cpu_percent": process.cpu_percent(),
        "process_memory_rss_bytes": memory_info.rss,
        "process_memory_vms_bytes": memory_info.vms,
        "process_threads_count": process.num_threads(),
        "process_uptime_seconds": time.time() - process.create_time(),
        "system_cpu_percent": psutil.cpu_percent(),
        "system_memory_percent": psutil.virtual_memory().percent,
        "system_disk_usage_percent": psutil.disk_usage('/').percent,
    }
    
    return JSONResponse(content=metrics)
