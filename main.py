import asyncio
import os
import uuid
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from contextlib import asynccontextmanager

from services.pdf_processor import PDFProcessor
from services.rag_service import RAGService
from services.document_formatter import DocumentFormatter
from services.ollama_client import OllamaClient
from models.schemas import ProcessingRequest, ProcessingResponse, ProcessingStatus

# Global services
pdf_processor = None
rag_service = None
document_formatter = None
ollama_client = None

# Store processing jobs
processing_jobs = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global pdf_processor, rag_service, document_formatter, ollama_client
    
    print("🚀 Starting RAG Legal Document Processor...")
    
    # Initialize services
    ollama_client = OllamaClient()
    await ollama_client.wait_for_ollama()
    
    pdf_processor = PDFProcessor()
    # Pass vector store path for flexible deployment
    vector_store_path = os.getenv("CHROMA_DB_PATH", "./vector_store")
    rag_service = RAGService(ollama_client, vector_store_path)
    document_formatter = DocumentFormatter()
    
    await rag_service.initialize()
    
    print("✅ All services initialized successfully!")
    yield
    
    # Shutdown
    print("🛑 Shutting down services...")
    if ollama_client:
        await ollama_client.close()

app = FastAPI(
    title="RAG Legal Document Processor",
    description="A scalable RAG application for processing messy PDFs into structured legal documents",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {
        "message": "RAG Legal Document Processor API", 
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    ollama_status = await ollama_client.check_health() if ollama_client else False
    
    return {
        "status": "healthy" if ollama_status else "degraded",
        "services": {
            "ollama": "running" if ollama_status else "down",
            "rag_service": "running" if rag_service else "not_initialized",
            "pdf_processor": "running" if pdf_processor else "not_initialized"
        }
    }

@app.post("/process-document", response_model=ProcessingResponse)
async def process_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_type: str = "legal_contract",
    include_clauses: bool = True,
    include_summary: bool = True
):
    """
    Upload and process a PDF document
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    upload_path = f"/app/uploads/{job_id}_{file.filename}"
    with open(upload_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Initialize job status
    processing_jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Document queued for processing",
        "file_path": upload_path,
        "output_path": None
    }
    
    # Start background processing
    background_tasks.add_task(
        process_document_background,
        job_id,
        upload_path,
        document_type,
        include_clauses,
        include_summary
    )
    
    return ProcessingResponse(
        job_id=job_id,
        status="queued",
        message="Document processing started"
    )

async def process_document_background(
    job_id: str,
    file_path: str,
    document_type: str,
    include_clauses: bool,
    include_summary: bool
):
    """Background task for document processing"""
    try:
        # Update status
        processing_jobs[job_id].update({
            "status": "processing",
            "progress": 10,
            "message": "Extracting text from PDF..."
        })
        
        # Extract text from PDF
        extracted_text = await pdf_processor.extract_text(file_path)
        
        processing_jobs[job_id].update({
            "progress": 30,
            "message": "Processing with RAG..."
        })
        
        # Process with RAG
        processed_content = await rag_service.process_document(
            extracted_text,
            document_type=document_type,
            include_clauses=include_clauses,
            include_summary=include_summary
        )
        
        processing_jobs[job_id].update({
            "progress": 70,
            "message": "Formatting document..."
        })
        
        # Format as legal document
        output_path = f"/app/outputs/{job_id}_formatted_document.docx"
        await document_formatter.create_legal_document(
            processed_content,
            output_path,
            document_type
        )
        
        # Complete
        processing_jobs[job_id].update({
            "status": "completed",
            "progress": 100,
            "message": "Document processing completed successfully",
            "output_path": output_path
        })
        
    except Exception as e:
        processing_jobs[job_id].update({
            "status": "failed",
            "progress": 0,
            "message": f"Processing failed: {str(e)}"
        })

@app.get("/job/{job_id}", response_model=ProcessingStatus)
async def get_job_status(job_id: str):
    """Get the status of a processing job"""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    return ProcessingStatus(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        message=job["message"]
    )

@app.get("/download/{job_id}")
async def download_result(job_id: str):
    """Download the processed document"""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    output_path = job["output_path"]
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(
        output_path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"legal_document_{job_id}.docx"
    )

@app.get("/jobs")
async def list_jobs():
    """List all processing jobs"""
    return {
        "jobs": [
            {
                "job_id": job_id,
                "status": job["status"],
                "progress": job["progress"],
                "message": job["message"]
            }
            for job_id, job in processing_jobs.items()
        ]
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )