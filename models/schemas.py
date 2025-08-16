from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from enum import Enum

class DocumentType(str, Enum):
    LEGAL_CONTRACT = "legal_contract"
    POLICY_DOCUMENT = "policy_document"
    AGREEMENT = "agreement"
    TERMS_CONDITIONS = "terms_conditions"
    LEGAL_BRIEF = "legal_brief"

class ProcessingStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class ProcessingRequest(BaseModel):
    document_type: DocumentType = DocumentType.LEGAL_CONTRACT
    include_clauses: bool = True
    include_summary: bool = True
    max_clauses: int = 50
    language: str = "english"

class ProcessingResponse(BaseModel):
    job_id: str
    status: ProcessingStatus
    message: str

class ProcessingStatus(BaseModel):
    job_id: str
    status: ProcessingStatus
    progress: int  # 0-100
    message: str

class DocumentSection(BaseModel):
    title: str
    content: str
    section_type: str  # "summary", "clause", "paragraph", etc.
    order: int

class ProcessedDocument(BaseModel):
    title: str
    summary: Optional[str] = None
    sections: List[DocumentSection]
    metadata: Dict[str, Any]
    document_type: DocumentType

class RAGQuery(BaseModel):
    query: str
    document_context: str
    max_tokens: int = 2000
    temperature: float = 0.3

class RAGResponse(BaseModel):
    response: str
    sources: List[str]
    confidence: float