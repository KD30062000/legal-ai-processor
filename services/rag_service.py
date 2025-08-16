import asyncio
import logging
import os
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
import re
import json
from models.schemas import ProcessedDocument, DocumentSection, DocumentType

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self, ollama_client, vector_store_path: str = None):
        self.ollama_client = ollama_client
        self.chroma_client = None
        self.collection = None
        self.embedding_model = "nomic-embed-text"
        self.llm_model = "llama3.2:3b"
        # Use flexible path that works in both containerized and local environments
        self.vector_store_path = vector_store_path or os.getenv("CHROMA_DB_PATH", "./vector_store")
        
    async def initialize(self):
        """Initialize the RAG service with vector database"""
        try:
            # Initialize ChromaDB
            self.chroma_client = chromadb.PersistentClient(
                path=self.vector_store_path,
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Get or create collection
            self.collection = self.chroma_client.get_or_create_collection(
                name="legal_documents",
                metadata={"description": "Legal document embeddings"}
            )
            
            # Ensure embedding model is available
            models = await self.ollama_client.list_models()
            if self.embedding_model not in models:
                logger.info(f"Pulling embedding model: {self.embedding_model}")
                await self.ollama_client.pull_model(self.embedding_model)
            
            # Ensure LLM model is available
            if self.llm_model not in models:
                logger.info(f"Pulling LLM model: {self.llm_model}")
                await self.ollama_client.pull_model(self.llm_model)
            
            logger.info("✅ RAG service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            raise
    
    async def process_document(
        self,
        text: str,
        document_type: str = "legal_contract",
        include_clauses: bool = True,
        include_summary: bool = True
    ) -> ProcessedDocument:
        """Process a document using RAG pipeline"""
        
        logger.info(f"🔍 Processing document of type: {document_type}")
        
        # Split text into chunks for better processing
        chunks = self._split_text(text)
        
        # Store chunks in vector database
        await self._store_chunks(chunks)
        
        # Generate document summary
        summary = None
        if include_summary:
            summary = await self._generate_summary(text, document_type)
        
        # Extract and structure clauses
        sections = []
        if include_clauses:
            sections = await self._extract_clauses(text, document_type)
        else:
            # Create general sections
            sections = await self._create_general_sections(text, document_type)
        
        # Create processed document
        processed_doc = ProcessedDocument(
            title=await self._generate_title(text, document_type),
            summary=summary,
            sections=sections,
            metadata={
                "document_type": document_type,
                "total_chunks": len(chunks),
                "processing_method": "rag_with_local_llm"
            },
            document_type=DocumentType(document_type)
        )
        
        logger.info(f"✅ Document processed: {len(sections)} sections created")
        return processed_doc
    
    def _split_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks for better context preservation"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundaries
            if end < len(text):
                # Look for sentence endings near the chunk boundary
                for i in range(min(100, len(text) - end)):
                    if text[end + i] in '.!?':
                        end = end + i + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap
            
            if start >= len(text):
                break
        
        return chunks
    
    async def _store_chunks(self, chunks: List[str]) -> None:
        """Store text chunks in vector database with embeddings"""
        try:
            for i, chunk in enumerate(chunks):
                # Generate embedding
                embedding = await self.ollama_client.generate_embeddings(
                    self.embedding_model,
                    chunk
                )
                
                if embedding:
                    # Store in ChromaDB
                    self.collection.add(
                        documents=[chunk],
                        embeddings=[embedding],
                        ids=[f"chunk_{i}"],
                        metadatas=[{"chunk_index": i, "length": len(chunk)}]
                    )
            
            logger.info(f"📚 Stored {len(chunks)} chunks in vector database")
            
        except Exception as e:
            logger.error(f"Error storing chunks: {e}")
            raise
    
    async def _generate_summary(self, text: str, document_type: str) -> str:
        """Generate a comprehensive summary of the document"""
        
        summary_prompt = f"""
You are a legal document analyst. Please provide a comprehensive summary of the following {document_type}.

The summary should include:
# 1. Main purpose and scope of the document
# 2. Key parties involved (if applicable)
# 3. Major terms and conditions
# 4. Important dates, deadlines, or durations
# 5. Financial terms or obligations (if any)
# 6. Key rights and responsibilities

1. should contain all the details that are present in the document.
2. split in to bullet points and give all the details.
3.do not miss any section or details, include everything but structure it or format it properly.

Document text:
{text[:4000]}...

Please provide a clear, professional summary in paragraph form:
"""
        
        system_prompt = "You are an expert legal document analyst specializing in creating clear, comprehensive summaries of legal documents."
        
        summary = await self.ollama_client.generate_text(
            model=self.llm_model,
            prompt=summary_prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=800
        )
        
        return summary.strip() if summary else "Summary could not be generated."
    
    async def _extract_clauses(self, text: str, document_type: str) -> List[DocumentSection]:
        """Extract and structure clauses from the document"""
        
        clause_extraction_prompt = f"""
You are a legal document analyst. Please extract and structure the key clauses from this {document_type}.

For each clause, provide:
1. A clear, descriptive title
2. The main content/requirements
3. Any sub-clauses or conditions

Format your response as a JSON array of clauses, where each clause has:
- "title": string
- "content": string  
- "section_type": "clause"
- "order": number

Document text:
{text[:6000]}...

Return only the JSON array, no additional text:
"""

        system_prompt = "You are an expert legal document analyst. Extract clauses and format them as structured JSON. Be precise and comprehensive."
        
        response = await self.ollama_client.generate_text(
            model=self.llm_model,
            prompt=clause_extraction_prompt,
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=3000
        )
        
        # Parse JSON response
        try:
            clauses_data = json.loads(response)
            sections = []
            
            for i, clause_data in enumerate(clauses_data):
                section = DocumentSection(
                    title=clause_data.get("title", f"Clause {i+1}"),
                    content=clause_data.get("content", ""),
                    section_type="clause",
                    order=clause_data.get("order", i+1)
                )
                sections.append(section)
            
            return sections
            
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response, falling back to text parsing")
            return await self._fallback_clause_extraction(response)
    
    async def _fallback_clause_extraction(self, response: str) -> List[DocumentSection]:
        """Fallback method to extract clauses from text response"""
        sections = []
        
        # Simple pattern matching for clause-like structures
        patterns = [
            r'(?:Clause|Section|Article)\s+(\d+(?:\.\d+)*)[:\.]?\s*([^\n]+)',
            r'(\d+(?:\.\d+)+)\s*([^\n]+)',
            r'^([A-Z][^.!?]*[:.])(.+?)(?=\n\n|\n[A-Z]|\Z)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, response, re.MULTILINE | re.DOTALL)
            if matches:
                for i, match in enumerate(matches):
                    if len(match) >= 2:
                        title = match[0].strip()
                        content = match[1].strip()
                        
                        section = DocumentSection(
                            title=title,
                            content=content,
                            section_type="clause",
                            order=i+1
                        )
                        sections.append(section)
                break
        
        if not sections:
            # Create a single section with the entire response
            sections.append(DocumentSection(
                title="Document Content",
                content=response,
                section_type="general",
                order=1
            ))
        
        return sections
    
    async def _create_general_sections(self, text: str, document_type: str) -> List[DocumentSection]:
        """Create general sections when clause extraction is not needed"""
        
        structuring_prompt = f"""
You are a legal document analyst. Please structure this {document_type} into logical sections.

Create sections with clear titles and organize the content logically. Each section should have:
- A descriptive title
- The relevant content from the document
- Proper organization and flow

Format as JSON array with:
- "title": string
- "content": string
- "section_type": "section" 
- "order": number

Document text:
{text[:6000]}...

Return only the JSON array:
"""
        
        system_prompt = "You are an expert document structuring specialist. Create well-organized sections from legal documents."
        
        response = await self.ollama_client.generate_text(
            model=self.llm_model,
            prompt=structuring_prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=2500
        )
        
        try:
            sections_data = json.loads(response)
            sections = []
            
            for section_data in sections_data:
                section = DocumentSection(
                    title=section_data.get("title", "Untitled Section"),
                    content=section_data.get("content", ""),
                    section_type="section",
                    order=section_data.get("order", len(sections) + 1)
                )
                sections.append(section)
            
            return sections
            
        except json.JSONDecodeError:
            logger.warning("Failed to parse sections, creating default structure")
            return [DocumentSection(
                title="Document Content",
                content=text,
                section_type="general",
                order=1
            )]
    
    async def _generate_title(self, text: str, document_type: str) -> str:
        """Generate an appropriate title for the document"""
        
        title_prompt = f"""
Based on the content of this {document_type}, generate a clear, professional title that accurately represents the document's purpose and scope.

Document excerpt:
{text[:1500]}...

Provide only the title, no additional text:
"""
        
        system_prompt = "You are an expert at creating professional document titles. Generate clear, concise titles that accurately represent the document content."
        
        title = await self.ollama_client.generate_text(
            model=self.llm_model,
            prompt=title_prompt,
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=100
        )
        
        # Clean and validate title
        title = title.strip().strip('"').strip("'")
        if len(title) > 100:
            title = title[:97] + "..."
        
        return title if title else f"Legal {document_type.replace('_', ' ').title()}"
    
    async def query_document(self, query: str, top_k: int = 5) -> Tuple[str, List[str]]:
        """Query the stored document using RAG"""
        try:
            # Generate query embedding
            query_embedding = await self.ollama_client.generate_embeddings(
                self.embedding_model,
                query
            )
            
            if not query_embedding:
                return "Could not process query", []
            
            # Search similar chunks
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            # Combine relevant chunks
            context_chunks = results['documents'][0] if results['documents'] else []
            context = "\n\n".join(context_chunks)
            
            # Generate response using LLM
            response_prompt = f"""
Based on the following document context, please answer the user's query accurately and comprehensively.

Context:
{context}

Query: {query}

Please provide a detailed answer based on the context provided:
"""
            
            response = await self.ollama_client.generate_text(
                model=self.llm_model,
                prompt=response_prompt,
                system_prompt="You are a helpful legal document assistant. Answer questions based strictly on the provided context.",
                temperature=0.3,
                max_tokens=1000
            )
            
            return response, context_chunks
            
        except Exception as e:
            logger.error(f"Error querying document: {e}")
            return "An error occurred while processing your query", []