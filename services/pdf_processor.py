import asyncio
import os
import logging
from typing import List, Dict, Optional
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import re

logger = logging.getLogger(__name__)

class PDFProcessor:
    def __init__(self):
        self.extraction_methods = [
            self._extract_with_pdfplumber,
            self._extract_with_pymupdf,
            self._extract_with_pypdf2,
            self._extract_with_ocr
        ]
    
    async def extract_text(self, file_path: str) -> str:
        """Extract text from PDF using multiple methods for best results"""
        
        best_text = ""
        best_score = 0
        
        logger.info(f"📄 Processing PDF: {file_path}")
        
        for method in self.extraction_methods:
            try:
                text = await method(file_path)
                score = self._evaluate_text_quality(text)
                
                logger.info(f"Method {method.__name__}: {len(text)} chars, score: {score:.2f}")
                
                if score > best_score:
                    best_text = text
                    best_score = score
                    
            except Exception as e:
                logger.warning(f"Method {method.__name__} failed: {e}")
                continue
        
        if not best_text:
            logger.error(f"Failed to extract text from PDF: {file_path}")
            raise ValueError(f"Failed to extract text from PDF using any method: {file_path}")
        
        # Clean and preprocess the text
        cleaned_text = self._clean_text(best_text)
        
        logger.info(f"✅ Best extraction: {len(cleaned_text)} chars, quality score: {best_score:.2f}")
        
        return cleaned_text
    
    async def _extract_with_pdfplumber(self, file_path: str) -> str:
        """Extract text using pdfplumber (good for tables and structured content)"""
        text_parts = []
        
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    # Extract regular text
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                        text_parts.append(page_text)
                    
                    # Extract tables
                    tables = page.extract_tables()
                    for table in tables:
                        if table:
                            text_parts.append("\n[TABLE]\n")
                            for row in table:
                                if row:
                                    text_parts.append(" | ".join(str(cell) if cell else "" for cell in row))
                                    text_parts.append("\n")
                            text_parts.append("[/TABLE]\n")
                            
                except Exception as e:
                    logger.warning(f"Error processing page {page_num}: {e}")
                    continue
        
        return "".join(text_parts)
    
    async def _extract_with_pymupdf(self, file_path: str) -> str:
        """Extract text using PyMuPDF (good for complex layouts)"""
        text_parts = []
        
        doc = fitz.open(file_path)
        
        for page_num in range(len(doc)):
            try:
                page = doc[page_num]
                
                # Extract text with layout information
                blocks = page.get_text("dict")
                
                text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                
                for block in blocks.get("blocks", []):
                    if "lines" in block:
                        for line in block["lines"]:
                            line_text = ""
                            for span in line.get("spans", []):
                                line_text += span.get("text", "")
                            text_parts.append(line_text + "\n")
                            
            except Exception as e:
                logger.warning(f"Error processing page {page_num}: {e}")
                continue
        
        doc.close()
        return "".join(text_parts)
    
    async def _extract_with_pypdf2(self, file_path: str) -> str:
        """Extract text using PyPDF2 (fallback method)"""
        text_parts = []
        
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(reader.pages):
                try:
                    text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                    text_parts.append(page.extract_text())
                except Exception as e:
                    logger.warning(f"Error processing page {page_num}: {e}")
                    continue
        
        return "".join(text_parts)
    
    async def _extract_with_ocr(self, file_path: str) -> str:
        """Extract text using OCR (for scanned documents)"""
        text_parts = []
        
        doc = fitz.open(file_path)
        
        try:
            for page_num in range(min(5, len(doc))):  # Limit OCR to first 5 pages for performance
                try:
                    page = doc[page_num]
                    
                    # Convert page to image
                    mat = fitz.Matrix(2.0, 2.0)  # Increase resolution
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    
                    # OCR the image
                    image = Image.open(io.BytesIO(img_data))
                    ocr_text = pytesseract.image_to_string(image, lang='eng')
                    
                    if ocr_text.strip():
                        text_parts.append(f"\n--- Page {page_num + 1} (OCR) ---\n")
                        text_parts.append(ocr_text)
                        
                except Exception as e:
                    logger.warning(f"OCR failed on page {page_num}: {e}")
                    continue
        finally:
            doc.close()  # Ensure document is properly closed
        
        return "".join(text_parts)
    
    def _evaluate_text_quality(self, text: str) -> float:
        """Evaluate the quality of extracted text"""
        if not text or len(text) < 100:
            return 0.0
        
        score = 0.0
        
        # Length bonus (more text is generally better)
        score += min(len(text) / 10000, 1.0) * 20
        
        # Word density (ratio of alphanumeric characters)
        alphanumeric = sum(c.isalnum() for c in text)
        density = alphanumeric / len(text) if len(text) > 0 else 0
        score += density * 30
        
        # Sentence structure (presence of periods, capital letters)
        sentences = text.count('.')
        capitals = sum(c.isupper() for c in text)
        score += min(sentences / 100, 1.0) * 20
        score += min(capitals / (len(text) / 50), 1.0) * 15
        
        # Penalize excessive whitespace or repeated characters
        whitespace_ratio = sum(c.isspace() for c in text) / len(text)
        if whitespace_ratio > 0.4:
            score -= (whitespace_ratio - 0.4) * 50
        
        # Check for common PDF extraction artifacts
        artifacts = text.count('�') + text.count('□') + text.count('▪')
        score -= artifacts * 2
        
        return max(score, 0.0)
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess extracted text"""
        if not text:
            return ""
        
        # Remove page headers/footers patterns
        text = re.sub(r'\n--- Page \d+ ---\n', '\n', text)
        text = re.sub(r'\n--- Page \d+ \(OCR\) ---\n', '\n', text)
        
        # Fix common OCR/extraction issues
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)  # Remove non-ASCII characters
        text = re.sub(r'�+', ' ', text)  # Remove replacement characters
        text = re.sub(r'□+', ' ', text)  # Remove box characters
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Multiple newlines to double
        
        # Remove isolated single characters (common OCR errors)
        text = re.sub(r'\b[a-zA-Z]\b', ' ', text)
        
        # Clean up punctuation spacing
        text = re.sub(r'\s+([.,:;!?])', r'\1', text)
        text = re.sub(r'([.,:;!?])\s*([.,:;!?])', r'\1\2', text)
        
        return text.strip()