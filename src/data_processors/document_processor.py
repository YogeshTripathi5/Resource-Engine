"""
Document processors for different file types (PDF, Word, PowerPoint, Excel, etc.).
"""
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from openpyxl import load_workbook

from src.utils.config import Config

logger = logging.getLogger(__name__)


@dataclass
class ProcessedDocument:
    """Represents a processed document with extracted content and metadata."""
    content: str
    metadata: Dict[str, Any]
    chunks: List[str] = None
    
    def __post_init__(self):
        if self.chunks is None:
            self.chunks = []


class BaseDocumentProcessor(ABC):
    """Abstract base class for document processors."""
    
    def __init__(self, config: Config):
        self.config = config
    
    @abstractmethod
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this processor can handle the given file."""
        pass
    
    @abstractmethod
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process the document and extract content."""
        pass
    
    def _chunk_text(self, text: str, max_chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        """
        Split text into chunks with optional overlap.
        
        Args:
            text: Text to chunk
            max_chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        if max_chunk_size is None:
            max_chunk_size = self.config.vector_store.max_chunk_size
        if chunk_overlap is None:
            chunk_overlap = self.config.vector_store.chunk_overlap
        
        if len(text) <= max_chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + max_chunk_size
            
            # Try to break at sentence boundaries
            if end < len(text):
                # Look for sentence endings within the last 200 characters
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end)
                )
                
                if sentence_end > start + max_chunk_size - 200:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = max(start + 1, end - chunk_overlap)
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere with processing
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
        
        return text.strip()


class PDFProcessor(BaseDocumentProcessor):
    """Processor for PDF files."""
    
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this is a PDF file."""
        return str(file_path).lower().endswith('.pdf')
    
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process PDF file and extract text content."""
        file_path = Path(file_path)
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PdfReader(file)
                
                content = []
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            content.append(page_text)
                    except Exception as e:
                        logger.warning(f"Failed to extract text from page {page_num + 1} of {file_path}: {e}")
                
                full_content = '\n'.join(content)
                cleaned_content = self._clean_text(full_content)
                
                metadata = {
                    'file_path': str(file_path),
                    'file_name': file_path.name,
                    'file_type': 'pdf',
                    'file_size': file_path.stat().st_size,
                    'num_pages': len(pdf_reader.pages),
                    'title': pdf_reader.metadata.get('/Title', ''),
                    'author': pdf_reader.metadata.get('/Author', ''),
                    'subject': pdf_reader.metadata.get('/Subject', ''),
                    'creator': pdf_reader.metadata.get('/Creator', ''),
                }
                
                chunks = self._chunk_text(cleaned_content)
                
                return ProcessedDocument(
                    content=cleaned_content,
                    metadata=metadata,
                    chunks=chunks
                )
                
        except Exception as e:
            logger.error(f"Failed to process PDF file {file_path}: {e}")
            raise


class DOCXProcessor(BaseDocumentProcessor):
    """Processor for Word DOCX files."""
    
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this is a DOCX file."""
        return str(file_path).lower().endswith('.docx')
    
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process DOCX file and extract text content."""
        file_path = Path(file_path)
        
        try:
            doc = DocxDocument(file_path)
            
            content = []
            
            # Extract text from paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content.append(paragraph.text)
            
            # Extract text from tables if configured
            if self.config.document_processing.docx.get('extract_tables', True):
                for table in doc.tables:
                    table_text = []
                    for row in table.rows:
                        row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if row_text:
                            table_text.append(' | '.join(row_text))
                    
                    if table_text:
                        content.append('\n'.join(table_text))
            
            full_content = '\n\n'.join(content)
            cleaned_content = self._clean_text(full_content)
            
            metadata = {
                'file_path': str(file_path),
                'file_name': file_path.name,
                'file_type': 'docx',
                'file_size': file_path.stat().st_size,
                'num_paragraphs': len(doc.paragraphs),
                'num_tables': len(doc.tables),
                'title': doc.core_properties.title or '',
                'author': doc.core_properties.author or '',
                'subject': doc.core_properties.subject or '',
                'created': str(doc.core_properties.created) if doc.core_properties.created else '',
                'modified': str(doc.core_properties.modified) if doc.core_properties.modified else '',
            }
            
            chunks = self._chunk_text(cleaned_content)
            
            return ProcessedDocument(
                content=cleaned_content,
                metadata=metadata,
                chunks=chunks
            )
            
        except Exception as e:
            logger.error(f"Failed to process DOCX file {file_path}: {e}")
            raise


class PPTXProcessor(BaseDocumentProcessor):
    """Processor for PowerPoint PPTX files."""
    
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this is a PPTX file."""
        return str(file_path).lower().endswith('.pptx')
    
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process PPTX file and extract text content."""
        file_path = Path(file_path)
        
        try:
            prs = Presentation(file_path)
            
            content = []
            
            for slide_num, slide in enumerate(prs.slides):
                slide_content = []
                
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_content.append(shape.text)
                
                if slide_content:
                    content.append(f"Slide {slide_num + 1}:\n" + '\n'.join(slide_content))
            
            full_content = '\n\n'.join(content)
            cleaned_content = self._clean_text(full_content)
            
            metadata = {
                'file_path': str(file_path),
                'file_name': file_path.name,
                'file_type': 'pptx',
                'file_size': file_path.stat().st_size,
                'num_slides': len(prs.slides),
                'title': prs.core_properties.title or '',
                'author': prs.core_properties.author or '',
                'subject': prs.core_properties.subject or '',
                'created': str(prs.core_properties.created) if prs.core_properties.created else '',
                'modified': str(prs.core_properties.modified) if prs.core_properties.modified else '',
            }
            
            chunks = self._chunk_text(cleaned_content)
            
            return ProcessedDocument(
                content=cleaned_content,
                metadata=metadata,
                chunks=chunks
            )
            
        except Exception as e:
            logger.error(f"Failed to process PPTX file {file_path}: {e}")
            raise


class ExcelProcessor(BaseDocumentProcessor):
    """Processor for Excel files."""
    
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this is an Excel file."""
        path_str = str(file_path).lower()
        return path_str.endswith('.xlsx') or path_str.endswith('.xls')
    
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process Excel file and extract content."""
        file_path = Path(file_path)
        
        try:
            # Try to read with pandas first
            try:
                # Read all sheets
                excel_data = pd.read_excel(file_path, sheet_name=None)
                
                content = []
                sheet_names = []
                
                for sheet_name, df in excel_data.items():
                    sheet_names.append(sheet_name)
                    
                    # Convert dataframe to text
                    sheet_content = f"Sheet: {sheet_name}\n"
                    
                    # Add column headers
                    if not df.empty:
                        headers = ' | '.join(str(col) for col in df.columns)
                        sheet_content += f"Headers: {headers}\n"
                        
                        # Add data rows (limit to prevent too much content)
                        for idx, row in df.head(100).iterrows():  # Limit to first 100 rows
                            row_data = ' | '.join(str(val) for val in row.values if pd.notna(val))
                            if row_data.strip():
                                sheet_content += f"{row_data}\n"
                    
                    content.append(sheet_content)
                
            except Exception:
                # Fallback to openpyxl for .xlsx files
                wb = load_workbook(file_path)
                content = []
                sheet_names = wb.sheetnames
                
                for sheet_name in sheet_names:
                    ws = wb[sheet_name]
                    sheet_content = f"Sheet: {sheet_name}\n"
                    
                    for row in ws.iter_rows(max_row=100, values_only=True):  # Limit rows
                        row_data = ' | '.join(str(cell) for cell in row if cell is not None)
                        if row_data.strip():
                            sheet_content += f"{row_data}\n"
                    
                    content.append(sheet_content)
            
            full_content = '\n\n'.join(content)
            cleaned_content = self._clean_text(full_content)
            
            metadata = {
                'file_path': str(file_path),
                'file_name': file_path.name,
                'file_type': 'excel',
                'file_size': file_path.stat().st_size,
                'sheet_names': sheet_names,
                'num_sheets': len(sheet_names),
            }
            
            chunks = self._chunk_text(cleaned_content)
            
            return ProcessedDocument(
                content=cleaned_content,
                metadata=metadata,
                chunks=chunks
            )
            
        except Exception as e:
            logger.error(f"Failed to process Excel file {file_path}: {e}")
            raise


class TextProcessor(BaseDocumentProcessor):
    """Processor for plain text files."""
    
    def can_process(self, file_path: Union[str, Path]) -> bool:
        """Check if this is a text file."""
        path_str = str(file_path).lower()
        return path_str.endswith(('.txt', '.md', '.rst', '.log'))
    
    def process(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process text file."""
        file_path = Path(file_path)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            cleaned_content = self._clean_text(content)
            
            metadata = {
                'file_path': str(file_path),
                'file_name': file_path.name,
                'file_type': 'text',
                'file_size': file_path.stat().st_size,
                'encoding': 'utf-8',
            }
            
            chunks = self._chunk_text(cleaned_content)
            
            return ProcessedDocument(
                content=cleaned_content,
                metadata=metadata,
                chunks=chunks
            )
            
        except UnicodeDecodeError:
            # Try different encodings
            for encoding in ['latin1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        content = file.read()
                    
                    cleaned_content = self._clean_text(content)
                    
                    metadata = {
                        'file_path': str(file_path),
                        'file_name': file_path.name,
                        'file_type': 'text',
                        'file_size': file_path.stat().st_size,
                        'encoding': encoding,
                    }
                    
                    chunks = self._chunk_text(cleaned_content)
                    
                    return ProcessedDocument(
                        content=cleaned_content,
                        metadata=metadata,
                        chunks=chunks
                    )
                except:
                    continue
            
            logger.error(f"Failed to decode text file {file_path} with any encoding")
            raise
        
        except Exception as e:
            logger.error(f"Failed to process text file {file_path}: {e}")
            raise


class DocumentProcessorFactory:
    """Factory class to get appropriate document processor."""
    
    def __init__(self, config: Config):
        self.config = config
        self.processors = [
            PDFProcessor(config),
            DOCXProcessor(config),
            PPTXProcessor(config),
            ExcelProcessor(config),
            TextProcessor(config),
        ]
    
    def get_processor(self, file_path: Union[str, Path]) -> Optional[BaseDocumentProcessor]:
        """
        Get the appropriate processor for a given file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Document processor instance or None if no processor can handle the file
        """
        for processor in self.processors:
            if processor.can_process(file_path):
                return processor
        return None
    
    def process_document(self, file_path: Union[str, Path]) -> Optional[ProcessedDocument]:
        """
        Process a document using the appropriate processor.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            ProcessedDocument instance or None if processing failed
        """
        processor = self.get_processor(file_path)
        if processor is None:
            logger.warning(f"No processor found for file: {file_path}")
            return None
        
        try:
            return processor.process(file_path)
        except Exception as e:
            logger.error(f"Failed to process document {file_path}: {e}")
            return None
