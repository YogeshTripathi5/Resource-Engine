"""
Main RAG (Retrieval-Augmented Generation) agent implementation.
"""
import logging
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass
from pathlib import Path

import openai
from transformers import pipeline

from src.vector_store.opensearch_store import OpenSearchVectorStore, Document, SearchResult
from src.data_processors.document_processor import DocumentProcessorFactory, ProcessedDocument
from src.scrapers.web_scraper import WebScraper, ScrapedContent
from src.utils.config import Config

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Response from the RAG agent."""
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LLMProvider:
    """Language model provider interface."""
    
    def __init__(self, config: Config):
        self.config = config
    
    def generate(self, prompt: str, context: str) -> str:
        """Generate response based on prompt and context."""
        raise NotImplementedError


class OpenAIProvider(LLMProvider):
    """OpenAI language model provider."""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.client = openai.OpenAI()
    
    def generate(self, prompt: str, context: str) -> str:
        """Generate response using OpenAI API."""
        system_prompt = self.config.rag_agent.generation.system_prompt or """
You are a helpful AI assistant that answers questions based on the provided context.
Use only the information from the context to answer questions.
If the information is not available in the context, say so clearly.
Be concise and accurate in your responses.
"""
        
        user_prompt = f"""
Context:
{context}

Question: {prompt}

Please provide a comprehensive answer based on the context above.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.rag_agent.generation.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=self.config.rag_agent.generation.max_tokens,
                temperature=self.config.rag_agent.generation.temperature,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise


class HuggingFaceProvider(LLMProvider):
    """Hugging Face transformers provider."""
    
    def __init__(self, config: Config):
        super().__init__(config)
        self.generator = pipeline(
            "text-generation",
            model=config.rag_agent.generation.model,
            max_length=config.rag_agent.generation.max_tokens,
            temperature=config.rag_agent.generation.temperature,
        )
    
    def generate(self, prompt: str, context: str) -> str:
        """Generate response using Hugging Face model."""
        system_prompt = self.config.rag_agent.generation.system_prompt or """
Answer the question based on the provided context. Be concise and accurate.
"""
        
        full_prompt = f"""
{system_prompt}

Context:
{context}

Question: {prompt}

Answer:
"""
        
        try:
            response = self.generator(
                full_prompt,
                max_length=len(full_prompt) + self.config.rag_agent.generation.max_tokens,
                num_return_sequences=1,
                do_sample=True,
                temperature=self.config.rag_agent.generation.temperature,
            )
            
            generated_text = response[0]['generated_text']
            # Extract only the answer part
            answer_start = generated_text.find("Answer:") + len("Answer:")
            answer = generated_text[answer_start:].strip()
            
            return answer
            
        except Exception as e:
            logger.error(f"Hugging Face model error: {e}")
            raise


class RAGAgent:
    """Main RAG agent that combines retrieval and generation."""
    
    def __init__(self, config: Config):
        self.config = config
        self.vector_store = OpenSearchVectorStore(config)
        self.document_processor = DocumentProcessorFactory(config)
        self.web_scraper = WebScraper(config)
        
        # Initialize LLM provider
        if "openai" in config.rag_agent.generation.model.lower() or "gpt" in config.rag_agent.generation.model.lower():
            self.llm_provider = OpenAIProvider(config)
        else:
            self.llm_provider = HuggingFaceProvider(config)
        
        logger.info(f"RAG Agent initialized with model: {config.rag_agent.generation.model}")
    
    def add_document(self, file_path: Union[str, Path]) -> bool:
        """
        Add a document to the knowledge base.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            True if document was successfully added
        """
        try:
            processed_doc = self.document_processor.process_document(file_path)
            if not processed_doc:
                logger.error(f"Failed to process document: {file_path}")
                return False
            
            # Create Document objects for each chunk
            documents = []
            for i, chunk in enumerate(processed_doc.chunks):
                doc = Document(
                    id=f"{Path(file_path).stem}_chunk_{i}",
                    content=chunk,
                    metadata={
                        **processed_doc.metadata,
                        'chunk_index': i,
                        'total_chunks': len(processed_doc.chunks),
                    }
                )
                documents.append(doc)
            
            # Add to vector store
            added_ids = self.vector_store.add_documents(documents)
            
            if added_ids:
                logger.info(f"Successfully added document {file_path} with {len(added_ids)} chunks")
                return True
            else:
                logger.error(f"Failed to add document chunks to vector store: {file_path}")
                return False
                
        except Exception as e:
            logger.error(f"Error adding document {file_path}: {e}")
            return False
    
    def add_documents_from_directory(self, directory_path: Union[str, Path], recursive: bool = True) -> Dict[str, bool]:
        """
        Add all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory containing documents
            recursive: Whether to search subdirectories
            
        Returns:
            Dictionary mapping file paths to success status
        """
        directory_path = Path(directory_path)
        results = {}
        
        if not directory_path.exists() or not directory_path.is_dir():
            logger.error(f"Directory does not exist: {directory_path}")
            return results
        
        # Find all files
        if recursive:
            files = directory_path.rglob('*')
        else:
            files = directory_path.glob('*')
        
        # Process each file
        for file_path in files:
            if file_path.is_file():
                processor = self.document_processor.get_processor(file_path)
                if processor:
                    success = self.add_document(file_path)
                    results[str(file_path)] = success
                else:
                    logger.info(f"No processor available for file: {file_path}")
        
        logger.info(f"Processed {len(results)} documents from {directory_path}")
        return results
    
    def add_web_content(self, url: str, scrape_website: bool = False, max_pages: int = None) -> bool:
        """
        Add content from a web URL or website.
        
        Args:
            url: URL to scrape
            scrape_website: Whether to scrape the entire website (same domain)
            max_pages: Maximum number of pages to scrape if scraping website
            
        Returns:
            True if content was successfully added
        """
        try:
            if scrape_website:
                scraped_content = self.web_scraper.scrape_website(url, max_pages=max_pages)
            else:
                content = self.web_scraper.scrape_url(url)
                scraped_content = [content] if content else []
            
            if not scraped_content:
                logger.error(f"No content scraped from: {url}")
                return False
            
            # Process scraped content into documents
            documents = []
            for content in scraped_content:
                # Chunk the content if it's too long
                max_chunk_size = self.config.vector_store.max_chunk_size
                if len(content.content) <= max_chunk_size:
                    chunks = [content.content]
                else:
                    # Simple chunking - could be improved
                    chunks = []
                    for i in range(0, len(content.content), max_chunk_size):
                        chunk = content.content[i:i + max_chunk_size]
                        chunks.append(chunk)
                
                for i, chunk in enumerate(chunks):
                    doc = Document(
                        id=f"{content.url.replace('/', '_')}_chunk_{i}",
                        content=chunk,
                        metadata={
                            **content.metadata,
                            'chunk_index': i,
                            'total_chunks': len(chunks),
                            'source_type': 'web'
                        }
                    )
                    documents.append(doc)
            
            # Add to vector store
            added_ids = self.vector_store.add_documents(documents)
            
            if added_ids:
                logger.info(f"Successfully added {len(scraped_content)} web pages with {len(added_ids)} chunks")
                return True
            else:
                logger.error(f"Failed to add web content to vector store")
                return False
                
        except Exception as e:
            logger.error(f"Error adding web content from {url}: {e}")
            return False
    
    def query(self, question: str, top_k: int = None, similarity_threshold: float = None) -> RAGResponse:
        """
        Query the RAG agent with a question.
        
        Args:
            question: Question to ask
            top_k: Number of top documents to retrieve
            similarity_threshold: Minimum similarity threshold for retrieval
            
        Returns:
            RAGResponse object containing the answer and sources
        """
        if top_k is None:
            top_k = self.config.rag_agent.retrieval.top_k
        if similarity_threshold is None:
            similarity_threshold = self.config.rag_agent.retrieval.similarity_threshold
        
        try:
            # Retrieve relevant documents
            search_results = self.vector_store.search(
                query=question,
                top_k=top_k,
                similarity_threshold=similarity_threshold
            )
            
            if not search_results:
                return RAGResponse(
                    answer="I don't have enough information to answer this question. Please make sure relevant documents have been added to the knowledge base.",
                    sources=[],
                    confidence=0.0,
                    metadata={'num_sources': 0}
                )
            
            # Prepare context from retrieved documents
            context_parts = []
            sources = []
            
            for i, result in enumerate(search_results):
                context_parts.append(f"Source {i+1}: {result.document.content}")
                
                source_info = {
                    'content': result.document.content[:500] + "..." if len(result.document.content) > 500 else result.document.content,
                    'score': result.score,
                    'metadata': result.document.metadata
                }
                sources.append(source_info)
            
            context = "\n\n".join(context_parts)
            
            # Generate response
            answer = self.llm_provider.generate(question, context)
            
            # Calculate confidence based on retrieval scores
            if search_results:
                avg_score = sum(result.score for result in search_results) / len(search_results)
                confidence = min(avg_score / 100, 1.0)  # Normalize to 0-1
            else:
                confidence = 0.0
            
            return RAGResponse(
                answer=answer,
                sources=sources,
                confidence=confidence,
                metadata={
                    'num_sources': len(sources),
                    'context_length': len(context),
                    'question': question
                }
            )
            
        except Exception as e:
            logger.error(f"Error during RAG query: {e}")
            return RAGResponse(
                answer=f"An error occurred while processing your question: {str(e)}",
                sources=[],
                confidence=0.0,
                metadata={'error': str(e)}
            )
    
    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base.
        
        Returns:
            Dictionary containing knowledge base statistics
        """
        try:
            stats = self.vector_store.get_index_stats()
            return {
                'index_name': self.config.vector_store.index_name,
                'total_documents': stats.get('total', {}).get('docs', {}).get('count', 0),
                'index_size': stats.get('total', {}).get('store', {}).get('size_in_bytes', 0),
                'embedding_model': self.config.vector_store.embedding_model,
                'generation_model': self.config.rag_agent.generation.model
            }
        except Exception as e:
            logger.error(f"Error getting knowledge base stats: {e}")
            return {'error': str(e)}
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the knowledge base.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            True if document was successfully deleted
        """
        try:
            return self.vector_store.delete_document(document_id)
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")
            return False
    
    def clear_knowledge_base(self) -> bool:
        """
        Clear all documents from the knowledge base.
        
        Returns:
            True if knowledge base was successfully cleared
        """
        try:
            # This would require implementing a clear method in the vector store
            # For now, we'll just log a warning
            logger.warning("Clear knowledge base not implemented - would require recreating the OpenSearch index")
            return False
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            return False


# Factory function for creating RAG agents
def create_rag_agent(config: Config) -> RAGAgent:
    """
    Create a RAG agent instance.
    
    Args:
        config: Configuration object
        
    Returns:
        RAGAgent instance
    """
    return RAGAgent(config)
