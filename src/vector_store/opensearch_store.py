"""
AWS OpenSearch vector store implementation for RAG agent.
"""
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
import uuid
from dataclasses import dataclass

import boto3
import numpy as np
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
from sentence_transformers import SentenceTransformer

from src.utils.config import Config

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a document with metadata."""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


@dataclass
class SearchResult:
    """Represents a search result from the vector store."""
    document: Document
    score: float


class OpenSearchVectorStore:
    """AWS OpenSearch vector store for document embeddings and retrieval."""
    
    def __init__(self, config: Config):
        """
        Initialize the OpenSearch vector store.
        
        Args:
            config: Configuration object containing AWS and OpenSearch settings
        """
        self.config = config
        self.embedding_model = SentenceTransformer(config.vector_store.embedding_model)
        self.index_name = config.vector_store.index_name
        self.embedding_dimension = config.vector_store.embedding_dimension
        
        # Initialize OpenSearch client
        self.client = self._create_client()
        
        # Create index if it doesn't exist
        self._create_index_if_not_exists()
    
    def _create_client(self) -> OpenSearch:
        """Create and configure OpenSearch client with AWS authentication."""
        session = boto3.Session(
            region_name=self.config.aws.region,
            profile_name=self.config.aws.profile
        )
        credentials = session.get_credentials()
        
        auth = AWS4Auth(
            credentials.access_key,
            credentials.secret_key,
            self.config.aws.region,
            'es',
            session_token=credentials.token
        )
        
        client = OpenSearch(
            hosts=[{
                'host': self.config.opensearch.endpoint.replace('https://', '').replace('http://', ''),
                'port': self.config.opensearch.port
            }],
            http_auth=auth,
            use_ssl=self.config.opensearch.use_ssl,
            verify_certs=self.config.opensearch.verify_certs,
            ssl_assert_hostname=self.config.opensearch.ssl_assert_hostname,
            ssl_show_warn=self.config.opensearch.ssl_show_warn,
            connection_class=RequestsHttpConnection,
            timeout=self.config.opensearch.timeout,
            max_retries=self.config.opensearch.max_retries,
            retry_on_timeout=self.config.opensearch.retry_on_timeout
        )
        
        return client
    
    def _create_index_if_not_exists(self) -> None:
        """Create the vector index if it doesn't already exist."""
        if self.client.indices.exists(index=self.index_name):
            logger.info(f"Index '{self.index_name}' already exists")
            return
        
        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                }
            },
            "mappings": {
                "properties": {
                    "content": {
                        "type": "text",
                        "analyzer": "standard"
                    },
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.embedding_dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": self.config.vector_store.similarity_metric,
                            "engine": "nmslib",
                            "parameters": {
                                "ef_construction": 256,
                                "m": 16
                            }
                        }
                    },
                    "metadata": {
                        "type": "object",
                        "enabled": True
                    },
                    "created_at": {
                        "type": "date"
                    }
                }
            }
        }
        
        try:
            self.client.indices.create(
                index=self.index_name,
                body=index_body
            )
            logger.info(f"Created index '{self.index_name}'")
        except Exception as e:
            logger.error(f"Failed to create index '{self.index_name}': {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs that were added
        """
        if not documents:
            return []
        
        # Generate embeddings for documents that don't have them
        texts_to_embed = []
        docs_needing_embeddings = []
        
        for doc in documents:
            if doc.embedding is None:
                texts_to_embed.append(doc.content)
                docs_needing_embeddings.append(doc)
        
        if texts_to_embed:
            embeddings = self.generate_embeddings(texts_to_embed)
            for doc, embedding in zip(docs_needing_embeddings, embeddings):
                doc.embedding = embedding
        
        # Prepare bulk indexing operations
        bulk_body = []
        added_ids = []
        
        for doc in documents:
            doc_id = doc.id or str(uuid.uuid4())
            added_ids.append(doc_id)
            
            bulk_body.extend([
                {
                    "index": {
                        "_index": self.index_name,
                        "_id": doc_id
                    }
                },
                {
                    "content": doc.content,
                    "embedding": doc.embedding,
                    "metadata": doc.metadata,
                    "created_at": "now"
                }
            ])
        
        try:
            response = self.client.bulk(body=bulk_body)
            
            # Check for errors
            if response.get('errors'):
                failed_ids = []
                for item in response['items']:
                    if 'index' in item and item['index'].get('status', 200) >= 400:
                        failed_ids.append(item['index']['_id'])
                        logger.error(f"Failed to index document {item['index']['_id']}: {item['index'].get('error')}")
                
                # Return only successfully added IDs
                added_ids = [doc_id for doc_id in added_ids if doc_id not in failed_ids]
            
            logger.info(f"Successfully added {len(added_ids)} documents to the vector store")
            return added_ids
            
        except Exception as e:
            logger.error(f"Failed to add documents to vector store: {e}")
            raise
    
    def search(self, query: str, top_k: int = 5, similarity_threshold: float = 0.0) -> List[SearchResult]:
        """
        Search for similar documents using vector similarity.
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            similarity_threshold: Minimum similarity score threshold
            
        Returns:
            List of SearchResult objects
        """
        try:
            # Generate embedding for the query
            query_embedding = self.generate_embeddings([query])[0]
            
            # Construct the search query
            search_body = {
                "size": top_k,
                "query": {
                    "knn": {
                        "embedding": {
                            "vector": query_embedding,
                            "k": top_k
                        }
                    }
                },
                "_source": ["content", "metadata", "created_at"]
            }
            
            response = self.client.search(
                index=self.index_name,
                body=search_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                score = hit['_score']
                
                if score >= similarity_threshold:
                    document = Document(
                        id=hit['_id'],
                        content=hit['_source']['content'],
                        metadata=hit['_source'].get('metadata', {}),
                        embedding=None  # Don't return embeddings in search results
                    )
                    
                    results.append(SearchResult(
                        document=document,
                        score=score
                    ))
            
            logger.info(f"Found {len(results)} documents matching query")
            return results
            
        except Exception as e:
            logger.error(f"Failed to search vector store: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the vector store.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            True if document was deleted successfully
        """
        try:
            response = self.client.delete(
                index=self.index_name,
                id=document_id
            )
            
            success = response.get('result') == 'deleted'
            if success:
                logger.info(f"Successfully deleted document {document_id}")
            else:
                logger.warning(f"Document {document_id} was not found for deletion")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return False
    
    def get_document(self, document_id: str) -> Optional[Document]:
        """
        Retrieve a document by its ID.
        
        Args:
            document_id: ID of the document to retrieve
            
        Returns:
            Document object if found, None otherwise
        """
        try:
            response = self.client.get(
                index=self.index_name,
                id=document_id
            )
            
            source = response['_source']
            return Document(
                id=document_id,
                content=source['content'],
                metadata=source.get('metadata', {}),
                embedding=source.get('embedding')
            )
            
        except Exception as e:
            logger.error(f"Failed to retrieve document {document_id}: {e}")
            return None
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store index.
        
        Returns:
            Dictionary containing index statistics
        """
        try:
            response = self.client.indices.stats(index=self.index_name)
            return response['indices'][self.index_name]
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {}
