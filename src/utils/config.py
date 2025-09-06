"""
Configuration management utilities for the RAG agent.
"""
import os
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass
class AWSConfig:
    """AWS configuration settings."""
    region: str = "us-east-1"
    profile: str = "default"


@dataclass
class OpenSearchConfig:
    """OpenSearch configuration settings."""
    endpoint: str = ""
    port: int = 443
    use_ssl: bool = True
    verify_certs: bool = True
    ssl_assert_hostname: bool = False
    ssl_show_warn: bool = False
    timeout: int = 30
    max_retries: int = 3
    retry_on_timeout: bool = True


@dataclass
class VectorStoreConfig:
    """Vector store configuration settings."""
    index_name: str = "rag_documents"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    similarity_metric: str = "cosine"
    max_chunk_size: int = 1000
    chunk_overlap: int = 200


@dataclass
class DocumentProcessingConfig:
    """Document processing configuration settings."""
    supported_formats: List[str] = None
    pdf: Dict[str, Any] = None
    docx: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.supported_formats is None:
            self.supported_formats = ["pdf", "docx", "pptx", "xlsx", "txt", "html"]
        if self.pdf is None:
            self.pdf = {"extract_images": False, "extract_tables": True}
        if self.docx is None:
            self.docx = {"extract_headers": True, "extract_tables": True, "extract_images": False}


@dataclass
class WebScrapingConfig:
    """Web scraping configuration settings."""
    max_depth: int = 3
    delay_between_requests: float = 1.0
    timeout: int = 30
    user_agent: str = "RAG-Agent-Scraper/1.0"
    respect_robots_txt: bool = True
    max_pages_per_domain: int = 100


@dataclass
class RetrievalConfig:
    """RAG retrieval configuration settings."""
    top_k: int = 5
    similarity_threshold: float = 0.7
    max_tokens_per_chunk: int = 1000


@dataclass
class GenerationConfig:
    """RAG generation configuration settings."""
    model: str = "gpt-3.5-turbo"
    max_tokens: int = 1000
    temperature: float = 0.7
    system_prompt: str = ""


@dataclass
class RAGAgentConfig:
    """RAG agent configuration settings."""
    retrieval: RetrievalConfig = None
    generation: GenerationConfig = None
    
    def __post_init__(self):
        if self.retrieval is None:
            self.retrieval = RetrievalConfig()
        if self.generation is None:
            self.generation = GenerationConfig()


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/rag_agent.log"
    max_bytes: int = 10485760
    backup_count: int = 5


@dataclass
class Config:
    """Main configuration class containing all settings."""
    aws: AWSConfig = None
    opensearch: OpenSearchConfig = None
    vector_store: VectorStoreConfig = None
    document_processing: DocumentProcessingConfig = None
    web_scraping: WebScrapingConfig = None
    rag_agent: RAGAgentConfig = None
    logging: LoggingConfig = None
    
    def __post_init__(self):
        if self.aws is None:
            self.aws = AWSConfig()
        if self.opensearch is None:
            self.opensearch = OpenSearchConfig()
        if self.vector_store is None:
            self.vector_store = VectorStoreConfig()
        if self.document_processing is None:
            self.document_processing = DocumentProcessingConfig()
        if self.web_scraping is None:
            self.web_scraping = WebScrapingConfig()
        if self.rag_agent is None:
            self.rag_agent = RAGAgentConfig()
        if self.logging is None:
            self.logging = LoggingConfig()


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file and environment variables.
    
    Args:
        config_path: Path to the configuration YAML file
        
    Returns:
        Config object with all settings loaded
    """
    # Load environment variables
    load_dotenv()
    
    # Determine config path
    if config_path is None:
        config_path = os.getenv("CONFIG_PATH", "config/config.yaml")
    
    config_file = Path(config_path)
    
    # Load from YAML file if it exists
    config_data = {}
    if config_file.exists():
        with open(config_file, 'r') as f:
            config_data = yaml.safe_load(f) or {}
    
    # Override with environment variables where available
    _apply_env_overrides(config_data)
    
    # Create config objects
    config = Config()
    
    # AWS config
    aws_data = config_data.get('aws', {})
    config.aws = AWSConfig(
        region=aws_data.get('region', os.getenv('AWS_REGION', 'us-east-1')),
        profile=aws_data.get('profile', 'default')
    )
    
    # OpenSearch config
    opensearch_data = config_data.get('opensearch', {})
    config.opensearch = OpenSearchConfig(
        endpoint=opensearch_data.get('endpoint', os.getenv('OPENSEARCH_ENDPOINT', '')),
        port=opensearch_data.get('port', 443),
        use_ssl=opensearch_data.get('use_ssl', True),
        verify_certs=opensearch_data.get('verify_certs', True),
        ssl_assert_hostname=opensearch_data.get('ssl_assert_hostname', False),
        ssl_show_warn=opensearch_data.get('ssl_show_warn', False),
        timeout=opensearch_data.get('timeout', 30),
        max_retries=opensearch_data.get('max_retries', 3),
        retry_on_timeout=opensearch_data.get('retry_on_timeout', True)
    )
    
    # Vector store config
    vs_data = config_data.get('vector_store', {})
    config.vector_store = VectorStoreConfig(
        index_name=vs_data.get('index_name', 'rag_documents'),
        embedding_model=vs_data.get('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2'),
        embedding_dimension=vs_data.get('embedding_dimension', 384),
        similarity_metric=vs_data.get('similarity_metric', 'cosine'),
        max_chunk_size=vs_data.get('max_chunk_size', 1000),
        chunk_overlap=vs_data.get('chunk_overlap', 200)
    )
    
    # Document processing config
    doc_data = config_data.get('document_processing', {})
    config.document_processing = DocumentProcessingConfig(
        supported_formats=doc_data.get('supported_formats'),
        pdf=doc_data.get('pdf'),
        docx=doc_data.get('docx')
    )
    
    # Web scraping config
    scraping_data = config_data.get('web_scraping', {})
    config.web_scraping = WebScrapingConfig(
        max_depth=scraping_data.get('max_depth', 3),
        delay_between_requests=scraping_data.get('delay_between_requests', 1.0),
        timeout=scraping_data.get('timeout', 30),
        user_agent=scraping_data.get('user_agent', 'RAG-Agent-Scraper/1.0'),
        respect_robots_txt=scraping_data.get('respect_robots_txt', True),
        max_pages_per_domain=scraping_data.get('max_pages_per_domain', 100)
    )
    
    # RAG agent config
    rag_data = config_data.get('rag_agent', {})
    
    retrieval_data = rag_data.get('retrieval', {})
    config.rag_agent.retrieval = RetrievalConfig(
        top_k=retrieval_data.get('top_k', 5),
        similarity_threshold=retrieval_data.get('similarity_threshold', 0.7),
        max_tokens_per_chunk=retrieval_data.get('max_tokens_per_chunk', 1000)
    )
    
    generation_data = rag_data.get('generation', {})
    config.rag_agent.generation = GenerationConfig(
        model=generation_data.get('model', 'gpt-3.5-turbo'),
        max_tokens=generation_data.get('max_tokens', 1000),
        temperature=generation_data.get('temperature', 0.7),
        system_prompt=generation_data.get('system_prompt', '')
    )
    
    # Logging config
    logging_data = config_data.get('logging', {})
    config.logging = LoggingConfig(
        level=logging_data.get('level', os.getenv('LOG_LEVEL', 'INFO')),
        format=logging_data.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        file=logging_data.get('file', 'logs/rag_agent.log'),
        max_bytes=logging_data.get('max_bytes', 10485760),
        backup_count=logging_data.get('backup_count', 5)
    )
    
    return config


def _apply_env_overrides(config_data: Dict[str, Any]) -> None:
    """Apply environment variable overrides to config data."""
    
    # AWS overrides
    if 'AWS_REGION' in os.environ:
        config_data.setdefault('aws', {})['region'] = os.environ['AWS_REGION']
    
    # OpenSearch overrides
    if 'OPENSEARCH_ENDPOINT' in os.environ:
        config_data.setdefault('opensearch', {})['endpoint'] = os.environ['OPENSEARCH_ENDPOINT']


def create_utils_init():
    """Create __init__.py for utils module."""
    return ''


if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print("Configuration loaded successfully!")
    print(f"AWS Region: {config.aws.region}")
    print(f"OpenSearch Endpoint: {config.opensearch.endpoint}")
    print(f"Vector Store Index: {config.vector_store.index_name}")
