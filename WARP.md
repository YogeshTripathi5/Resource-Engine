# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Repository Overview

This is a Retrieval-Augmented Generation (RAG) system that uses AWS OpenSearch as a vector database. The system processes various document formats, performs web scraping, and uses LLMs (OpenAI GPT or Hugging Face models) for generating responses based on retrieved context.

## Common Development Commands

### Setup and Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.template .env
# Edit .env with your actual credentials
```

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_specific_file.py

# Run tests with verbose output
python -m pytest -v tests/
```

### Code Quality
```bash
# Format code with Black
black src/

# Check code style with flake8
flake8 src/

# Type checking with mypy
mypy src/
```

### Running the Application
```bash
# Run basic usage example
python examples/basic_usage.py

# Test configuration loading
python -c "from src.utils.config import load_config; print('Config loaded successfully')"

# Load config and test individual components
python src/utils/config.py
```

### Single Test Execution
```bash
# Run a specific test method
python -m pytest tests/test_agent.py::TestRAGAgent::test_query -v

# Run tests matching a pattern
python -m pytest -k "test_embedding" -v
```

## Architecture Overview

### High-Level System Design

The system follows a modular architecture with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────────────┐
│                          RAG Agent                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │ Document        │  │ Vector Store    │  │ LLM Provider    │  │
│  │ Processors      │  │ (OpenSearch)    │  │ (OpenAI/HF)     │  │
│  │                 │  │                 │  │                 │  │
│  │ - PDF           │  │ - Embeddings    │  │ - Generation    │  │
│  │ - DOCX          │  │ - Similarity    │  │ - Context       │  │
│  │ - PPTX          │  │ - Retrieval     │  │ - Response      │  │
│  │ - Excel         │  │                 │  │                 │  │
│  │ - Text          │  │                 │  │                 │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ Web Scraper     │  │ Config Manager  │  │ Chunking &      │
│ - HTTP/Selenium │  │ - YAML + Env    │  │ Preprocessing   │
│ - Robots.txt    │  │ - Hierarchical  │  │ - Smart Split   │
│ - Multi-domain  │  │ - Validation    │  │ - Overlap       │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

### Core Components

#### 1. RAG Agent (`src/rag_agent/agent.py`)
- **Main orchestrator** that coordinates all components
- Supports both OpenAI and Hugging Face LLM providers
- Handles document ingestion, querying, and response generation
- Manages confidence scoring and source attribution

#### 2. Vector Store (`src/vector_store/opensearch_store.py`)
- AWS OpenSearch integration with AWS4Auth authentication
- Handles embedding generation using SentenceTransformers
- Implements k-NN vector similarity search
- Manages document indexing with bulk operations

#### 3. Document Processors (`src/data_processors/document_processor.py`)
- **Factory pattern** for handling different file types
- Smart chunking with sentence-boundary awareness
- Metadata extraction specific to each file format
- Configurable processing parameters

#### 4. Web Scraper (`src/scrapers/web_scraper.py`)
- Dual-mode: requests (fast) and Selenium (JavaScript-enabled)
- Robots.txt compliance checking
- Domain-scoped crawling with depth controls
- Content cleaning and link extraction

#### 5. Configuration System (`src/utils/config.py`)
- **Hierarchical configuration**: YAML file → env vars → defaults
- Type-safe configuration classes using dataclasses
- Environment variable override support
- Validation and error handling

### Data Flow

1. **Document Ingestion**: Files/URLs → Processors → Chunks → Embeddings → OpenSearch
2. **Query Processing**: Question → Embedding → k-NN Search → Context → LLM → Response
3. **Response Formation**: Generated text + source documents + confidence score

### Key Design Patterns

- **Factory Pattern**: Document processors, web scrapers
- **Strategy Pattern**: LLM providers (OpenAI vs Hugging Face)
- **Configuration**: Hierarchical config with environment overrides
- **Error Handling**: Comprehensive logging and graceful failures
- **Chunking Strategy**: Sentence-boundary aware with configurable overlap

## Configuration Structure

### Primary Config File: `config/config.yaml`
- AWS settings (region, profile)
- OpenSearch connection parameters
- Vector store configuration (embedding model, similarity metrics)
- Document processing options
- Web scraping parameters  
- RAG agent settings (retrieval, generation)

### Environment Variables: `.env`
Critical secrets and overrides:
- AWS credentials
- OpenSearch endpoint
- OpenAI/Anthropic API keys
- Log levels

## Development Notes

### Adding New Document Processors
1. Extend `BaseDocumentProcessor` in `document_processor.py`
2. Implement `can_process()` and `process()` methods
3. Register in `DocumentProcessorFactory`

### Adding New LLM Providers  
1. Extend `LLMProvider` in `agent.py`
2. Implement `generate()` method
3. Update provider selection logic in `RAGAgent.__init__()`

### Extending Web Scraping
- Modify `WebScraper` class for additional content extraction
- Add new scrapers by extending the factory pattern
- Consider robots.txt compliance for new scraping strategies

### Performance Considerations
- Embedding model choice affects both quality and speed
- Chunking parameters (size, overlap) impact retrieval precision
- OpenSearch instance sizing based on document volume
- Batch processing for bulk document ingestion

## Important Implementation Details

### AWS Integration
- Uses boto3 session with configurable profile
- AWS4Auth for OpenSearch authentication
- Region-aware configuration

### Embedding Strategy
- Default: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- Supports any SentenceTransformer model
- Consistent embedding for queries and documents

### Error Handling
- Comprehensive logging throughout the system
- Graceful degradation for failed document processing
- Proper exception handling in async operations

### Security
- Credentials managed through environment variables
- No hardcoded secrets in configuration files
- AWS IAM role support via profiles
