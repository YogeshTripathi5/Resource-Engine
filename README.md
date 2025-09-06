# RAG Agent with AWS OpenSearch

A comprehensive Retrieval-Augmented Generation (RAG) system that uses AWS OpenSearch as a vector database for storing and querying document embeddings. The system supports multiple document formats, web scraping, and various language models for generation.

## Features

- **Document Processing**: Support for PDF, Word (DOCX), PowerPoint (PPTX), Excel (XLSX), and plain text files
- **Web Scraping**: Extract content from websites with configurable depth and robots.txt compliance
- **Vector Store**: AWS OpenSearch Service for scalable vector similarity search
- **Multiple LLM Support**: OpenAI GPT models and Hugging Face transformers
- **Configurable**: YAML-based configuration with environment variable overrides
- **Chunking**: Smart text chunking with overlap for optimal retrieval
- **Comprehensive API**: Easy-to-use Python API for all operations

## Prerequisites

1. **AWS Account** with OpenSearch Service access
2. **Python 3.8+**
3. **AWS CLI** configured with appropriate credentials
4. **Chrome/Chromium** browser for web scraping (if using Selenium)

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd rag-agent-aws-opensearch
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.template .env
# Edit .env with your actual credentials and endpoints
```

4. Configure the application:
```bash
# Edit config/config.yaml with your specific settings
```

## AWS OpenSearch Setup

1. Create an OpenSearch domain in AWS Console or using CLI:
```bash
aws opensearch create-domain \
  --domain-name rag-documents \
  --elasticsearch-version OpenSearch_2.3 \
  --cluster-config InstanceType=t3.small.search,InstanceCount=1 \
  --ebs-options EBSEnabled=true,VolumeType=gp3,VolumeSize=20 \
  --access-policies '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"AWS":"arn:aws:iam::YOUR-ACCOUNT-ID:root"},"Action":"es:*","Resource":"arn:aws:es:YOUR-REGION:YOUR-ACCOUNT-ID:domain/rag-documents/*"}]}'
```

2. Update your configuration with the OpenSearch endpoint.

## Quick Start

### Basic Usage

```python
from src.utils.config import load_config
from src.rag_agent.agent import create_rag_agent

# Load configuration
config = load_config()

# Create RAG agent
agent = create_rag_agent(config)

# Add a document
success = agent.add_document("path/to/document.pdf")

# Add web content
agent.add_web_content("https://example.com")

# Query the agent
response = agent.query("What is the main topic of the document?")
print(f"Answer: {response.answer}")
print(f"Confidence: {response.confidence}")
print(f"Sources: {len(response.sources)}")
```

### Command Line Interface

Create a simple CLI script:

```python
#!/usr/bin/env python3
import sys
from src.utils.config import load_config
from src.rag_agent.agent import create_rag_agent

def main():
    config = load_config()
    agent = create_rag_agent(config)
    
    if len(sys.argv) < 2:
        print("Usage: python cli.py 'your question here'")
        return
    
    question = " ".join(sys.argv[1:])
    response = agent.query(question)
    
    print(f"Question: {question}")
    print(f"Answer: {response.answer}")
    print(f"Confidence: {response.confidence:.2f}")
    print(f"Number of sources: {len(response.sources)}")

if __name__ == "__main__":
    main()
```

## Configuration

The system uses a hierarchical configuration system:

1. **config/config.yaml** - Main configuration file
2. **.env** - Environment variables (secrets and overrides)
3. **Environment variables** - Runtime overrides

### Key Configuration Sections

#### AWS Settings
```yaml
aws:
  region: us-east-1
  profile: default
```

#### OpenSearch Settings
```yaml
opensearch:
  endpoint: "https://your-domain.region.es.amazonaws.com"
  port: 443
  use_ssl: true
```

#### Vector Store Settings
```yaml
vector_store:
  index_name: "rag_documents"
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  embedding_dimension: 384
  max_chunk_size: 1000
  chunk_overlap: 200
```

#### RAG Agent Settings
```yaml
rag_agent:
  retrieval:
    top_k: 5
    similarity_threshold: 0.7
  generation:
    model: "gpt-3.5-turbo"
    max_tokens: 1000
    temperature: 0.7
```

## API Reference

### RAGAgent Class

#### Methods

**add_document(file_path: str) -> bool**
- Add a document to the knowledge base
- Supports PDF, DOCX, PPTX, XLSX, TXT files
- Returns True if successful

**add_documents_from_directory(directory_path: str, recursive: bool = True) -> Dict[str, bool]**
- Add all supported documents from a directory
- Returns dictionary mapping file paths to success status

**add_web_content(url: str, scrape_website: bool = False, max_pages: int = None) -> bool**
- Add content from a web URL or entire website
- Set scrape_website=True to crawl the entire domain

**query(question: str, top_k: int = None, similarity_threshold: float = None) -> RAGResponse**
- Query the knowledge base with a question
- Returns RAGResponse with answer, sources, and confidence

**get_knowledge_base_stats() -> Dict[str, Any]**
- Get statistics about the knowledge base
- Returns document count, index size, models used

### RAGResponse Class

```python
@dataclass
class RAGResponse:
    answer: str                    # Generated answer
    sources: List[Dict[str, Any]]  # Source documents used
    confidence: float              # Confidence score (0-1)
    metadata: Dict[str, Any]       # Additional metadata
```

## Examples

### Document Processing

```python
# Add single document
agent.add_document("research_paper.pdf")

# Add all documents from directory
results = agent.add_documents_from_directory("./documents", recursive=True)
print(f"Successfully added {sum(results.values())} documents")
```

### Web Scraping

```python
# Scrape single page
agent.add_web_content("https://example.com/article")

# Scrape entire website (with limits)
agent.add_web_content("https://docs.example.com", scrape_website=True, max_pages=50)
```

### Advanced Querying

```python
# Query with custom parameters
response = agent.query(
    "What are the key findings?",
    top_k=10,
    similarity_threshold=0.8
)

# Access detailed source information
for i, source in enumerate(response.sources):
    print(f"Source {i+1}:")
    print(f"  Score: {source['score']}")
    print(f"  Content: {source['content'][:100]}...")
    print(f"  Metadata: {source['metadata']['file_name']}")
```

### Knowledge Base Management

```python
# Get statistics
stats = agent.get_knowledge_base_stats()
print(f"Total documents: {stats['total_documents']}")
print(f"Index size: {stats['index_size']} bytes")

# Delete specific document
agent.delete_document("document_id")
```

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Documents     │    │   Web Content    │    │   Text Input    │
│   (PDF, DOCX,   │    │   (HTML, APIs)   │    │   (Direct)      │
│    PPTX, etc.)  │    │                  │    │                 │
└─────────┬───────┘    └─────────┬────────┘    └─────────┬───────┘
          │                      │                       │
          ▼                      ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Document Processors                          │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌──────────── │
│  │ PDF Processor│ │DOCX Processor│ │Web Scraper  │ │Text Processor│
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘│
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Text Chunking                               │
│              (Smart chunking with overlap)                     │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Embedding Generation                            │
│            (Sentence Transformers)                              │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                AWS OpenSearch Service                           │
│              (Vector Similarity Search)                        │
└─────────────────────┬───────────────────────────────────────────┘
                      │
          ┌───────────▼──────────┐
          │     User Query       │
          └───────────┬──────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Retrieval                                      │
│            (Top-K Similar Documents)                           │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Generation                                    │
│              (OpenAI GPT / Hugging Face)                       │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                 RAG Response                                    │
│        (Answer + Sources + Confidence)                         │
└─────────────────────────────────────────────────────────────────┘
```

## Performance Tuning

### Embedding Model Selection
- **all-MiniLM-L6-v2**: Fast, good for general use (384 dimensions)
- **all-mpnet-base-v2**: Better quality, slower (768 dimensions)
- **multi-qa-mpnet-base-dot-v1**: Optimized for Q&A tasks

### Chunking Strategy
- Adjust `max_chunk_size` and `chunk_overlap` based on your documents
- Smaller chunks: Better precision, may miss context
- Larger chunks: Better context, may reduce precision

### Retrieval Parameters
- `top_k`: Number of documents to retrieve (3-10 recommended)
- `similarity_threshold`: Filter out low-quality matches (0.6-0.8 recommended)

### OpenSearch Configuration
- Instance type: Start with t3.small, scale up based on usage
- Storage: Use gp3 for better performance
- Replicas: Add replicas for high availability

## Troubleshooting

### Common Issues

**1. OpenSearch Connection Failed**
```
Check AWS credentials, region, and endpoint configuration
Verify security group and VPC settings if using VPC
```

**2. Document Processing Errors**
```
Ensure file permissions are correct
Check if file format is supported
Verify dependencies are installed (PyPDF2, python-docx, etc.)
```

**3. Web Scraping Issues**
```
Check robots.txt compliance settings
Verify Chrome/Chromium installation for Selenium
Adjust timeout and delay settings
```

**4. Generation Errors**
```
Verify OpenAI API key or Hugging Face model availability
Check rate limits and quotas
Ensure sufficient context length for the model
```

## Development

### Running Tests
```bash
python -m pytest tests/
```

### Code Formatting
```bash
black src/
flake8 src/
```

### Type Checking
```bash
mypy src/
```

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for GPT models
- Hugging Face for transformers and embedding models
- AWS for OpenSearch Service
- The Python community for excellent libraries
