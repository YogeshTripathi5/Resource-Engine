#!/usr/bin/env python3
"""
Simple test script to process a PDF file and index it in the local OpenSearch instance.
"""
import os
import sys
from pathlib import Path

# Import directly from modules
from opensearchpy import OpenSearch
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

def main():
    """Process a PDF file and index it in OpenSearch."""
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python simple_test.py <path_to_pdf>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)
    
    print(f"Processing PDF file: {pdf_path}")
    
    # OpenSearch connection settings (local)
    opensearch_config = {
        "hosts": [{"host": "localhost", "port": 9200}],
        "use_ssl": False,
        "verify_certs": False,
        "ssl_show_warn": False
    }
    
    # Connect to OpenSearch
    print(f"Connecting to OpenSearch at localhost:9200")
    try:
        client = OpenSearch(**opensearch_config)
        info = client.info()
        print(f"Successfully connected to OpenSearch: {info['version']['number']}")
    except Exception as e:
        print(f"Failed to connect to OpenSearch: {e}")
        sys.exit(1)
    
    # Create index if it doesn't exist
    index_name = "pdf_documents"
    if not client.indices.exists(index=index_name):
        print(f"Creating index: {index_name}")
        index_body = {
            "settings": {
                "index": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                }
            },
            "mappings": {
                "properties": {
                    "content": {"type": "text"},
                    "embedding": {"type": "float", "index": False},
                    "metadata": {"type": "object"}
                }
            }
        }
        client.indices.create(index=index_name, body=index_body)
    
    # Extract text from PDF
    print("Extracting text from PDF...")
    pdf_text = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            pdf_text += page.extract_text() + "\n"
        
        print(f"Extracted {len(pdf_text)} characters from {len(reader.pages)} pages")
    except Exception as e:
        print(f"Failed to extract text from PDF: {e}")
        sys.exit(1)
    
    # Generate embedding
    print("Generating embedding...")
    try:
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embedding = model.encode(pdf_text[:5000])  # Limit to first 5000 chars to avoid token limits
        print(f"Generated embedding with dimension: {len(embedding)}")
    except Exception as e:
        print(f"Failed to generate embedding: {e}")
        sys.exit(1)
    
    # Index document
    print("Indexing document in OpenSearch...")
    try:
        document = {
            "content": pdf_text,
            "embedding": embedding.tolist(),
            "metadata": {
                "filename": os.path.basename(pdf_path),
                "path": pdf_path,
                "size": os.path.getsize(pdf_path),
                "pages": len(reader.pages)
            }
        }
        
        response = client.index(
            index=index_name,
            body=document,
            refresh=True
        )
        
        print(f"Document indexed successfully with ID: {response['_id']}")
    except Exception as e:
        print(f"Failed to index document: {e}")
        sys.exit(1)
    
    # Verify document was indexed
    print("\nVerifying document was indexed...")
    try:
        count = client.count(index=index_name)
        print(f"Total documents in index: {count['count']}")
        
        # Test a simple query
        query = "What is this document about?"
        print(f"\nTesting query: '{query}'")
        
        # Generate query embedding
        query_embedding = model.encode(query).tolist()
        
        # Search using text match instead of vector search
        search_body = {
            "size": 1,
            "query": {
                "match": {
                    "content": query
                }
            }
        }
        
        search_result = client.search(
            index=index_name,
            body=search_body
        )
        
        if search_result["hits"]["hits"]:
            hit = search_result["hits"]["hits"][0]
            print(f"Found document with score: {hit['_score']}")
            print(f"Content preview: {hit['_source']['content'][:200]}...")
        else:
            print("No matching documents found")
            
    except Exception as e:
        print(f"Error during verification: {e}")
        sys.exit(1)
    
    print("\n✅ Test completed successfully!")

if __name__ == "__main__":
    main()