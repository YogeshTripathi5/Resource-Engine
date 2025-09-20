#!/usr/bin/env python3
"""
Test script to process a PDF file and index it in the local OpenSearch instance.
"""
import os
import sys
from pathlib import Path

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Import directly from modules without src prefix
from src.utils.config import load_config
from src.rag_agent.agent import create_rag_agent

# Use local configuration for OpenSearch
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "local_config.yaml")

def main():
    """Process a PDF file and index it in OpenSearch."""
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python test_pdf.py <path_to_pdf>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)
    
    print(f"Processing PDF file: {pdf_path}")
    
    # Load local configuration
    print(f"Loading configuration from: {CONFIG_PATH}")
    config = load_config(CONFIG_PATH)
    
    # Print OpenSearch connection details
    print(f"OpenSearch endpoint: {config.opensearch.endpoint}:{config.opensearch.port}")
    print(f"Using SSL: {config.opensearch.use_ssl}")
    
    # Create RAG agent
    print("Creating RAG agent...")
    agent = create_rag_agent(config)
    
    # Process and index the PDF
    print("Processing and indexing the PDF...")
    success = agent.add_document(pdf_path)
    
    if success:
        print("✅ PDF processed and indexed successfully!")
        
        # Get knowledge base stats
        print("\nKnowledge base statistics:")
        stats = agent.get_knowledge_base_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Test a simple query
        query = "What is this document about?"
        print(f"\nTesting query: '{query}'")
        response = agent.query(query)
        
        print(f"\nAnswer: {response.answer}")
        print(f"Confidence: {response.confidence}")
        print(f"Sources: {len(response.sources)}")
        
        # Print source snippets
        if response.sources:
            print("\nSource snippets:")
            for i, source in enumerate(response.sources, 1):
                print(f"  {i}. {source['content'][:100]}...")
    else:
        print("❌ Failed to process and index the PDF.")

if __name__ == "__main__":
    main()