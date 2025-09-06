#!/usr/bin/env python3
"""
Basic usage example for the RAG Agent with AWS OpenSearch.

This script demonstrates how to:
1. Load configuration
2. Create a RAG agent
3. Add documents to the knowledge base
4. Query the agent
5. Get knowledge base statistics
"""

import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import load_config
from rag_agent.agent import create_rag_agent


def main():
    """Main example function."""
    print("🚀 RAG Agent Example - Basic Usage")
    print("=" * 50)
    
    # Step 1: Load configuration
    print("📁 Loading configuration...")
    try:
        config = load_config()
        print(f"✅ Configuration loaded successfully")
        print(f"   OpenSearch endpoint: {config.opensearch.endpoint[:50]}...")
        print(f"   Embedding model: {config.vector_store.embedding_model}")
        print(f"   Generation model: {config.rag_agent.generation.model}")
    except Exception as e:
        print(f"❌ Failed to load configuration: {e}")
        print("Please ensure:")
        print("1. config/config.yaml exists and is properly formatted")
        print("2. Environment variables are set (copy .env.template to .env)")
        print("3. AWS credentials are configured")
        return
    
    # Step 2: Create RAG agent
    print("\n🤖 Creating RAG agent...")
    try:
        agent = create_rag_agent(config)
        print("✅ RAG agent created successfully")
    except Exception as e:
        print(f"❌ Failed to create RAG agent: {e}")
        print("Please check your AWS OpenSearch configuration and credentials")
        return
    
    # Step 3: Get initial knowledge base statistics
    print("\n📊 Initial knowledge base statistics:")
    stats = agent.get_knowledge_base_stats()
    if 'error' not in stats:
        print(f"   Index name: {stats['index_name']}")
        print(f"   Total documents: {stats['total_documents']}")
        print(f"   Index size: {stats['index_size']} bytes")
    else:
        print(f"   Error getting stats: {stats['error']}")
    
    # Step 4: Add sample documents (if available)
    print("\n📄 Adding sample documents...")
    
    # Check for sample documents in data directory
    data_dir = Path(__file__).parent.parent / "data"
    if data_dir.exists():
        print(f"   Looking for documents in: {data_dir}")
        results = agent.add_documents_from_directory(str(data_dir))
        if results:
            successful = sum(results.values())
            total = len(results)
            print(f"   Successfully added {successful}/{total} documents")
            for file_path, success in results.items():
                status = "✅" if success else "❌"
                print(f"   {status} {Path(file_path).name}")
        else:
            print("   No supported documents found in data directory")
    else:
        print(f"   Data directory not found: {data_dir}")
        print("   Creating sample text document...")
        
        # Create a simple text document
        sample_content = """
        Artificial Intelligence (AI) and Machine Learning (ML) Overview
        
        Artificial Intelligence is a broad field of computer science focused on creating 
        systems capable of performing tasks that typically require human intelligence. 
        This includes learning, reasoning, problem-solving, perception, and language understanding.
        
        Machine Learning is a subset of AI that focuses on algorithms and statistical models 
        that enable computer systems to improve their performance on a specific task through experience.
        
        Key Types of Machine Learning:
        1. Supervised Learning - Learning with labeled examples
        2. Unsupervised Learning - Finding patterns in unlabeled data
        3. Reinforcement Learning - Learning through interaction and feedback
        
        Applications of AI/ML:
        - Natural Language Processing
        - Computer Vision
        - Speech Recognition
        - Recommendation Systems
        - Autonomous Vehicles
        - Medical Diagnosis
        """
        
        # Create data directory and sample file
        data_dir.mkdir(exist_ok=True)
        sample_file = data_dir / "ai_ml_overview.txt"
        sample_file.write_text(sample_content.strip())
        
        # Add the sample document
        success = agent.add_document(str(sample_file))
        if success:
            print("   ✅ Created and added sample AI/ML document")
        else:
            print("   ❌ Failed to add sample document")
    
    # Step 5: Add web content example (optional)
    print("\n🌐 Adding web content example...")
    web_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    try:
        success = agent.add_web_content(web_url)
        if success:
            print(f"   ✅ Successfully added content from: {web_url}")
        else:
            print(f"   ❌ Failed to add content from: {web_url}")
    except Exception as e:
        print(f"   ⚠️  Web scraping failed (this is optional): {e}")
    
    # Step 6: Updated knowledge base statistics
    print("\n📊 Updated knowledge base statistics:")
    stats = agent.get_knowledge_base_stats()
    if 'error' not in stats:
        print(f"   Total documents: {stats['total_documents']}")
        print(f"   Index size: {stats['index_size']} bytes")
    else:
        print(f"   Error getting stats: {stats['error']}")
    
    # Step 7: Interactive querying
    print("\n❓ Querying the knowledge base:")
    
    # Sample queries
    sample_queries = [
        "What is artificial intelligence?",
        "What are the types of machine learning?",
        "What are some applications of AI?",
        "How does supervised learning work?",
    ]
    
    for i, question in enumerate(sample_queries, 1):
        print(f"\n   Query {i}: {question}")
        try:
            response = agent.query(question)
            print(f"   Answer: {response.answer[:200]}{'...' if len(response.answer) > 200 else ''}")
            print(f"   Confidence: {response.confidence:.2f}")
            print(f"   Sources used: {len(response.sources)}")
            
            # Show source details for first query
            if i == 1 and response.sources:
                print(f"   First source preview: {response.sources[0]['content'][:100]}...")
                
        except Exception as e:
            print(f"   ❌ Query failed: {e}")
    
    # Step 8: Interactive mode
    print("\n🗣️  Interactive mode (type 'quit' to exit):")
    while True:
        try:
            question = input("\nEnter your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            
            if not question:
                continue
            
            print("🤔 Thinking...")
            response = agent.query(question)
            
            print(f"\n📝 Answer: {response.answer}")
            print(f"🎯 Confidence: {response.confidence:.2f}")
            print(f"📚 Sources: {len(response.sources)}")
            
            if response.sources:
                print("\n📖 Source details:")
                for i, source in enumerate(response.sources[:2], 1):  # Show first 2 sources
                    print(f"   Source {i} (Score: {source['score']:.2f}): {source['content'][:100]}...")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n✨ Example completed successfully!")
    print("You can now:")
    print("1. Add more documents using agent.add_document()")
    print("2. Add web content using agent.add_web_content()")
    print("3. Query the knowledge base using agent.query()")
    print("4. Check statistics using agent.get_knowledge_base_stats()")


if __name__ == "__main__":
    main()
