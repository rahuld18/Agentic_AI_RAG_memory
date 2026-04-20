"""
Ingestion Module for RAG

This module is responsible for the "Ingestion" step of the RAG pipeline.
It loads raw documents (Text, PDFs), splits them into manageable chunks, 
generates numerical embeddings for each chunk, and saves them to a local Vector Database (FAISS).
"""

import os

# IMPORT EXPLANATION: langchain_community.document_loaders
# Document Loaders are responsible for reading data from various sources and converting 
# them into LangChain 'Document' objects (which consist of page_content and metadata).
# PyPDFLoader: Specifically reads text from PDF files.
# TextLoader: Reads standard .txt files.
# DirectoryLoader: A powerful utility that scans a directory and uses a specific loader 
# for all files matching a glob pattern (e.g., all *.txt files).
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader

# IMPORT EXPLANATION: langchain_text_splitters
# RecursiveCharacterTextSplitter is the recommended way to split text. It tries to split 
# text hierarchically (by double newline, then single newline, then space) to keep paragraphs 
# and sentences together as much as possible, rather than cutting a word in half.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# IMPORT EXPLANATION: langchain_huggingface
# We use HuggingFaceEmbeddings to generate embeddings locally on our machine. This is free 
# and completely private, unlike sending data to OpenAI/Google to get embeddings.
from langchain_huggingface import HuggingFaceEmbeddings

# IMPORT EXPLANATION: langchain_community.vectorstores
# FAISS (Facebook AI Similarity Search) is an efficient, open-source library for searching 
# through high-dimensional vectors. It acts as our local Vector Database.
from langchain_community.vectorstores import FAISS

# ==========================================
# CONSTANTS & CONFIGURATION
# ==========================================
# DATA_DIR: The folder where we place our raw knowledge files.
DATA_DIR = "docs"
# FAISS_INDEX_PATH: The local folder where the generated vector database will be saved.
FAISS_INDEX_PATH = "faiss_index"

# ==========================================
# EDUCATIONAL NOTES: What is Ingestion?
# ==========================================
"""
Ingestion is the fundamental first step of RAG (Retrieval-Augmented Generation).
We can't just send 10 entire PDFs to the LLM at once because:
1. LLMs have a token limit (context window) - they can only read so much at once.
2. It's expensive (if using paid APIs) to send massive amounts of text on every request.
3. Information overload: Too much irrelevant text confuses the LLM and degrades accuracy.

Solution: We break our documents into smaller "chunks", turn those chunks into "vectors" 
(mathematical representations of meaning), and save them in a Vector Database. When a question 
is asked later, we only pull the 3 or 4 chunks that are mathematically most relevant.
"""

def generate_sample_data():
    """Generates sample knowledge files if the docs directory doesn't exist."""
    # Check if the directory already exists
    if not os.path.exists(DATA_DIR):
        print(f"Creating sample data directory: {DATA_DIR}")
        os.makedirs(DATA_DIR)
        
        sample_txt = os.path.join(DATA_DIR, "company_policy.txt")
        # Write some fake company data to test our RAG system
        with open(sample_txt, "w") as f:
            f.write(
                "INTERNAL MEMO - TechCorp 2026\n"
                "1. Remote Work: TechCorp allows employees to work remotely up to 4 days a week. monday and friday,wedneday are mandatory in-office core days.\n"
                "2. Budget: The Q3 marketing budget was increased from $4M to $5.5M because of the successful AI RAG Agent campaign launch.\n"
                "3. Secret Project: Project 'toilet' is scheduled to release in late 2026. Only Level 4 personnel can access its repository.\n"
            )
        print("Sample data generated!")
    else:
        print(f"Data directory '{DATA_DIR}' already exists.")

def load_documents():
    """
    Loads text and PDF files from the DATA_DIR.
    """
    # Initialize the loaders. We tell the DirectoryLoader what folder to look at,
    # what files to match (*.txt or *.pdf), and which underlying loader to use for each file.
    text_loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    
    docs = []
    # .load() returns a list of Document objects.
    docs.extend(text_loader.load())
    
    # We use a try-except block here because parsing PDFs is notoriously fragile.
    # If a PDF is corrupted or requires a password, the whole script would crash.
    try:
        docs.extend(pdf_loader.load())
    except Exception as e:
        print(f"Warning: Could not load some PDFs. Ensure you have proper PDFs inside the folder. Error: {e}")
        
    print(f"Loaded {len(docs)} documents.")
    return docs

def split_text(documents):
    """
    Splits the large documents into smaller semantic chunks.
    
    Why chunking?
    We use RecursiveCharacterTextSplitter because it tries to split primarily 
    on paragraphs, then sentences, then words. This preserves the "meaning" 
    better than arbitrarily slicing text every N characters.
    
    Why overlap?
    Consider this sentence: "The cat sat on the mat. It ate a mouse."
    If chunk 1 gets split at "The cat sat on the", and chunk 2 gets 
    "mat. It ate a mouse." ... if we retrieve chunk 1, we miss the context of "mat".
    Overlap ensures chunk 2 starts slightly before chunk 1 ends, providing a buffer of context.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # Maximum size of an individual chunk (in characters)
        chunk_overlap=50,   # How many characters to "rewind" and duplicate between chunks
        length_function=len # How to measure length (standard python 'len' function)
    )
    
    # This function takes our raw documents and chops them up.
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.", chunks)
    return chunks

def build_vector_store():
    """
    The orchestrator function for the ingestion pipeline.
    """
    # Step 0: Ensure we have data
    generate_sample_data()
    
    # Step 1: Load the raw text from disk
    documents = load_documents()
    if not documents:
         print("No documents found to index.")
         return
    
    # Step 2: Chop texts into chunks
    chunks = split_text(documents)
    
    # Step 3: Create Embeddings
    # Embeddings convert text into a high dimensional vector (an array of floats).
    # Sentences with similar semantic meanings will be geometrically closer in this vector space.
    # "all-MiniLM-L6-v2" is a highly efficient model for general semantic search.
    print("Loading embedding model (this may take a minute on the first run as it downloads)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Step 4: Save to Vector Store (FAISS - Facebook AI Similarity Search)
    # FAISS takes those vectors and builds a highly optimized index so we can search millions
    # of vectors in milliseconds.
    print("Building FAISS vector database...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Step 5: Persist locally to disk
    # Because FAISS is local, we just save the compiled index to a folder.
    # We will load this exact folder later in our chat_agent.py.
    vector_store.save_local(FAISS_INDEX_PATH)
    print(f"Vector Database successfully saved to '{FAISS_INDEX_PATH}'!")

if __name__ == "__main__":
    build_vector_store()
