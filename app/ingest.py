import os
import uuid
import re
import pandas as pd
from typing import List
from .models import Chunk
from .config import CHUNK_SIZE, CHUNK_OVERLAP, UPLOAD_DIR

# LangChain Community Loaders
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import TextLoader

class LoaderFactory:
    @staticmethod
    def get_loader(source_type: str, source_path: str):
        if source_type == "web":
            return UnstructuredURLLoader(urls=[source_path])
        elif source_type == "pdf":
            return PyMuPDFLoader(source_path)
        elif source_type == "docx":
            return Docx2txtLoader(source_path)
        elif source_type == "txt":
            return TextLoader(source_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported source type: {source_type}")

def clean_text(raw_text: str) -> str:
    """
    Basic text cleaning.
    """
    if not raw_text: return ""
    text = re.sub(r'\s+', ' ', raw_text).strip()
    return text

from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_text(clean_text: str, document_id: str, filename: str) -> List[Chunk]:
    """
    Chunks text using LangChain's RecursiveCharacterTextSplitter.
    Standardized to 800 chars / 100 overlap for optimal RAG performance.
    """
    if not clean_text:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    split_texts = text_splitter.split_text(clean_text)
    chunks = []
    
    for text_chunk in split_texts:
        if len(text_chunk) < 15:
            continue
            
        chunk_id = str(uuid.uuid4())
        chunks.append(Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            filename=filename,
            page_start=1, # Metadata placeholder
            page_end=1,
            text=text_chunk
        ))
            
    return chunks

def ingest_file(file_path: str, filename: str) -> List[Chunk]:
    """
    Omni-Ingestion: Uses LoaderFactory to load and chunk files.
    """
    ext = os.path.splitext(filename)[1].lower()
    source_type = None
    
    if ext == ".pdf": source_type = "pdf"
    elif ext == ".docx": source_type = "docx"
    elif ext == ".txt" or ext == ".md": source_type = "txt"
    elif ext in [".csv", ".xlsx", ".xls"]:
        # Data files are handled by DataAnalyst agent, not VectorStore.
        print(f"Data file detected: {filename}. Skipping RAG chunking.")
        return []
    else:
        print(f"Unsupported file type: {ext}")
        return []

    try:
        loader = LoaderFactory.get_loader(source_type, file_path)
        docs = loader.load() # Returns LangChain Documents
        
        all_chunks = []
        document_id = str(uuid.uuid4())
        
        # Merge all content for better context? Or chunk per page?
        # LangChain docs usually split by page for PDF.
        # Let's clean and chunk each doc.
        
        for doc in docs:
            cleaned = clean_text(doc.page_content)
            # We assume metadata might have page number
            chunks = chunk_text(cleaned, document_id, filename)
            all_chunks.extend(chunks)
            
        return all_chunks
        
    except Exception as e:
        print(f"Ingestion failed for {filename}: {e}")
        return []

def get_file_content(file_path: str) -> str:
    """
    Reads the full text content of a file without chunking.
    Used for Full-Context Mode.
    """
    ext = os.path.splitext(file_path)[1].lower()
    source_type = None
    
    if ext == ".pdf": source_type = "pdf"
    elif ext == ".docx": source_type = "docx"
    elif ext == ".txt" or ext == ".md": source_type = "txt"
    elif ext in [".csv", ".xlsx", ".xls"]: source_type = "data"
    else: return "" # Unsupported
    
    try:
        if source_type == "data":
             if ext == ".csv":
                 df = pd.read_csv(file_path)
             else:
                 df = pd.read_excel(file_path)
             # Convert to markdown for LLM readability
             return df.to_markdown(index=False)

        loader = LoaderFactory.get_loader(source_type, file_path)
        docs = loader.load()
        # Merge all pages/sections into one big string
        full_text = "\n\n".join([d.page_content for d in docs])
        return clean_text(full_text)
    except Exception as e:
        print(f"Full text reading failed for {file_path}: {e}")
        return ""

def ingest_url(url: str) -> List[Chunk]:
    """
    Ingests content from a URL using UnstructuredURLLoader.
    """
    """
    Ingests content from a URL using custom scraping (Result is cleaner & more reliable than Unstructured).
    """
    import requests
    from bs4 import BeautifulSoup
    
    try:
        # Use headers to mimic browser (Fixes W3Schools blocking)
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Cleanup
        for script in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            script.decompose()
            
        text = soup.get_text(separator=' ', strip=True)
        cleaned_text = clean_text(text)
        
        # Check if empty
        if len(cleaned_text) < 50:
             print(f"URL Content too short or empty: {url}")
             return []

        document_id = str(uuid.uuid4())
        filename = f"URL_{url}" # Keep full URL for reference
        
        return chunk_text(cleaned_text, document_id, filename)

    except Exception as e:
        print(f"URL Ingestion custom failed: {e}")
        return []

# Legacy support if needed, but we replaced ingest_text with explicit URL handler or file handler
def ingest_text(text: str, filename: str) -> List[Chunk]:
    return chunk_text(clean_text(text), str(uuid.uuid4()), filename)
