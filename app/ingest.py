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

def ingest_github_repo(url: str) -> List[Chunk]:
    """
    GitHub Smart Mode: Fetches Repo Metadata, README, Structure, and Key Files without cloning.
    """
    import requests
    import base64
    
    # Parse URL: https://github.com/owner/repo
    parts = url.rstrip('/').split('/')
    if len(parts) < 5:
        return []
        
    owner, repo = parts[3], parts[4]
    api_base = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {"Accept": "application/vnd.github.v3+json"}
    
    # Optional: Use token if available to increase rate limit
    github_token = os.environ.get("GITHUB_TOKEN")
    if github_token:
        headers["Authorization"] = f"token {github_token}"
        
    chunks = []
    document_id = str(uuid.uuid4())
    filename = f"GitHub_{owner}_{repo}"
    
    try:
        # 1. Fetch Metadata
        meta_res = requests.get(api_base, headers=headers)
        if meta_res.status_code == 200:
            meta = meta_res.json()
            meta_text = f"Repository: {owner}/{repo}\nDescription: {meta.get('description', '')}\nStars: {meta.get('stargazers_count')}\nTopics: {', '.join(meta.get('topics', []))}"
            chunks.extend(chunk_text(meta_text, document_id, filename + "_Metadata"))
            
        # 2. Fetch README
        readme_res = requests.get(f"{api_base}/readme", headers=headers)
        if readme_res.status_code == 200:
            readme_data = readme_res.json()
            content = base64.b64decode(readme_data['content']).decode('utf-8')
            chunks.extend(chunk_text(content, document_id, filename + "_README"))
            
        # 3. Fetch Root Tree (Structure & Important files)
        tree_res = requests.get(f"{api_base}/git/trees/HEAD?recursive=1", headers=headers)
        if tree_res.status_code == 200:
            tree_data = tree_res.json()
            paths = [item['path'] for item in tree_data.get('tree', [])]
            
            # Map out structure
            structure_text = "Repository Structure:\n" + "\n".join(paths[:500]) # Cap to 500 files
            chunks.extend(chunk_text(structure_text, document_id, filename + "_Structure"))
            
            # Key files to fetch content for
            key_files = ["requirements.txt", "package.json", "pyproject.toml", "setup.py", "dockerfile"]
            
            for item in tree_data.get('tree', []):
                path = item['path'].lower()
                # Check if it's a key file or in docs/
                is_key = any(path.endswith(kf) for kf in key_files)
                is_doc = path.startswith("docs/") and path.endswith(".md")
                
                if (is_key or is_doc) and item['type'] == 'blob':
                    file_res = requests.get(item['url'], headers=headers)
                    if file_res.status_code == 200:
                        file_data = file_res.json()
                        try:
                            f_content = base64.b64decode(file_data['content']).decode('utf-8')
                            chunks.extend(chunk_text(f_content, document_id, f"{filename}_{item['path']}"))
                        except:
                            pass # Skip non-utf8 files
                            
        return chunks
    except Exception as e:
        print(f"GitHub Smart Mode failed: {e}")
        return chunks

def ingest_url(url: str) -> List[Chunk]:
    """
    Ingests content from a URL using custom scraping, or GitHub Smart Mode if it's a GitHub URL.
    """
    if "github.com" in url:
        return ingest_github_repo(url)
        
    import requests
    from bs4 import BeautifulSoup
    
    try:
        # Use headers to mimic browser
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
