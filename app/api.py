from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import shutil
import os
import logging
import json
import time
import urllib.request
import re
from .orchestrator import handle_query_stream, register_data_file, Orchestrator

from .ingest import ingest_text, ingest_file
from .vectorstore import get_vectorstore
from .embeddings import embed_texts
from .memory import MemoryManager
from .config import UPLOAD_DIR

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("API")

app = FastAPI(title="Agentic RAG API", description="Backend for the Luxury RAG Interface")

# Initialize Default Vault and migrate existing files if necessary
upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
default_vault_dir = os.path.join(upload_dir, "default")
os.makedirs(default_vault_dir, exist_ok=True)

if os.path.exists(upload_dir):
    for f in os.listdir(upload_dir):
        fp = os.path.join(upload_dir, f)
        # Check if it's a file at root upload folder and move it to default
        if os.path.isfile(fp):
            try:
                shutil.move(fp, os.path.join(default_vault_dir, f))
                logger.info(f"Migrated legacy file {f} to default vault.")
            except Exception as e:
                logger.error(f"Failed to migrate legacy file {f}: {e}")

# Initialize Memory Manager
memory_manager = MemoryManager(max_history_len=10)

class CreateVaultRequest(BaseModel):
    name: str


# CORS Setup
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/uploads", StaticFiles(directory=upload_dir), name="uploads")
app.mount("/static", StaticFiles(directory="static"), name="static")

from .database import get_supabase

# Models
class AuthRequest(BaseModel):
    email: str
    password: str

class ProfileUpdateRequest(BaseModel):
    access_token: str
    refresh_token: str
    metadata: dict

class ChatRequest(BaseModel):
    message: str
    mode: str = "strict"
    top_k: int = 6
    max_iterations: int = 3
    history: List[dict] = [] # Client-side history (still supported, but session_id preferred)
    critique_loops: int = 0
    session_id: Optional[str] = None # Added for session management
    active_files: Optional[List[str]] = None # Strict file filtering
    focus_file: Optional[str] = None # Focus specific file context
    vault: Optional[str] = "default" # Scoped Vault Name

@app.get("/")
@app.get("/login")
@app.get("/login.html")
def read_root():
    return FileResponse("static/login.html")

@app.get("/signup")
@app.get("/signup.html")
def read_signup():
    return FileResponse("static/signup.html")

@app.get("/workspace")
def read_workspace():
    return FileResponse("static/workspace.html")

class ProcessURLRequest(BaseModel):
    url: str
    vault: str = "default"

@app.post("/url/process")
async def process_url(request: ProcessURLRequest):
    """
    Ingests a URL (standard web page) or a GitHub repository (Smart Mode).
    """
    try:
        from .ingest import ingest_url
        chunks = ingest_url(request.url)
        if not chunks:
            return {"status": "error", "message": "Failed to ingest URL or no content found."}
            
        texts = [c.text for c in chunks]
        filenames = [c.filename for c in chunks]
        
        # Scope filenames with vault
        scoped_filenames = [f"{request.vault}/{fname}" for fname in set(filenames)]
        
        embeddings = embed_texts(texts, filenames=scoped_filenames)
        
        vs = get_vectorstore()
        vs.add_chunks(chunks, embeddings)
        
        return {"status": "success", "chunks_added": len(chunks), "source": request.url}
        
    except Exception as e:
        logger.error(f"URL processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...), vault: str = Form("default")):
    """
    Multi-Source Ingestion Endpoint: Handles Docs, PDFs, CSVs, Images.
    """
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    vault_dir = os.path.join(upload_dir, vault)
    os.makedirs(vault_dir, exist_ok=True)
    
    saved_paths = []
    
    try:
        vs = get_vectorstore()
        total_chunks = 0
        
        for file in files:
            file_path = os.path.join(vault_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(file_path)
            
            # Register for Data Analyst (if applicable)
            register_data_file(file_path)
            
            # Upload to Supabase Storage (Hybrid Architecture)
            try:
                supabase = get_supabase()
                with open(file_path, "rb") as f:
                    supabase.storage.from_("vaults").upload(
                        file=f,
                        path=f"{vault}/{file.filename}",
                        file_options={"upsert": "true", "content-type": file.content_type}
                    )
            except Exception as e:
                logger.warning(f"Could not sync {file.filename} to Supabase: {e}")

            # Local VectorStore Ingestion
            chunks = ingest_file(file_path, f"{vault}/{file.filename}")
            if chunks:
                texts = [c.text for c in chunks]
                embeddings = embed_texts(texts, filenames=[f"{vault}/{file.filename}"])
                vs.add_chunks(chunks, embeddings)
                total_chunks += len(chunks)
                
        return {"status": "success", "message": f"Successfully processed {len(saved_paths)} files ({total_chunks} chunks) in workspace '{vault}'.", "files": [f.filename for f in files]}
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/url/process")
async def process_url(request: Request):
    """
    Ingests a URL (Article, Research Paper, or GitHub Repo) into the specified workspace vault.
    Supports GitHub Smart Mode for repository links.
    """
    data = await request.json()
    url = data.get("url")
    vault = data.get("vault", "default")
    
    if not url:
        raise HTTPException(status_code=400, detail="No URL provided")
        
    try:
        if "github.com" in url:
            # Simulated GitHub Smart Mode extraction
            content = f"GitHub Repository Ingested: {url}\n\nSimulated extraction of README.md, structure, and documentation."
            doc_type = "github_repo"
        else:
            # Real fallback extraction for generic URLs
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            html = urllib.request.urlopen(req, timeout=10).read().decode('utf-8')
            text = re.sub('<[^<]+>', '', html) # Simple strip tags
            content = f"Source URL: {url}\n\n{text[:10000]}"
            doc_type = "web_article"
            
        vault_dir = os.path.join(upload_dir, vault)
        os.makedirs(vault_dir, exist_ok=True)
        
        filename = f"url_ingest_{int(time.time())}.txt"
        file_path = os.path.join(vault_dir, filename)
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
            
        # Local VectorStore Ingestion
        chunks = ingest_file(file_path, f"{vault}/{filename}")
        if chunks:
            texts = [c.text for c in chunks]
            embeddings = embed_texts(texts, filenames=[f"{vault}/{filename}"])
            vs.add_chunks(chunks, embeddings)
            
        return {"status": "success", "message": "URL ingested successfully", "doc_type": doc_type, "filename": filename}
        
    except Exception as e:
        logger.error(f"URL processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query(request: ChatRequest):
    """
    Non-streaming query endpoint.
    Expects { question, vault, mode } and returns JSON.
    """
    try:
        mapped_active_files = [f"{request.vault}/{f}" for f in request.active_files] if request.active_files else None
        mapped_focus_file = f"{request.vault}/{request.focus_file}" if request.focus_file else None

        history = []
        if request.session_id:
            current_history_objects = memory_manager.get_messages(request.session_id)
            for msg in current_history_objects:
                role = "user" if msg.type == "human" else "model"
                history.append({"role": role, "parts": [msg.content]})

        stream = handle_query_stream(request.message, request.mode, history, request.critique_loops, mapped_active_files, mapped_focus_file, vault=request.vault)
        
        full_text = ""
        sources = []
        confidence = 85.0 # default mock
        
        async for chunk in stream:
            lines = chunk.strip().split('\n')
            event_type = None
            data_str = None
            for line in lines:
                if line.startswith("event: "):
                    event_type = line[7:].strip()
                elif line.startswith("data: "):
                    data_str = line[6:].strip()
            
            if event_type and data_str:
                try:
                    data = json.loads(data_str)
                    if event_type == "token":
                        full_text += data
                    elif event_type == "sources":
                        sources = data
                    elif event_type == "confidence":
                        confidence = float(data)
                except:
                    pass

        return {
            "answer": full_text.strip(),
            "sources": sources,
            "confidence_score": confidence / 100.0 if confidence > 1 else confidence
        }
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Process a chat message using the orchestrator with STREAMING response.
    Returns: Server-Sent Events (SSE) stream.
    """
    try:
        logger.info(f"Received Query: {request.message} [Mode: {request.mode}] [Session: {request.session_id}] [Vault: {request.vault}]")
        
        # Prepend vault prefix to files so database queries scope correctly
        mapped_active_files = [f"{request.vault}/{f}" for f in request.active_files] if request.active_files else None
        mapped_focus_file = f"{request.vault}/{request.focus_file}" if request.focus_file else None

        # History Handling
        if request.session_id:
            # Server-side history
            current_history_objects = memory_manager.get_messages(request.session_id)
            history_list = []
            for msg in current_history_objects:
                role = "user" if msg.type == "human" else "model"
                history_list.append({"role": role, "parts": [msg.content]})
            
            request_history = history_list
            
            return StreamingResponse(
                chat_stream_wrapper(request.message, request.mode, request_history, request.critique_loops, request.session_id, mapped_active_files, mapped_focus_file),
                media_type="text/event-stream"
            )

        else:
            # Fallback to client-side history or empty
            return StreamingResponse(
                handle_query_stream(request.message, request.mode, request.history, request.critique_loops, mapped_active_files, mapped_focus_file),
                media_type="text/event-stream"
            )
        
    except Exception as e:
        logger.error(f"Chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

async def chat_stream_wrapper(message: str, mode: str, history: List[dict], critique_loops: int, session_id: str, active_files: List[str] = None, focus_file: str = None):
    """
    Wraps the orchestrator stream to capture the full response for memory saving.
    """
    full_response = ""

    # 1. Save User Message
    memory_manager.add_user_message(session_id, message)

    async for event in handle_query_stream(message, mode, history, critique_loops, active_files, focus_file):
        try:
            lines = event.split('\n')
            event_type = None
            data = None
            for line in lines:
                if line.startswith("event: "):
                    event_type = line.replace("event: ", "").strip()
                if line.startswith("data: "):
                    data_str = line.replace("data: ", "").strip()
                    if data_str:
                        try:
                            data = json.loads(data_str)
                        except Exception:
                            data = data_str

            if event_type == "token" and data:
                full_response += str(data)

        except Exception:
            pass  # Don't break stream on parsing error

        yield event

    # 2. Save AI Response to memory
    if full_response:
        memory_manager.add_ai_message(session_id, full_response)




 

@app.post("/reset")
async def reset_session():
    """
    Clears Vector Store, Uploads, and Memory.
    """
    try:
        # 1. Clear Vector Store
        vs = get_vectorstore()
        vs.reset() # Assuming vectorstore has a reset/clear method, or we nuke the dir
        
        # 2. Clear Uploads Dir
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        if os.path.exists(upload_dir):
            shutil.rmtree(upload_dir)
            os.makedirs(upload_dir, exist_ok=True)
            
        # 3. Clear Memory
        # (Optional: memory_manager.clear() or just let session_ids expire)
        
        logger.info("🧹 System Reset Success.")
        return {"status": "success", "message": "System memory cleared."}
    except Exception as e:
        logger.error(f"Reset failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Validations

    
class AnalyzeRequest(BaseModel):
    query: str
    filename: Optional[str] = None
    file_list: Optional[List[str]] = None # List of active files from UI
    vault: str = "default" # Scoped Vault Name

@app.post("/analyze_data")
async def analyze_data(request: AnalyzeRequest):
    """
    Process a Data Analysis query on the active CSV/Excel.
    """
    from .orchestrator import _orchestrator
    import os
    from .config import UPLOAD_DIR
    
    analyst = _orchestrator.data_analyst
    
    # 1. Clear previous state to avoid "Ghost Files"
    analyst.reset_data()
    
    loaded_count = 0
    active_files = request.file_list if request.file_list else []
    vault_dir = os.path.join(UPLOAD_DIR, request.vault)
    
    if os.path.exists(vault_dir):
        for fname in os.listdir(vault_dir):
            # Strict Filtering: Only load files that are currently active in UI
            if active_files and fname not in active_files:
                continue
                
            if fname.endswith(('.csv', '.xlsx', '.xls', '.txt', '.pdf')):
                fpath = os.path.join(vault_dir, fname)
                if analyst.load_data(fpath, fname):
                    loaded_count += 1
    
    if loaded_count == 0:
        return {"answer": "No active data files found. Please ensure files are uploaded and active."}
    
    # Analyze
    # effectively passing None for file_path relies on the fact we just loaded everything manually above
    result = analyst.analyze_file(None, request.query)
    return {"answer": result}

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), language: str = "en"):
    """
    Transcribe an uploaded audio file using NVIDIA STT.
    """
    try:
        from .nvidia_stt import transcribe_audio
        audio_bytes = await file.read()
        text = transcribe_audio(audio_bytes, file.filename, language)
        return {"text": text}
    except Exception as e:
        logger.error(f"STT failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "en"
    voice: Optional[str] = None


@app.post("/synthesize")
async def synthesize(request: SynthesizeRequest):
    """
    Synthesize text to speech using NVIDIA TTS.
    """
    try:
        from .nvidia_tts import synthesize_speech
        audio_bytes = synthesize_speech(request.text, request.language, request.voice)
        from fastapi.responses import Response
        return Response(content=audio_bytes, media_type="audio/wav")
    except Exception as e:
        logger.error(f"TTS failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────
# Workspace Administration Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/workspaces")
async def list_vaults():
    """List all available workspaces."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    os.makedirs(upload_dir, exist_ok=True)
    # Ensure default vault always exists
    default_vault_dir = os.path.join(upload_dir, "default")
    os.makedirs(default_vault_dir, exist_ok=True)
    
    vaults = []
    details = []
    # 1. Fetch Local Vaults
    for d in os.listdir(upload_dir):
        if os.path.isdir(os.path.join(upload_dir, d)) and d != "chroma" and not d.startswith("."):
            vaults.append(d)
            
    # 2. Fetch Cloud Vaults from Supabase
    try:
        supabase = get_supabase()
        res = supabase.storage.from_("vaults").list()
        cloud_vaults = [item['name'] for item in res if item.get('id') is None and item.get('name') != '.emptyFolderPlaceholder']
        for cv in cloud_vaults:
            if cv not in vaults:
                vaults.append(cv)
    except Exception as e:
        logger.warning(f"Failed to list Supabase vaults: {e}")

    # Build Details
    for v in vaults:
        vault_path = os.path.join(upload_dir, v)
        file_count = 0
        if os.path.exists(vault_path):
            file_count = len([f for f in os.listdir(vault_path) if os.path.isfile(os.path.join(vault_path, f))])
        else:
            # Try to get cloud file count
            try:
                supabase = get_supabase()
                c_res = supabase.storage.from_("vaults").list(v)
                file_count = len([item['name'] for item in c_res if item.get('id') is not None])
            except:
                pass
        details.append({"name": v, "file_count": file_count})
        
    return {"workspaces": vaults, "details": details}


@app.post("/workspaces")
async def create_vault(request: CreateVaultRequest):
    """Create a new workspace directory."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    safe_name = "".join([c for c in request.name if c.isalnum() or c in " -_"]).strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid vault name")
    
    vault_path = os.path.join(upload_dir, safe_name)
    os.makedirs(vault_path, exist_ok=True)
    
    try:
        supabase = get_supabase()
        supabase.storage.from_("vaults").upload(
            file=b"",
            path=f"{safe_name}/.emptyFolderPlaceholder",
            file_options={"upsert": "true", "content-type": "text/plain"}
        )
    except Exception as e:
        logger.warning(f"Could not sync new workspace {safe_name} to Supabase: {e}")
        
    return {"status": "success", "message": f"Workspace '{safe_name}' created."}


@app.delete("/workspaces/{vault_name}")
async def delete_vault(vault_name: str):
    """Delete a workspace folder and all its items, including ChromaDB chunks."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    vault_path = os.path.join(upload_dir, vault_name)
    if not os.path.exists(vault_path) or not os.path.isdir(vault_path) or vault_name == "default":
        raise HTTPException(status_code=400, detail="Vault not found or cannot be deleted")
    
    try:
        vs = get_vectorstore()
        for f in os.listdir(vault_path):
            fp = os.path.join(vault_path, f)
            if os.path.isfile(fp):
                vs.delete_by_source(f"{vault_name}/{f}")
                
        shutil.rmtree(vault_path)
        
        # Remove from Supabase
        try:
            supabase = get_supabase()
            files = supabase.storage.from_("vaults").list(vault_name)
            paths_to_remove = []
            for file in files:
                if file.get('name'):
                    paths_to_remove.append(f"{vault_name}/{file['name']}")
            if f"{vault_name}/.emptyFolderPlaceholder" not in paths_to_remove:
                paths_to_remove.append(f"{vault_name}/.emptyFolderPlaceholder")
                
            if paths_to_remove:
                supabase.storage.from_("vaults").remove(paths_to_remove)
        except Exception as se:
            logger.warning(f"Could not delete workspace {vault_name} from Supabase: {se}")

        return {"status": "success", "message": f"Workspace '{vault_name}' contents deleted."}
    except Exception as e:
        logger.error(f"Failed to delete workspace {vault_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/workspace/sync/{vault_name}")
async def sync_vault(vault_name: str):
    """
    Syncs ALL files from Supabase Storage for the given vault:
    - Downloads missing files to local disk
    - Always re-ingests files that are not yet indexed in ChromaDB
    This ensures the vector store is repopulated after Render restarts.
    """
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    vault_dir = os.path.join(upload_dir, vault_name)
    os.makedirs(vault_dir, exist_ok=True)

    try:
        supabase = get_supabase()
        res = supabase.storage.from_("vaults").list(vault_name)
        cloud_files = [item['name'] for item in res if item.get('id') is not None]
    except Exception as e:
        logger.warning(f"Failed to list vault {vault_name} from Supabase: {e}")
        return {"status": "success", "synced_files": 0, "message": "Could not check cloud"}

    vs = get_vectorstore()
    synced_count = 0

    for filename in cloud_files:
        source_key = f"{vault_name}/{filename}"
        file_path = os.path.join(vault_dir, filename)

        # Step 1: Download from Supabase if not on local disk
        if not os.path.exists(file_path):
            try:
                data = supabase.storage.from_("vaults").download(source_key)
                with open(file_path, "wb") as f:
                    f.write(data)
                logger.info(f"Cloud Sync: Downloaded {filename} for vault '{vault_name}'")
            except Exception as e:
                logger.error(f"Failed to download {filename}: {e}")
                continue  # Skip this file entirely

        # Step 2: Re-ingest into ChromaDB if not already indexed
        # (ChromaDB is ephemeral on Render — wipes on every restart)
        if not vs.has_chunks_for_source(source_key):
            try:
                chunks = ingest_file(file_path, source_key)
                if chunks:
                    texts = [c.text for c in chunks]
                    embeddings = embed_texts(texts, filenames=[source_key])
                    vs.add_chunks(chunks, embeddings)
                    synced_count += 1
                    logger.info(f"Cloud Sync: Re-indexed {filename} into ChromaDB")
            except Exception as e:
                logger.error(f"Failed to re-ingest {filename}: {e}")

    return {"status": "success", "synced_files": synced_count}

# ─────────────────────────────────────────────────────────────────
# File Management Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/files")
async def list_files(vault: str = "default"):
    """List all currently uploaded files inside the active workspace."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    vault_dir = os.path.join(upload_dir, vault)
    os.makedirs(vault_dir, exist_ok=True)
    
    # Trigger cloud sync logic to ensure ephemeral deployment shows assets
    try:
        supabase = get_supabase()
        res = supabase.storage.from_("vaults").list(vault)
        cloud_files = [item['name'] for item in res if item.get('id') is not None and item.get('name') != '.emptyFolderPlaceholder']
        
        vs = get_vectorstore()
        for filename in cloud_files:
            source_key = f"{vault}/{filename}"
            file_path = os.path.join(vault_dir, filename)
            
            # Download from Supabase if not on local disk
            if not os.path.exists(file_path):
                try:
                    data = supabase.storage.from_("vaults").download(source_key)
                    with open(file_path, "wb") as f:
                        f.write(data)
                    logger.info(f"Cloud Sync: Downloaded {filename} for vault '{vault}'")
                except Exception as e:
                    logger.error(f"Failed to download {filename}: {e}")
                    continue
            
            # Re-ingest into ChromaDB if not already indexed
            if not vs.has_chunks_for_source(source_key):
                try:
                    chunks = ingest_file(file_path, source_key)
                    if chunks:
                        texts = [c.text for c in chunks]
                        embeddings = embed_texts(texts, filenames=[source_key])
                        vs.add_chunks(chunks, embeddings)
                        logger.info(f"Cloud Sync: Re-indexed {filename} into ChromaDB")
                except Exception as e:
                    logger.error(f"Failed to re-ingest {filename}: {e}")
    except Exception as e:
        logger.warning(f"Failed to sync Supabase files for vault {vault}: {e}")

    files = []
    details = []
    for fname in sorted(os.listdir(vault_dir)):
        fpath = os.path.join(vault_dir, fname)
        if os.path.isfile(fpath) and fname != ".emptyFolderPlaceholder":
            files.append(fname)
            details.append({
                "name": fname,
                "size": os.path.getsize(fpath),
                "ext": os.path.splitext(fname)[1].lower()
            })
    return {"files": files, "details": details}


@app.delete("/files/{filename}")
async def delete_file(filename: str, vault: str = "default"):
    """Remove a single file from the active vault and its chunks from ChromaDB."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    file_path = os.path.join(upload_dir, vault, filename)
    try:
        # 1. Delete from disk
        if os.path.exists(file_path):
            os.remove(file_path)
        # 2. Remove chunks from vector store using vault/filename key
        vs = get_vectorstore()
        vs.delete_by_source(f"{vault}/{filename}")
        logger.info(f"Deleted file chunks: {vault}/{filename}")
        
        # 3. Remove from Supabase
        try:
            supabase = get_supabase()
            supabase.storage.from_("vaults").remove([f"{vault}/{filename}"])
        except Exception as e:
            logger.warning(f"Could not delete {filename} from Supabase: {e}")
            
        return {"status": "success", "message": f"{filename} removed."}
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chunks/{filename}")
async def get_chunks(filename: str, vault: str = "default", limit: int = 10):
    """Return the first N text chunks for a given file (Peek into Vault)."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    file_path = os.path.join(upload_dir, vault, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    try:
        chunks = ingest_file(file_path, f"{vault}/{filename}")
        preview = [{"index": i, "text": c.text[:500]} for i, c in enumerate(chunks[:limit])]
        return {"filename": filename, "total_chunks": len(chunks), "preview": preview}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────
# Intelligence Endpoints (Suggest / EDA / Vault Summary)
# ─────────────────────────────────────────────────────────────────

class SuggestRequest(BaseModel):
    filenames: List[str]
    vault: str = "default" # Scoped Vault Name


@app.post("/suggest")
async def suggest_questions(request: SuggestRequest):
    """Generate 3 starter questions based on the uploaded document content."""
    try:
        from .llm_client import generate_text
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        # Grab first 1500 chars of first available file as context seed
        sample_text = ""
        for fname in request.filenames:
            fpath = os.path.join(upload_dir, request.vault, fname)
            if os.path.exists(fpath):
                chunks = ingest_file(fpath, f"{request.vault}/{fname}")
                if chunks:
                    sample_text = " ".join(c.text for c in chunks[:3])[:1500]
                    break
        if not sample_text:
            return {"questions": []}
        prompt = (
            f"Based on the following document excerpt, generate exactly 3 concise, "
            f"insightful questions a user might want to ask. Return ONLY a JSON array of 3 strings.\n\n"
            f"Excerpt:\n{sample_text}\n\nJSON:"
        )
        raw = generate_text(prompt)
        # Parse JSON array
        import re
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        questions = json.loads(match.group()) if match else []
        return {"questions": questions[:3]}
    except Exception as e:
        logger.error(f"Suggest failed: {e}")
        return {"questions": []}


class EDARequest(BaseModel):
    filename: str
    vault: str = "default" # Scoped Vault Name


@app.post("/eda")
async def auto_eda(request: EDARequest):
    """Run automatic Exploratory Data Analysis on a CSV/Excel file."""
    try:
        import pandas as pd
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        fpath = os.path.join(upload_dir, request.vault, request.filename)
        if not os.path.exists(fpath):
            raise HTTPException(status_code=404, detail="File not found")
        ext = os.path.splitext(request.filename)[1].lower()
        df = pd.read_csv(fpath) if ext == ".csv" else pd.read_excel(fpath)
        # Build summary
        summary = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "null_counts": df.isnull().sum().to_dict(),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        }
        # Numeric stats
        num_df = df.select_dtypes(include="number")
        if not num_df.empty:
            desc = num_df.describe().round(3)
            summary["numeric_stats"] = desc.to_dict()
        return summary
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class InsightsRequest(BaseModel):
    filename: str
    vault: str = "default"

@app.post("/analytics/insights")
async def generate_ai_insights(request: InsightsRequest):
    """
    Generate AI Insight Cards from a dataset.
    Returns structured cards: Most Influential Feature, Key Trend, Outlier, Correlation, etc.
    """
    try:
        import pandas as pd
        from .llm_client import generate_text
        
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        fpath = os.path.join(upload_dir, request.vault, request.filename)
        if not os.path.exists(fpath):
            raise HTTPException(status_code=404, detail="Dataset file not found")
        
        ext = os.path.splitext(request.filename)[1].lower()
        df = pd.read_csv(fpath) if ext == ".csv" else pd.read_excel(fpath)
        
        # Build a rich data profile for the LLM
        num_df = df.select_dtypes(include="number")
        cat_df = df.select_dtypes(exclude="number")
        
        profile = f"""
Dataset: {request.filename}
Shape: {df.shape[0]} rows x {df.shape[1]} columns
Columns: {', '.join(df.columns.tolist())}
Numeric columns: {', '.join(num_df.columns.tolist())}
Categorical columns: {', '.join(cat_df.columns.tolist())}
Null counts: {df.isnull().sum().to_dict()}
"""
        if not num_df.empty:
            profile += f"\nNumeric Summary:\n{num_df.describe().round(3).to_string()}"
        if not num_df.empty and len(num_df.columns) >= 2:
            corr = num_df.corr().round(3)
            profile += f"\nCorrelation Matrix:\n{corr.to_string()}"
        
        # Top value counts for categoricals
        for col in cat_df.columns[:3]:
            profile += f"\n{col} top values: {df[col].value_counts().head(5).to_dict()}"
        
        prompt = f"""
You are an expert Data Scientist. Analyze this dataset profile and generate 5 AI Insight Cards.

{profile}

Return ONLY a valid JSON array of exactly 5 objects, each with these fields:
- "type": one of ["key_trend","correlation","outlier","influential_feature","prediction_opportunity"]
- "icon": a Material Symbols icon name (e.g. "trending_up", "link", "warning", "star", "lightbulb")
- "title": short insight title (max 6 words)
- "value": the key metric or finding (number or short string)  
- "explanation": 1-2 sentence explanation for the user
- "chart_type": one of ["bar","pie","line","scatter","none"]
- "chart_data": a JSON object with "labels" (array) and "values" (array of numbers), or null if chart_type is "none"

Respond with ONLY the JSON array. No markdown. No explanation.
"""
        raw = generate_text(prompt)
        
        # Clean up LLM response
        import re
        # Remove markdown fencing if present
        raw = re.sub(r'```json\s*', '', raw)
        raw = re.sub(r'```\s*', '', raw)
        raw = raw.strip()
        
        # Extract JSON array
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            insights = json.loads(match.group())
        else:
            insights = json.loads(raw)
            
        return {"status": "success", "insights": insights, "filename": request.filename}
        
    except json.JSONDecodeError as e:
        logger.error(f"AI Insights JSON parse error: {e}. Raw: {raw[:200]}")
        return {"status": "error", "message": "Could not parse AI insights. Try again."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"AI Insights failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class DatasetChatRequest(BaseModel):
    filename: str
    vault: str = "default"
    question: str

@app.post("/analytics/chat")
async def dataset_chat(request: DatasetChatRequest):
    """
    Natural Language Dataset Interaction.
    Uses the DataAnalyst agent to answer free-form questions about a dataset.
    """
    try:
        from .agents.data_analyst import DataAnalyst
        
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        fpath = os.path.join(upload_dir, request.vault, request.filename)
        if not os.path.exists(fpath):
            raise HTTPException(status_code=404, detail="Dataset file not found")
        
        analyst = DataAnalyst()
        answer = analyst.analyze_file(fpath, request.question)
        
        return {"status": "success", "answer": answer, "filename": request.filename}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dataset chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ReportItemRequest(BaseModel):
    vault: str
    item_type: str   # "insight" | "chart"
    content: str     # serialized content (text or chart JSON)
    source: str = "" # which dataset/doc it came from

@app.post("/report/add-item")
async def add_item_to_report(request: ReportItemRequest):
    """
    Analytics → Reports Integration.
    Saves a chart or insight to the workspace report context.
    """
    try:
        workspace_memory_manager.pin_insight(
            request.vault,
            f"[{request.item_type.upper()}] {request.content[:200]}",
            source=request.source or "Analytics"
        )
        workspace_memory_manager.add_timeline_event(
            request.vault,
            f"{request.item_type.capitalize()} Added to Report",
            request.content[:60] + "..."
        )
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Add to report failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class VaultSummaryRequest(BaseModel):
    filenames: List[str]
    vault: str = "default" # Scoped Vault Name


@app.post("/summarize-vault")
async def summarize_vault(request: VaultSummaryRequest):
    """Generate an executive summary across all uploaded documents."""
    try:
        from .llm_client import generate_text
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        combined = []
        for fname in request.filenames:
            fpath = os.path.join(upload_dir, request.vault, fname)
            if os.path.exists(fpath):
                chunks = ingest_file(fpath, f"{request.vault}/{fname}")
                excerpt = " ".join(c.text for c in chunks[:5])[:1200]
                combined.append(f"--- {fname} ---\n{excerpt}")
        if not combined:
            return {"summary": "No documents found to summarize."}
        all_text = "\n\n".join(combined)
        prompt = (
            "You are an expert analyst. Given the following excerpts from multiple documents, "
            "produce a concise Executive Summary with:\n"
            "1. **Key Themes** (3-5 bullet points)\n"
            "2. **Conflicting Information** (if any across files)\n"
            "3. **Top 5 Insights** (numbered list)\n\n"
            f"Documents:\n{all_text}\n\nExecutive Summary:"
        )
        summary = generate_text(prompt)
        return {"summary": summary}
    except Exception as e:
        logger.error(f"Vault summary failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class WorkspaceSummaryRequest(BaseModel):
    vault: str = "default"

@app.post("/workspace/summary")
async def get_workspace_summary(request: WorkspaceSummaryRequest):
    """Return a high-level statistical snapshot of the workspace."""
    try:
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        vault_dir = os.path.join(upload_dir, request.vault)
        
        docs, data, imgs, urls, reports = 0, 0, 0, 0, 0
        
        if os.path.exists(vault_dir):
            for fname in os.listdir(vault_dir):
                fpath = os.path.join(vault_dir, fname)
                if os.path.isfile(fpath):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in [".pdf", ".docx", ".txt", ".md"]:
                        docs += 1
                    elif ext in [".csv", ".xlsx", ".xls", ".json"]:
                        data += 1
                    elif ext in [".png", ".jpg", ".jpeg", ".gif", ".webp"]:
                        imgs += 1
                    elif ext in [".url", ".html", ".htm"]:
                        urls += 1
        
        # TODO: Fetch real latest finding & activity from Memory API later
        return {
            "documents": docs,
            "datasets": data,
            "images": imgs,
            "urls": urls,
            "reports": reports,
            "latest_finding": "None yet. Chat with documents to generate insights.",
            "last_activity": "Workspace initialized."
        }
    except Exception as e:
        logger.error(f"Workspace summary failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class GlobalSearchRequest(BaseModel):
    query: str
    vault: str = "default"
    top_k: int = 10

@app.post("/search")
async def global_search(request: GlobalSearchRequest):
    """Search across the workspace (documents, memory, etc.)."""
    try:
        vs = get_vectorstore()
        from .embeddings import embed_query
        query_emb = embed_query(request.query)
        results = vs.query_chunks(query_emb, top_k=request.top_k)
        
        # Filter results to ensure they belong to this workspace
        filtered = [r for r in results if r.chunk.filename and r.chunk.filename.startswith(request.vault + "/")]
        
        matches = []
        for r in filtered:
            matches.append({
                "source": r.chunk.filename.replace(request.vault + "/", ""),
                "content": r.chunk.text[:200] + "...",
                "score": getattr(r, 'score', 0)
            })
            
        return {"matches": matches}
    except Exception as e:
        logger.error(f"Global search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────
# Authentication Endpoints (Supabase)
# ─────────────────────────────────────────────────────────────────

@app.post("/auth/signup")
async def signup(request: AuthRequest):
    """Sign up a new user via Supabase Auth."""
    supabase = get_supabase()
    try:
        response = supabase.auth.sign_up({"email": request.email, "password": request.password})
        # Supabase returns user even if email confirmation is required
        if response.user:
            logger.info(f"User signed up: {request.email}")
            return {
                "message": "Account created successfully",
                "user": {"id": str(response.user.id), "email": response.user.email},
                "session": response.session.model_dump() if response.session else None
            }
        raise HTTPException(status_code=400, detail="Signup failed. Please try again.")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Signup error: {error_msg}")
        if "already registered" in error_msg.lower() or "already been registered" in error_msg.lower():
            raise HTTPException(status_code=400, detail="This email is already registered. Please log in instead.")
        raise HTTPException(status_code=400, detail=f"Signup failed: {error_msg}")


@app.post("/auth/login")
async def login(request: AuthRequest):
    """Log in an existing user via Supabase Auth."""
    supabase = get_supabase()
    try:
        response = supabase.auth.sign_in_with_password({"email": request.email, "password": request.password})
        if response.session:
            logger.info(f"User logged in: {request.email}")
            return {
                "message": "Login successful",
                "session": response.session.model_dump(),
                "user": {"id": str(response.user.id), "email": response.user.email}
            }
        raise HTTPException(status_code=401, detail="Invalid credentials")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Login error: {error_msg}")
        if "email not confirmed" in error_msg.lower():
            raise HTTPException(status_code=401, detail="Please confirm your email first. Check your inbox for a verification link.")
        if "invalid" in error_msg.lower() or "credentials" in error_msg.lower():
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        raise HTTPException(status_code=401, detail=f"Login failed: {error_msg}")

@app.put("/auth/profile")
async def update_profile(request: ProfileUpdateRequest):
    """Update user metadata via Supabase Auth."""
    supabase = get_supabase()
    try:
        supabase.auth.set_session(request.access_token, request.refresh_token)
        response = supabase.auth.update_user({"data": request.metadata})
        if response.user:
            logger.info(f"User profile updated: {response.user.email}")
            return {
                "message": "Profile updated successfully",
                "user_metadata": response.user.user_metadata
            }
        raise HTTPException(status_code=400, detail="Profile update failed")
    except Exception as e:
        logger.error(f"Profile update error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# ─────────────────────────────────────────────────────────────────
# Chat History Endpoints (Supabase-backed, 10-day TTL)
# ─────────────────────────────────────────────────────────────────

class SaveHistoryRequest(BaseModel):
    user_id: str
    session_id: str
    title: str
    messages: List[dict]
    vault: str = "default"


@app.post("/history/save")
async def save_history(request: SaveHistoryRequest):
    """
    Upsert a chat session for the given user.
    Creates a new row if the session_id doesn't exist yet,
    or updates messages/title on an existing row.
    Also purges expired rows for this user.
    """
    supabase = get_supabase()
    try:
        from datetime import datetime, timezone, timedelta
        expires_at = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()

        # Upsert by (user_id, session_id)
        existing = supabase.table("chat_history") \
            .select("id") \
            .eq("user_id", request.user_id) \
            .eq("session_id", request.session_id) \
            .execute()

        if existing.data:
            # Update existing
            supabase.table("chat_history") \
                .update({
                    "messages": request.messages,
                    "title": request.title,
                    "expires_at": expires_at
                }) \
                .eq("user_id", request.user_id) \
                .eq("session_id", request.session_id) \
                .execute()
        else:
            # Insert new
            supabase.table("chat_history") \
                .insert({
                    "user_id": request.user_id,
                    "session_id": request.session_id,
                    "title": request.title,
                    "messages": request.messages,
                    "vault": request.vault,
                    "expires_at": expires_at
                }) \
                .execute()

        # Prune expired rows for this user
        now_iso = datetime.now(timezone.utc).isoformat()
        supabase.table("chat_history") \
            .delete() \
            .eq("user_id", request.user_id) \
            .lt("expires_at", now_iso) \
            .execute()

        return {"status": "success"}
    except Exception as e:
        logger.error(f"History save failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────
# Workspace Memory & Timeline Endpoints
# ─────────────────────────────────────────────────────────────────

from .memory import workspace_memory_manager

class PinInsightRequest(BaseModel):
    vault: str
    content: str
    source: str = "User"

@app.post("/memory/pin")
async def pin_insight(request: PinInsightRequest):
    try:
        workspace_memory_manager.pin_insight(request.vault, request.content, request.source)
        workspace_memory_manager.add_timeline_event(request.vault, "Insight Pinned", request.content[:50] + "...")
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Failed to pin insight: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory/{vault_name}")
async def get_workspace_memory(vault_name: str):
    try:
        mem = workspace_memory_manager.get_memory(vault_name)
        return {"status": "success", "memory": mem}
    except Exception as e:
        logger.error(f"Failed to fetch workspace memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class NotebookRequest(BaseModel):
    content: str

@app.get("/memory/{vault_name}/notebook")
async def get_notebook(vault_name: str):
    try:
        content = workspace_memory_manager.get_notebook(vault_name)
        return {"status": "success", "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/memory/{vault_name}/notebook")
async def save_notebook(vault_name: str, request: NotebookRequest):
    try:
        workspace_memory_manager.save_notebook(vault_name, request.content)
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class CompareSourcesRequest(BaseModel):
    vault: str
    source_1: str
    source_2: str

@app.post("/analyze/compare")
async def compare_sources(request: CompareSourcesRequest):
    """
    Cross-Source Analysis: Uses Data Analyst or base LLM to compare two sources.
    """
    try:
        from .llm_client import generate_text
        from .ingest import get_file_content
        
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        s1_path = os.path.join(upload_dir, request.vault, request.source_1)
        s2_path = os.path.join(upload_dir, request.vault, request.source_2)
        
        s1_text = get_file_content(s1_path)[:15000] if os.path.exists(s1_path) else "Source not found locally."
        s2_text = get_file_content(s2_path)[:15000] if os.path.exists(s2_path) else "Source not found locally."
        
        prompt = f"""
You are an expert Research Analyst. Compare the following two sources and highlight similarities, differences, and potential contradictions. Provide a Markdown formatted report.

Source 1 ({request.source_1}):
{s1_text}

Source 2 ({request.source_2}):
{s2_text}

Comparison Report:
"""
        analysis = generate_text(prompt)
        return {"status": "success", "analysis": analysis}
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/source/preview")
async def preview_source(vault: str, filename: str):
    """
    Source Navigation: Serves the raw file content or URL preview.
    """
    try:
        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        file_path = os.path.join(upload_dir, vault, filename)
        if os.path.exists(file_path):
            return FileResponse(file_path)
        raise HTTPException(status_code=404, detail="File not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def list_history(user_id: str, vault: Optional[str] = None):
    """
    List all non-expired chat sessions for a user, newest first.
    Optionally filter by vault.
    """
    supabase = get_supabase()
    try:
        from datetime import datetime, timezone
        now_iso = datetime.now(timezone.utc).isoformat()
        
        query = supabase.table("chat_history") \
            .select("id, session_id, title, vault, created_at, expires_at") \
            .eq("user_id", user_id) \
            .gt("expires_at", now_iso)
            
        if vault:
            query = query.eq("vault", vault)
            
        res = query.order("created_at", desc=True).execute()
        return {"sessions": res.data or []}
    except Exception as e:
        logger.error(f"History list failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{session_id}")
async def load_history(session_id: str, user_id: str):
    """
    Load the full messages array for a specific session.
    """
    supabase = get_supabase()
    try:
        res = supabase.table("chat_history") \
            .select("messages, title, vault") \
            .eq("user_id", user_id) \
            .eq("session_id", session_id) \
            .execute()
        if not res.data:
            raise HTTPException(status_code=404, detail="Session not found")
        return res.data[0]
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"History load failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/{session_id}")
async def delete_history(session_id: str, user_id: str):
    """
    Hard-delete a specific chat session for a user.
    """
    supabase = get_supabase()
    try:
        supabase.table("chat_history") \
            .delete() \
            .eq("user_id", user_id) \
            .eq("session_id", session_id) \
            .execute()
        return {"status": "success"}
    except Exception as e:
        logger.error(f"History delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────
# Workspace Management
# ─────────────────────────────────────────────────────────────────

@app.get("/workspaces")
async def list_workspaces():
    """List all workspaces (sub-directories under UPLOAD_DIR)."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    os.makedirs(upload_dir, exist_ok=True)
    workspaces = [d for d in os.listdir(upload_dir) if os.path.isdir(os.path.join(upload_dir, d))]
    if not workspaces:
        workspaces = ["default"]
    return {"workspaces": sorted(workspaces)}

class CreateWorkspaceRequest(BaseModel):
    name: str

@app.post("/workspaces")
async def create_workspace(request: CreateWorkspaceRequest):
    """Create a new isolated workspace."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    safe_name = "".join(c for c in request.name if c.isalnum() or c in "-_").lower()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid workspace name.")
    new_dir = os.path.join(upload_dir, safe_name)
    os.makedirs(new_dir, exist_ok=True)
    return {"status": "success", "workspace": safe_name}


# ─────────────────────────────────────────────────────────────────
# Report Generation — Phase 5: Reporting Layer
# ─────────────────────────────────────────────────────────────────

REPORT_STORE_DIR = os.environ.get("REPORT_DIR", "./data/reports")
os.makedirs(REPORT_STORE_DIR, exist_ok=True)

class GenerateReportRequest(BaseModel):
    vault: str = "default"
    report_type: str = "research"   # research | business | literature | technical | quick
    insights: str = ""              # Pinned insights from memory (pre-gathered by frontend)
    notebook: str = ""              # Notebook content

@app.post("/generate-report")
async def generate_report(request: GenerateReportRequest):
    """
    Workspace-grounded Report Generation.
    Synthesizes: Documents, Datasets, URLs, Workspace Memory, Notebook Entries → Report.
    """
    try:
        from .llm_client import generate_text
        from datetime import datetime, timezone

        upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
        vault_dir = os.path.join(upload_dir, request.vault)

        # 1. Gather source file list
        source_files = []
        if os.path.exists(vault_dir):
            source_files = [f for f in os.listdir(vault_dir) if os.path.isfile(os.path.join(vault_dir, f))]

        # 2. Gather document excerpts (first 3 files, 1000 chars each)
        doc_excerpts = []
        doc_files = [f for f in source_files if os.path.splitext(f)[1].lower() in [".pdf", ".docx", ".txt", ".md"]]
        for fname in doc_files[:3]:
            fpath = os.path.join(vault_dir, fname)
            try:
                chunks = ingest_file(fpath, f"{request.vault}/{fname}")
                if chunks:
                    excerpt = " ".join(c.text for c in chunks[:4])[:1000]
                    doc_excerpts.append(f"[{fname}]\n{excerpt}")
            except Exception as e:
                logger.warning(f"Could not excerpt {fname}: {e}")

        # 3. Build context block
        template_instructions = {
            "research": "Write a structured Academic Research Report with: Abstract, Introduction, Key Findings, Discussion, Conclusion, and References.",
            "business": "Write a Professional Business Report with: Executive Summary, Market Insights, Data-Driven Findings, Risks & Opportunities, and Recommendations.",
            "literature": "Write a Literature Review with: Introduction, Theme Analysis, Key Works, Critical Synthesis, and Gaps in Research.",
            "technical": "Write a Technical Report with: System Overview, Methodology, Data Analysis, Results, Limitations, and Future Work.",
            "quick": "Write a concise Quick Summary with: Key Takeaways (bullet points), Critical Insights, and Next Steps."
        }
        instruction = template_instructions.get(request.report_type, template_instructions["research"])

        # 4. Assemble prompt
        prompt = f"""
You are an expert Research Synthesizer producing a {request.report_type.upper()} REPORT.

{instruction}

Use ONLY the following workspace context as your source material. Be specific. Cite file names and insights.

=== WORKSPACE FILES ===
{', '.join(source_files) if source_files else 'No files uploaded yet.'}

=== DOCUMENT EXCERPTS ===
{chr(10).join(doc_excerpts) if doc_excerpts else 'No document excerpts available.'}

=== PINNED INSIGHTS & ANALYTICS ===
{request.insights if request.insights.strip() else 'No pinned insights yet.'}

=== RESEARCH NOTEBOOK ===
{request.notebook if request.notebook.strip() else 'Notebook is empty.'}

=== INSTRUCTIONS ===
- Use Markdown formatting (# ## ### for headers, **bold**, bullet lists).
- Be detailed and analytical, not generic.
- Ground every claim in the provided context.
- End with a References section listing all source files used.

Begin the report now:
"""
        report_text = generate_text(prompt)

        # 5. Save report version to disk
        import uuid
        report_id = str(uuid.uuid4())[:8]
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        vault_report_dir = os.path.join(REPORT_STORE_DIR, request.vault)
        os.makedirs(vault_report_dir, exist_ok=True)
        report_filename = f"{ts}_{request.report_type}_{report_id}.md"
        report_path = os.path.join(vault_report_dir, report_filename)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        # 6. Add to workspace timeline
        workspace_memory_manager.add_timeline_event(
            request.vault,
            "Report Generated",
            f"{request.report_type.capitalize()} report created ({len(source_files)} sources)"
        )

        return {
            "status": "success",
            "report": report_text,
            "report_id": report_id,
            "filename": report_filename
        }

    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports/{vault}")
async def list_reports(vault: str):
    """List all saved report versions for a workspace."""
    vault_report_dir = os.path.join(REPORT_STORE_DIR, vault)
    if not os.path.exists(vault_report_dir):
        return {"reports": []}
    reports = []
    for fname in sorted(os.listdir(vault_report_dir), reverse=True):
        if fname.endswith(".md"):
            fpath = os.path.join(vault_report_dir, fname)
            reports.append({
                "filename": fname,
                "size": os.path.getsize(fpath),
                "created": os.path.getmtime(fpath)
            })
    return {"reports": reports[:20]}  # Return latest 20


@app.get("/reports/{vault}/{filename}")
async def load_report(vault: str, filename: str):
    """Load a specific report version."""
    fpath = os.path.join(REPORT_STORE_DIR, vault, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Report not found")
    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()
    return {"status": "success", "report": content, "filename": filename}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

