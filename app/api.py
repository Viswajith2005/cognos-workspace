from fastapi import FastAPI, UploadFile, File, HTTPException, Form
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

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...), vault: str = Form("default")):
    """
    Handle multiple file uploads. Saves them to UPLOAD_DIR/{vault} and ingests them.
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
            
            # Ingest & Embed
            chunks = ingest_file(file_path, f"{vault}/{file.filename}")
            if chunks:
                texts = [c.text for c in chunks]
                embeddings = embed_texts(texts, filenames=[f"{vault}/{file.filename}"])
                vs.add_chunks(chunks, embeddings)
                total_chunks += len(chunks)
                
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
        
        return {"status": "success", "message": f"Successfully processed {len(saved_paths)} files ({total_chunks} chunks) in vault '{vault}'.", "files": [f.filename for f in files]}
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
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
# Vault Administration Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/vaults")
async def list_vaults():
    """List all available vaults."""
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
        
    return {"vaults": vaults, "details": details}


@app.post("/vaults")
async def create_vault(request: CreateVaultRequest):
    """Create a new vault directory."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    safe_name = "".join([c for c in request.name if c.isalnum() or c in " -_"]).strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid vault name")
    
    vault_path = os.path.join(upload_dir, safe_name)
    os.makedirs(vault_path, exist_ok=True)
    return {"status": "success", "message": f"Vault '{safe_name}' created."}


@app.delete("/vaults/{vault_name}")
async def delete_vault(vault_name: str):
    """Delete a vault folder and all its items, including ChromaDB chunks."""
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
            for file in files:
                if file.get('id'):
                    supabase.storage.from_("vaults").remove(f"{vault_name}/{file['name']}")
        except Exception as se:
            logger.warning(f"Could not delete vault {vault_name} from Supabase: {se}")

        return {"status": "success", "message": f"Vault '{vault_name}' contents deleted."}
    except Exception as e:
        logger.error(f"Failed to delete vault {vault_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/vault/sync/{vault_name}")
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
    """List all currently uploaded files inside the active vault with size info."""
    upload_dir = os.environ.get("UPLOAD_DIR", "./data/uploads")
    vault_dir = os.path.join(upload_dir, vault)
    if not os.path.exists(vault_dir):
        return {"files": []}
    files = []
    for fname in os.listdir(vault_dir):
        fpath = os.path.join(vault_dir, fname)
        if os.path.isfile(fpath):
            files.append({"name": fname, "size": os.path.getsize(fpath)})
    return {"files": files}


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


@app.get("/history")
async def list_history(user_id: str):
    """
    List all non-expired chat sessions for a user, newest first.
    """
    supabase = get_supabase()
    try:
        from datetime import datetime, timezone
        now_iso = datetime.now(timezone.utc).isoformat()
        res = supabase.table("chat_history") \
            .select("id, session_id, title, vault, created_at, expires_at") \
            .eq("user_id", user_id) \
            .gt("expires_at", now_iso) \
            .order("created_at", desc=True) \
            .execute()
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

