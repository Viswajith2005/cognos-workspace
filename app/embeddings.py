"""
embeddings.py — Smart Embedding with HuggingFace Inference API
──────────────────────────────────────────────────────────────
Priority order (first available wins):

  1. HuggingFace Inference API  (HF_TOKEN in .env — FREE, no download)
  2. Google text-embedding-004  (GEMINI_API_KEY in .env)
  3. Local sentence-transformers (always available as last resort)

Smart model selection applies regardless of which backend is used.
"""

import os
import re
import time
import requests as _requests
from typing import List, Optional

from chromadb import EmbeddingFunction, Documents, Embeddings
from .config import GEMINI_API_KEY, EMBEDDING_MODEL_NAME

# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace model registry
# ─────────────────────────────────────────────────────────────────────────────
HF_MODELS = {
    # All primary models use bge-base (dim=768) to guarantee consistent dimensions
    # between ingest (embed_texts) and retrieval (embed_query) calls.
    "fast":          "BAAI/bge-base-en-v1.5",         # dim=768, fast enough, consistent
    "accurate":      "BAAI/bge-base-en-v1.5",         # dim=768
    "web":           "BAAI/bge-base-en-v1.5",         # dim=768, good general purpose
    "multilingual":  "intfloat/multilingual-e5-base",  # dim=768, 100+ languages
    "rag_balanced":  "BAAI/bge-base-en-v1.5",          # dim=768, SOTA RAG
    "rag_large":     "BAAI/bge-large-en-v1.5",         # dim=1024, max accuracy
    "e5":            "intfloat/e5-base-v2",             # dim=768, general
}

DEFAULT_MODEL = HF_MODELS["fast"]

# ─────────────────────────────────────────────────────────────────────────────
# Backend detection
# ─────────────────────────────────────────────────────────────────────────────
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
USE_HF_API = bool(HF_TOKEN)

# ── NVIDIA Embedding backend (priority 0) ──────────────────────────
NVIDIA_EMBED_KEY = os.getenv("NVIDIA_EMBED_KEY", "").strip()
NVIDIA_EMBEDCODE_KEY = os.getenv("NVIDIA_EMBEDCODE_KEY", "").strip()
NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"

# Select active key/model
if NVIDIA_EMBEDCODE_KEY:
    NVIDIA_ACTIVE_KEY = NVIDIA_EMBEDCODE_KEY
    NVIDIA_ACTIVE_MODEL = "nvidia/nv-embedcode-7b-v1"
    NVIDIA_DIM = 4096
    print(f"[Embeddings] Backend #0: NVIDIA nv-embedcode-7b-v1 (4096-dim) — Code/RAG model")
elif NVIDIA_EMBED_KEY:
    NVIDIA_ACTIVE_KEY = NVIDIA_EMBED_KEY
    NVIDIA_ACTIVE_MODEL = "nvidia/nv-embedqa-e5-v5"
    NVIDIA_DIM = 1024
    print(f"[Embeddings] Backend #0: NVIDIA nv-embedqa-e5-v5 (1024-dim) — Text RAG model")
else:
    NVIDIA_ACTIVE_KEY = ""
    NVIDIA_ACTIVE_MODEL = ""
    NVIDIA_DIM = 0

USE_NVIDIA = bool(NVIDIA_ACTIVE_KEY)

USE_GOOGLE = False
if not USE_HF_API and not USE_NVIDIA and GEMINI_API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        USE_GOOGLE = True
        print("[Embeddings] Backend: Google text-embedding-004")
    except Exception as _ge:
        print(f"[Embeddings] Google auth failed: {_ge}")

if USE_NVIDIA:
    pass  # already printed above
elif USE_HF_API:
    print("[Embeddings] Backend: HuggingFace Inference API (online, no download)")
elif not USE_GOOGLE:
    print("[Embeddings] Backend: local sentence-transformers (fallback)")

# ─────────────────────────────────────────────────────────────────────────────
# Multilingual detection heuristic
# ─────────────────────────────────────────────────────────────────────────────
_MULTILANG_RE = re.compile(
    r"[\u0080-\u024f\u0370-\u03ff\u0400-\u04ff"
    r"\u0600-\u06ff\u0900-\u097f\u4e00-\u9fff\uac00-\ud7af]"
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _sel(model: str, reason: str) -> str:
    print(f"[Embeddings] Auto-selected '{model.split('/')[-1]}' — {reason}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Smart model selector
# ─────────────────────────────────────────────────────────────────────────────
def smart_select_model(
    *,
    filenames: Optional[List[str]] = None,
    query: Optional[str] = None,
    source_hint: Optional[str] = None,
) -> str:
    data_exts = {".csv", ".xlsx", ".xls"}
    if filenames and any(
        os.path.splitext(f)[1].lower() in data_exts for f in filenames
    ):
        return _sel(HF_MODELS["fast"], "tabular data file detected")

    if source_hint == "data":
        return _sel(HF_MODELS["fast"], "source_hint=data")

    sample = (query or "") + " ".join(filenames or [])
    if _MULTILANG_RE.search(sample):
        return _sel(HF_MODELS["multilingual"], "non-Latin characters detected")

    if source_hint == "web" or (
        filenames and any(f.startswith("URL_") for f in filenames)
    ):
        return _sel(HF_MODELS["web"], "web / URL source")

    if query:
        tok = len(query.split())
        if tok > 12:
            return _sel(HF_MODELS["rag_balanced"], f"long query ({tok} tokens)")
        if tok <= 5:
            return _sel(HF_MODELS["fast"], f"short query ({tok} tokens)")

    research_exts = {".pdf", ".docx", ".md"}
    if filenames and any(
        os.path.splitext(f)[1].lower() in research_exts for f in filenames
    ):
        return _sel(HF_MODELS["rag_balanced"], "research document (PDF/DOCX/MD)")

    if source_hint in ("pdf", "docx"):
        return _sel(HF_MODELS["rag_balanced"], f"source_hint={source_hint}")

    return _sel(HF_MODELS["fast"], "default fallback")


# ─────────────────────────────────────────────────────────────────────────────
# Local sentence-transformers cache (fallback only)
# ─────────────────────────────────────────────────────────────────────────────
_local_cache: dict = {}


def _get_hf_model(model_name: str):
    """Load (and cache) a local SentenceTransformer model."""
    if model_name not in _local_cache:
        from sentence_transformers import SentenceTransformer
        print(f"[Embeddings] Loading local model: {model_name}")
        _local_cache[model_name] = SentenceTransformer(model_name)
    return _local_cache[model_name]


# ─────────────────────────────────────────────────────────────────────────────
# NVIDIA NV-EmbedQA backend (priority 0)
# ─────────────────────────────────────────────────────────────────────────────

def _nvidia_api_embed(
    texts: List[str],
    input_type: str = "passage",
) -> Optional[List[List[float]]]:
    """
    Call NVIDIA NV-EmbedQA-E5-v5 API.
    input_type: 'passage' for documents, 'query' for search queries.
    Returns List[List[float]] or None on failure.
    """
    url = f"{NVIDIA_API_BASE}/embeddings"
    headers = {
        "Authorization": f"Bearer {NVIDIA_ACTIVE_KEY}",
        "Content-Type": "application/json",
    }

    all_vecs: List[List[float]] = []
    batch_size = 32  # NV-EmbedQA recommended batch

    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            payload = {
                "model":           NVIDIA_ACTIVE_MODEL,
                "input":           batch,
                "input_type":      input_type,
                "encoding_format": "float",
                "truncate":        "END",
            }
            resp = _requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code != 200:
                print(f"[Embeddings] NVIDIA API error {resp.status_code}: {resp.text[:200]}")
                return None
            data = resp.json().get("data", [])
            if not data:
                return None
            all_vecs.extend(item["embedding"] for item in sorted(data, key=lambda x: x["index"]))
        return all_vecs
    except Exception as exc:
        print(f"[Embeddings] NVIDIA API exception: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace Inference API — primary backend when HF_TOKEN is set
# Confirmed working endpoint: router.huggingface.co/hf-inference/models/{model}
# ─────────────────────────────────────────────────────────────────────────────
_HF_API_BASE = "https://router.huggingface.co/hf-inference/models"


def _parse_hf_response(data) -> Optional[List[List[float]]]:
    """
    Normalise any HF router response shape to List[List[float]].

    Shapes returned by different models:
      - List[float]                  → single vector; wrap in list
      - List[List[float]]            → one sentence vector per input ✓
      - List[List[List[float]]]      → token-level; mean-pool down to sentence
    """
    if not isinstance(data, list) or len(data) == 0:
        return None

    first = data[0]

    # Case 1: flat single vector [0.1, 0.2, ...]
    if isinstance(first, (int, float)):
        return [data]

    if not isinstance(first, list):
        return None

    # Case 2: normal sentence vectors [[0.1, ...], [0.2, ...]]
    if isinstance(first[0], (int, float)):
        return data

    # Case 3: token-level [[[tok0], [tok1]], ...] — mean-pool to sentence vec
    if isinstance(first[0], list):
        pooled = []
        for vec in data:
            n_tok = len(vec)
            n_dim = len(vec[0])
            pooled.append(
                [sum(vec[t][d] for t in range(n_tok)) / n_tok for d in range(n_dim)]
            )
        return pooled

    return None


def _hf_api_embed(texts: List[str], model_name: str) -> Optional[List[List[float]]]:
    """
    Call HuggingFace Inference API for embeddings.
    Returns List[List[float]] or None on failure.
    """
    url = f"{_HF_API_BASE}/{model_name}"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }

    try:
        batch_size = 64
        all_vecs: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            resp = _requests.post(
                url,
                headers=headers,
                json={"inputs": batch, "options": {"wait_for_model": True}},
                timeout=30,
            )

            if resp.status_code == 200:
                parsed = _parse_hf_response(resp.json())
                if parsed is None:
                    print(
                        f"[Embeddings] HF API unrecognised response shape "
                        f"(batch {i}): {str(resp.json())[:80]}"
                    )
                    return None
                all_vecs.extend(parsed)

            elif resp.status_code == 503:
                print("[Embeddings] HF model still loading, waiting 20 s…")
                time.sleep(20)
                resp2 = _requests.post(
                    url,
                    headers=headers,
                    json={"inputs": batch, "options": {"wait_for_model": True}},
                    timeout=60,
                )
                if resp2.status_code == 200:
                    parsed2 = _parse_hf_response(resp2.json())
                    if parsed2:
                        all_vecs.extend(parsed2)
                    else:
                        return None
                else:
                    print(f"[Embeddings] HF API 503 retry failed: {resp2.text[:200]}")
                    return None
            else:
                print(
                    f"[Embeddings] HF API error {resp.status_code}: {resp.text[:200]}"
                )
                return None

        return all_vecs

    except Exception as exc:
        print(f"[Embeddings] HF API exception: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def embed_texts(
    texts: List[str],
    *,
    hf_model: Optional[str] = None,
    filenames: Optional[List[str]] = None,
    source_hint: Optional[str] = None,
) -> List[List[float]]:
    """
    Embed a list of document strings.
    Backend priority: HF API → Google → local sentence-transformers.
    """
    if not texts:
        return []

    chosen = hf_model or smart_select_model(
        filenames=filenames, source_hint=source_hint
    )

    # 0. NVIDIA NV-EmbedQA (highest quality, 1024-dim)
    if USE_NVIDIA:
        result = _nvidia_api_embed(texts, input_type="passage")
        if result is not None:
            return result
        print("[Embeddings] NVIDIA failed for embed_texts, falling back")

    # 1. HuggingFace Inference API
    if USE_HF_API:
        result = _hf_api_embed(texts, chosen)
        if result is not None:
            return result
        print("[Embeddings] HF API failed for embed_texts, falling back")

    # 2. Google
    if USE_GOOGLE:
        try:
            import google.generativeai as genai
            results = []
            for i in range(0, len(texts), 20):
                batch = texts[i: i + 20]
                resp = genai.embed_content(
                    model=EMBEDDING_MODEL_NAME,
                    content=batch,
                    task_type="retrieval_document",
                )
                emb = resp.get("embedding") or resp.get("embeddings", [])
                results.extend(emb if isinstance(emb[0], list) else [emb])
                time.sleep(0.1)
            return results
        except Exception as exc:
            print(f"[Embeddings] Google failed: {exc}. Using local.")

    # 3. Local sentence-transformers
    model = _get_hf_model(chosen)
    return model.encode(
        texts, convert_to_tensor=False, show_progress_bar=False
    ).tolist()


def embed_query(
    text: str,
    *,
    hf_model: Optional[str] = None,
    filenames: Optional[List[str]] = None,
    source_hint: Optional[str] = None,
    query: Optional[str] = None,
) -> List[float]:
    """
    Embed a single query string.
    Backend priority: HF API → Google → local sentence-transformers.
    """
    chosen = hf_model or smart_select_model(
        query=query or text, filenames=filenames, source_hint=source_hint
    )

    # 0. NVIDIA NV-EmbedQA
    if USE_NVIDIA:
        result = _nvidia_api_embed([text], input_type="query")
        if result is not None:
            return result[0]
        print("[Embeddings] NVIDIA failed for embed_query, falling back")

    # 1. HuggingFace Inference API
    if USE_HF_API:
        result = _hf_api_embed([text], chosen)
        if result is not None:
            return result[0]
        print("[Embeddings] HF API failed for embed_query, falling back")

    # 2. Google
    if USE_GOOGLE:
        try:
            import google.generativeai as genai
            resp = genai.embed_content(
                model=EMBEDDING_MODEL_NAME,
                content=text,
                task_type="retrieval_query",
            )
            return resp["embedding"]
        except Exception as exc:
            print(f"[Embeddings] Google query embedding failed: {exc}.")

    # 3. Local
    model = _get_hf_model(chosen)
    return model.encode(
        [text], convert_to_tensor=False, show_progress_bar=False
    ).tolist()[0]


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB embedding function wrapper
# ─────────────────────────────────────────────────────────────────────────────
class UniversalEmbeddingFunction(EmbeddingFunction):
    """ChromaDB-compatible embedding function with auto model selection."""

    def __init__(
        self,
        filenames: Optional[List[str]] = None,
        source_hint: Optional[str] = None,
    ):
        self._model_name = smart_select_model(
            filenames=filenames, source_hint=source_hint
        )

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []
        return embed_texts(list(input), hf_model=self._model_name)

    @property
    def selected_model(self) -> str:
        return self._model_name


def get_embedding_function(
    filenames: Optional[List[str]] = None,
    source_hint: Optional[str] = None,
) -> UniversalEmbeddingFunction:
    return UniversalEmbeddingFunction(filenames=filenames, source_hint=source_hint)


def get_active_model_info(
    filenames: Optional[List[str]] = None,
    query: Optional[str] = None,
) -> dict:
    """Return metadata about which embedding model is active."""
    if USE_NVIDIA:
        return {
            "provider": "NVIDIA NIM",
            "model": NVIDIA_ACTIVE_MODEL.split("/")[-1],
            "full_model": NVIDIA_ACTIVE_MODEL,
            "reason": f"NVIDIA {NVIDIA_ACTIVE_MODEL.split('/')[-1]} — {NVIDIA_DIM}-dim, highest accuracy (⚠ Reset KB if switching models)",
        }
    if USE_HF_API:
        model = smart_select_model(filenames=filenames, query=query)
        return {
            "provider": "HuggingFace API",
            "model": model.split("/")[-1],
            "full_model": model,
            "reason": "HuggingFace Inference API — online, no download required",
        }
    if USE_GOOGLE:
        return {
            "provider": "Google",
            "model": EMBEDDING_MODEL_NAME,
            "full_model": EMBEDDING_MODEL_NAME,
            "reason": "Google Embeddings API — highest priority",
        }
    model = smart_select_model(filenames=filenames, query=query)
    reasons = {
        HF_MODELS["fast"]:         "fast · numeric + short-query optimised",
        HF_MODELS["accurate"]:     "balanced accuracy",
        HF_MODELS["web"]:          "web / unstructured text",
        HF_MODELS["multilingual"]: "multilingual content detected",
        HF_MODELS["rag_balanced"]: "SOTA RAG — research documents",
        HF_MODELS["rag_large"]:    "SOTA RAG — maximum accuracy",
        HF_MODELS["e5"]:           "Microsoft E5 general purpose",
    }
    return {
        "provider": "Local HuggingFace",
        "model": model.split("/")[-1],
        "full_model": model,
        "reason": reasons.get(model, "auto-selected"),
    }
