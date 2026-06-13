import os
import time
import logging
from typing import Generator, Optional
from groq import Groq
import google.generativeai as genai
from .config import GEMINI_API_KEY, GROQ_API_KEY

logger = logging.getLogger(__name__)

# --- Global State ---
CIRCUIT_OPEN = False
LAST_429_TIME = 0

# --- Setup Clients ---
# 1. Groq (Primary for Chat/Logic)
try:
    if GROQ_API_KEY:
        groq_client = Groq(api_key=GROQ_API_KEY)
        logger.info("✅ Groq Client Initialized.")
    else:
        groq_client = None
        logger.warning("⚠️ GROQ_API_KEY not found. Fallback options limited.")
except Exception as e:
    logger.error(f"Failed to init Groq: {e}")
    groq_client = None

# 2. Google (Fallback & Embeddings)
try:
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        logger.info("✅ Google Gemini Initialized (Embeddings/Fallback).")
    else:
        logger.warning("⚠️ GEMINI_API_KEY not found. Embeddings will fail.")
except Exception as e:
    logger.error(f"Failed to init Google: {e}")



def generate_text(prompt: str, mode: str = "fast", model: str = None) -> str:
    """
    Universal LLM Generator. 
    Routes to Groq by default, falls back if needed.
    """
    if not model:
        # Default to Groq Versatile if not specified
        model = "groq/llama-3.3-70b-versatile"

    # Route based on model prefix
    if "groq/" in model:
        return call_groq(prompt, model)
    elif "google/" in model:
        return call_google_direct(prompt, model)
    else:
        # Fallback default
        return call_groq(prompt, "groq/llama-3.3-70b-versatile")

def stream_text(prompt: str, mode: str = "fast", model: str = None) -> Generator[str, None, None]:
    """
    Universal LLM Streamer.
    """
    if not model:
        model = "groq/llama-3.3-70b-versatile"

    if "groq/" in model:
        yield from stream_groq_direct(prompt, model)
    elif "google/" in model:
        yield from stream_google_direct(prompt, model)
    else:
         yield from stream_groq_direct(prompt, "groq/llama-3.3-70b-versatile")


# --- GROQ IMPLEMENTATION ---
def call_groq(prompt: str, model: str) -> str:
    """
    Calls Groq API.
    """
    global groq_client
    if not groq_client:
        raise RuntimeError("Groq Client not initialized (Missing Key).")

    try:
        clean_model = model.replace("groq/", "")
        
        completion = groq_client.chat.completions.create(
            model=clean_model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=4096,
            top_p=1,
            stream=False,
            stop=None,
        )
        
        answer = completion.choices[0].message.content
        

        
        return answer

    except Exception as e:
        logger.error(f"Groq API Error: {e}")
        # Circuit Breaker Logic could go here, but Groq is usually stable
        raise RuntimeError(f"Groq generation failed: {e}")

def stream_groq_direct(prompt: str, model: str) -> Generator[str, None, None]:
    """
    Streams from Groq.
    """
    global groq_client
    if not groq_client:
        raise RuntimeError("Groq Client not initialized.")

    try:
        clean_model = model.replace("groq/", "")
        
        stream = groq_client.chat.completions.create(
            model=clean_model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=4096,
            top_p=1,
            stream=True,
            stop=None,
        )
        
        full_text = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content
                full_text += content
        


    except Exception as e:
         logger.error(f"Groq Streaming Error: {e}")
         yield f"\n[System Error: Groq Stream Failed ({str(e)})]"

# --- GOOGLE FALLBACK (Keep for Embeddings & Backup) ---
def call_google_direct(prompt: str, model: str) -> str:
    # Existing Google implementation (kept for 'google/' routes)
    try:
        global CIRCUIT_OPEN, LAST_429_TIME
        if CIRCUIT_OPEN:
             if time.time() - LAST_429_TIME > 60:
                 CIRCUIT_OPEN = False
             else:
                 return "RATE_LIMIT_EXCEEDED"

        clean_model = model.replace("google/", "")
        # Default alias handling
        if "flash" in clean_model: clean_model = "gemini-1.5-flash"
        
        model_instance = genai.GenerativeModel(clean_model)
        response = model_instance.generate_content(prompt)

        return response.text
        
    except Exception as e:
        if "429" in str(e) or "quota" in str(e).lower() or "ResourceExhausted" in str(e):
             CIRCUIT_OPEN = True
             LAST_429_TIME = time.time()
             return "RATE_LIMIT_EXCEEDED"
        raise RuntimeError(f"Google API failed: {e}")

def stream_google_direct(prompt: str, model: str) -> Generator[str, None, None]:
    # Existing Google Streamer
    try:
        clean_model = model.replace("google/", "")
        if "flash" in clean_model: clean_model = "gemini-1.5-flash"
        
        model_instance = genai.GenerativeModel(clean_model)
        response = model_instance.generate_content(prompt, stream=True)
        
        full_text = ""
        for chunk in response:
            if chunk.text:
                yield chunk.text
                full_text += chunk.text

        
    except Exception as e:
        yield f"\n[System Error: Google Stream Failed ({str(e)})]"
