import os
from supabase import create_client, Client
from app.config import SUPABASE_URL, SUPABASE_KEY

def get_supabase() -> Client:
    """Returns a fresh initialized Supabase client."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise Exception("Supabase is not initialized. Please check your .env credentials.")
    try:
        # Create a fresh client every time to prevent session pollution across requests
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as e:
        raise Exception(f"Failed to initialize Supabase: {e}")
