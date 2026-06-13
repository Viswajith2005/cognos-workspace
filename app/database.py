import os
from supabase import create_client, Client
from app.config import SUPABASE_URL, SUPABASE_KEY

# Initialize Supabase Client
supabase: Client | None = None

if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        print("Supabase successfully connected.")
    except Exception as e:
        print(f"Failed to initialize Supabase: {e}")
else:
    print("⚠️  Supabase URL or Key not found in environment. Database features will be disabled.")

def get_supabase() -> Client:
    """Returns the initialized Supabase client."""
    if not supabase:
        raise Exception("Supabase is not initialized. Please check your .env credentials.")
    return supabase
