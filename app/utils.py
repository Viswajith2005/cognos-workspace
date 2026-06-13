import os

def load_prompt(filename: str) -> str:
    """
    Loads a prompt template from the prompts directory.
    """
    # Assuming prompts are in app/../prompts relative to this file? 
    # Current structure: app/utils.py -> prompts is ../prompts
    # But running from root.
    # Safe bet is using relative path from file or root.
    # Current agent.py was in app/ and did open(f"prompts/{filename}") which implies running from root.
    with open(f"prompts/{filename}", "r", encoding="utf-8") as f:
        return f.read()
