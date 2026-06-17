import logging
import os
from typing import Dict, List, Optional
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

logger = logging.getLogger("Memory")

class MemoryManager:
    """
    Manages conversational memory with File Persistence.
    Ensures history survives server restarts.
    """

    def __init__(self, max_history_len: int = 10, storage_dir: str = "./data/memory"):
        self.max_history_len = max_history_len
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        # We don't strictly need to cache the history objects in _store if they are file backed, 
        # but it improves performance to keep them loaded.
        self._store: Dict[str, FileChatMessageHistory] = {}

    def get_session_history(self, session_id: str) -> FileChatMessageHistory:
        """
        Retrieves or creates the chat history for a given session ID (backed by JSON file).
        """
        if session_id not in self._store:
            file_path = os.path.join(self.storage_dir, f"{session_id}.json")
            self._store[session_id] = FileChatMessageHistory(file_path)
            
        return self._store[session_id]

    def add_user_message(self, session_id: str, message: str):
        history = self.get_session_history(session_id)
        history.add_user_message(message)
        self._trim_history(session_id)

    def add_ai_message(self, session_id: str, message: str):
        history = self.get_session_history(session_id)
        history.add_ai_message(message)
        self._trim_history(session_id)

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        return self.get_session_history(session_id).messages

    def clear_session(self, session_id: str):
        if session_id in self._store:
            del self._store[session_id]
        
        file_path = os.path.join(self.storage_dir, f"{session_id}.json")
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError as e:
                logger.error(f"Error deleting session file {file_path}: {e}")

    def _trim_history(self, session_id: str):
        """
        Implements a sliding window strategy.
        Keeps the history within `max_history_len` messages.
        """
        history = self.get_session_history(session_id)
        messages = history.messages

        if len(messages) <= self.max_history_len:
            return

        # Simple trimming: Remove oldest messages until we fit.
        trimmed_messages = messages[-self.max_history_len:]
        
        # FileChatMessageHistory doesn't have a clean 'set_messages' method that overwrites efficiently in one go usually,
        # but clear() + add_message() works.
        
        # Optimization: Accessing internals or using clear/add loop.
        history.clear()
        for msg in trimmed_messages:
            history.add_message(msg)

        logger.debug(f"Trimmed session {session_id} to {len(history.messages)} messages.")

class WorkspaceMemoryManager:
    """
    Manages Workspace Memory: Pinned Insights and Timeline Events.
    Stored per workspace as a JSON file.
    """
    def __init__(self, storage_dir: str = "./data/workspace_memory"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
    
    def _get_path(self, workspace_name: str) -> str:
        safe_name = "".join([c for c in workspace_name if c.isalnum() or c in " -_"]).strip()
        if not safe_name: safe_name = "default"
        return os.path.join(self.storage_dir, f"{safe_name}.json")
        
    def _load(self, workspace_name: str) -> dict:
        import json
        path = self._get_path(workspace_name)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"insights": [], "timeline": []}
        
    def _save(self, workspace_name: str, data: dict):
        import json
        path = self._get_path(workspace_name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            
    def pin_insight(self, workspace_name: str, content: str, source: str = "User"):
        data = self._load(workspace_name)
        import time
        from datetime import datetime
        data["insights"].insert(0, {
            "id": str(int(time.time()*1000)),
            "content": content,
            "source": source,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })
        self._save(workspace_name, data)
        
    def add_timeline_event(self, workspace_name: str, event_type: str, description: str):
        data = self._load(workspace_name)
        import time
        from datetime import datetime
        data["timeline"].insert(0, {
            "id": str(int(time.time()*1000)),
            "type": event_type,
            "description": description,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })
        self._save(workspace_name, data)
        
    def get_memory(self, workspace_name: str) -> dict:
        return self._load(workspace_name)
        
    def get_notebook(self, workspace_name: str) -> str:
        data = self._load(workspace_name)
        return data.get("notebook", "")
        
    def save_notebook(self, workspace_name: str, content: str):
        data = self._load(workspace_name)
        data["notebook"] = content
        self._save(workspace_name, data)

workspace_memory_manager = WorkspaceMemoryManager()
