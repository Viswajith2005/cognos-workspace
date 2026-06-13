import re
import os
from enum import Enum
from typing import List, Optional

class RouteType(Enum):
    EMPTY = "EMPTY"
    FILE = "FILE"
    DATA = "DATA"
    CHAT_ONLY = "CHAT_ONLY" # Fallback if history exists but no new input
    VISION = "VISION" # Vision-Language route for images/videos

class InputRouter:
    def __init__(self):
        self.data_extensions = {'.csv', '.xlsx', '.xls'}
        self.doc_extensions = {'.pdf', '.docx', '.txt', '.md'}
        self.media_extensions = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov"}

    def route_input(self, user_query: str, active_file_path: Optional[str] = None, history_len: int = 0) -> dict:
        """
        Traffic Cop: Decides where the request goes.
        """
        if active_file_path:
            ext = os.path.splitext(active_file_path)[1].lower()
            if ext in self.media_extensions:
                return {
                    "type": RouteType.VISION,
                    "payload": active_file_path
                }
            elif ext in self.data_extensions:
                return {
                    "type": RouteType.DATA,
                    "payload": active_file_path
                }
            elif ext in self.doc_extensions:
                # Check if user explicitly wants Data Analysis on this doc (e.g., "Plot table from PDF")
                data_keywords = ["plot", "chart", "graph", "analyze table", "correlation", "trend"]
                if any(k in user_query.lower() for k in data_keywords):
                     return {
                        "type": RouteType.DATA,
                        "payload": active_file_path
                     }
                
                # Otherwise, standard RAG
                return {
                    "type": RouteType.FILE,
                    "payload": active_file_path
                }

        # 3. Check for Empty State (No file, no URL, no history)
        if not active_file_path and history_len == 0:
            return {
                "type": RouteType.EMPTY,
                "payload": None
            }

        return {
            "type": RouteType.CHAT_ONLY,
            "payload": None
        }


