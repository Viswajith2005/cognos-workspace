from typing import List, Literal, Optional
from pydantic import BaseModel

class Chunk(BaseModel):
    chunk_id: Optional[str] = "unknown"
    document_id: Optional[str] = "unknown"
    filename: Optional[str] = "unknown"
    page_start: Optional[int] = 0
    page_end: Optional[int] = 0
    text: str

class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float

class ClaimEvaluation(BaseModel):
    text: str
    supported_by: List[str]  # List of chunk_ids
    status: Literal["SUPPORTED", "UNSUPPORTED"]

class CritiqueResult(BaseModel):
    claims: List[ClaimEvaluation]
    missing_points: List[str]
    verdict: Literal["ACCEPTABLE", "NEEDS_REVISION", "REJECT"]

class AnswerMetadata(BaseModel):
    mode: str
    source_type: Literal["notes-only", "hybrid", "LLM-only"]
    used_chunk_ids: List[str]
    confidence: float  # 0.0 to 1.0
    critique_history: List[CritiqueResult]
