import chromadb
from typing import List, Optional, Dict
from .models import Chunk, ScoredChunk
from .config import CHROMA_PERSIST_DIR

# Module-level singleton — avoids re-initialising ChromaDB on every call
# (replaces the broken @st.cache_resource decorator which is Streamlit-only)
_vectorstore_instance: "VectorStore | None" = None

def get_vectorstore() -> "VectorStore":
    global _vectorstore_instance
    if _vectorstore_instance is None:
        _vectorstore_instance = VectorStore()
    return _vectorstore_instance


from .embeddings import get_embedding_function

class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        # Determine collection name dynamically based on active embedding model to prevent dimension mismatches
        from .embeddings import get_active_model_info
        model_info = get_active_model_info()
        model_id = model_info.get("model", "default")
        clean_model_id = model_id.replace("/", "_").replace("-", "_").lower()
        collection_name = f"rag_docs_{clean_model_id}"

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=get_embedding_function()
        )

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]):
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "filename": c.filename,
                "page_start": c.page_start,
                "page_end": c.page_end
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def delete_by_source(self, filename: str):
        normalized = filename.replace("\\", "/")
        self.collection.delete(where={"filename": normalized})

    def has_chunks_for_source(self, filename: str) -> bool:
        """Returns True if ChromaDB already has indexed chunks for this filename."""
        normalized = filename.replace("\\", "/")
        try:
            results = self.collection.get(
                where={"filename": normalized},
                limit=1
            )
            return len(results["ids"]) > 0
        except Exception:
            return False

    def query_chunks(self, query_embedding: List[float], top_k: int, filters: Optional[Dict] = None) -> List[ScoredChunk]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters
        )

        scored_chunks = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][i]
                text = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i] if "distances" in results else 0.0

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=metadata["document_id"],
                    filename=metadata["filename"],
                    page_start=metadata["page_start"],
                    page_end=metadata["page_end"],
                    text=text
                )

                scored_chunks.append(ScoredChunk(chunk=chunk, score=distance))

        return scored_chunks

    def similarity_search(self, query_text: str, top_k: int, filters: Optional[Dict] = None) -> List[ScoredChunk]:
        """Searches by text instead of embedding directly."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=filters
        )

        scored_chunks = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][i]
                text = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i] if "distances" in results else 0.0

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=metadata["document_id"],
                    filename=metadata["filename"],
                    page_start=metadata["page_start"],
                    page_end=metadata["page_end"],
                    text=text
                )

                scored_chunks.append(ScoredChunk(chunk=chunk, score=distance))

        return scored_chunks

    def get_all_chunks_for_doc(self, document_id: str) -> List[Chunk]:
        """
        Helper to get all chunks for a specific document (for summarization).
        """
        results = self.collection.get(
            where={"document_id": document_id}
        )

        chunks = []
        if results["ids"]:
            for i in range(len(results["ids"])):
                chunk = Chunk(
                    chunk_id=results["ids"][i],
                    document_id=results["metadatas"][i]["document_id"],
                    filename=results["metadatas"][i]["filename"],
                    page_start=results["metadatas"][i]["page_start"],
                    page_end=results["metadatas"][i]["page_end"],
                    text=results["documents"][i]
                )
                chunks.append(chunk)
        return chunks

    def reset(self):
        """Clears all documents from the collection."""
        self.collection.delete(where={})

    def count(self):
        return self.collection.count()
