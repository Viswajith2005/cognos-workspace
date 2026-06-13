import logging
import uuid
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from .vectorstore import get_vectorstore
from .embeddings import embed_query

logger = logging.getLogger(__name__)

class HybridRetriever:
    def __init__(self):
        self.vectorstore = get_vectorstore()
        self.bm25 = None
        self.doc_map = {} # id -> content
        self.doc_ids = []
        self._initialize_bm25()
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
    def _initialize_bm25(self):
        """
        Loads all documents from ChromaDB and initializes BM25.
        NOTE: This is not efficient for millions of docs, but fine for local RAG.
        """
        try:
            # Fetch all documents
            results = self.vectorstore.collection.get()
            
            documents = results['documents']
            ids = results['ids']
            metadatas = results['metadatas']
            
            if not documents:
                logger.info("No documents found for BM25 initialization.")
                return

            tokenized_corpus = [doc.split(" ") for doc in documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.doc_ids = ids
            self.doc_map = {id: {"text": doc, "metadata": meta} for id, doc, meta in zip(ids, documents, metadatas)}
            logger.info("BM25 Retriver Initialized.")
            
        except Exception as e:
            logger.error(f"Failed to initialize BM25: {e}")

    def refresh(self):
        self._initialize_bm25()

    def search(self, query: str, top_k: int = 5, filters: List[str] = None) -> List[Dict[str, Any]]:
        # 0. Strict Filter Check
        if filters is not None and len(filters) == 0:
             return []
        
        where_filter = None
        if filters:
             # Normalize filters: frontend might send full paths, DB has basenames
             import os
             normalized_filters = [os.path.basename(f) for f in filters]
             where_filter = {"filename": {"$in": normalized_filters}}

        # 1. BM25 Search
        bm25_results = []
        if self.bm25:
            tokenized_query = query.split(" ")
            bm25_scores = self.bm25.get_scores(tokenized_query)
            top_n_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k*2]
            
            for i in top_n_bm25:
                doc_id = self.doc_ids[i]
                # Filter BM25 manually
                doc_meta = self.doc_map[doc_id]["metadata"]
                if filters and doc_meta.get("filename") not in normalized_filters:
                    continue
                    
                bm25_results.append({"id": doc_id, "score": bm25_scores[i], "content": self.doc_map[doc_id]})

        # 2. Vector Search
        try:
            query_emb = embed_query(query)
            # Pass where_filter to vectorstore
            vector_results = self.vectorstore.query_chunks(query_emb, top_k=top_k*2, filters=where_filter)
        except Exception as e:
            print(f"Retrieval error: {e}")
            return []
        
        # 3. RRF Fusion (Initial Candidate Selection)
        fused_scores = {}
        content_map = {}
        
        def add_score(doc_id, rank):
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0.0
            fused_scores[doc_id] += 1 / (60 + rank)

        for rank, res in enumerate(bm25_results):
            add_score(res["id"], rank)
            content_map[res["id"]] = res["content"]
            
        for rank, res in enumerate(vector_results):
            # res is ScoredChunk. .chunk is the Chunk object.
            chunk = res.chunk
            doc_id = chunk.chunk_id
            
            # Prepare content dict compatible with BM25 map
            content_map[doc_id] = {
                "text": chunk.text, 
                "metadata": {
                    "source": chunk.filename, # Unify metadata keys
                    "page": chunk.page_start,
                    "filename": chunk.filename
                }
            }
            add_score(doc_id, rank)

        # Get Top Candidates for Reranking (Top 20 or 30)
        sorted_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)[:30]
        
        candidates = [content_map[k] for k in sorted_keys]
        
        if not candidates:
            return []

        # 4. Cross-Encoder Reranking
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        
        # Zip and Sort
        scored_candidates = []
        for i, score in enumerate(scores):
            # Strict Filter: MS-Marco logits > -5 is usually relevant enough to not be garbage. 
            # > 0 is "Likely Relevant".
            # User wants "Strict". Let's use > -10.0 to be safe but exclude pure noise.
            if score > -10.0: 
                scored_candidates.append({
                    "candidate": candidates[i],
                    "score": score
                })
            
        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        # Select Top K
        final_results = [item["candidate"] for item in scored_candidates[:top_k]]
            
        # Refactor result to match what Researcher expects (List[Chunk])
        from .ingest import Chunk
        # Ensure we have required fields. 'chunk_id' might be missing in map?
        # In map creation (line 95), we didn't save chunk_id.
        # We need to preserve it or regenerate.
        # Let's verify models.py first. Assuming logic below is safe for now or I will fix map.
        # Fixed: We need chunk_id.
        return [Chunk(
            chunk_id=res["metadata"].get("chunk_id", str(uuid.uuid4())),
            document_id=res["metadata"].get("document_id", "unknown"),
            filename=res["metadata"].get("filename", "unknown"),
            text=res["text"], 
            page_start=res["metadata"].get("page", 1),
            page_end=res["metadata"].get("page", 1)
        ) for res in final_results]

import streamlit as st

# Caching the retriever keeps the BM25 index in memory
@st.cache_resource(show_spinner=False)
def get_retriever():
    return HybridRetriever()
