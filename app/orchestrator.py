import json
import asyncio
import os
from typing import AsyncGenerator
from .llm_client import stream_text, generate_text
from .retriever import get_retriever
from .ingest import ingest_file
from .router import InputRouter, RouteType
from .web_search import search_web as perform_web_search
from .agents.data_analyst import DataAnalyst
from .agents.process_mapper import ProcessMapperAgent
from .utils import load_prompt
from .config import (
    MAX_CRITIQUE_LOOPS, MODEL_MAIN, MODEL_RESEARCHER,
    MODEL_CHAT, MODEL_INGESTION
)

class Orchestrator:
    def __init__(self):
        self.router = InputRouter()
        self.retriever = get_retriever()
        self.data_analyst = DataAnalyst()
        self.process_mapper = ProcessMapperAgent()
        self.active_file_path = None
        self._load_state()

    def _load_state(self):
        """Loads active file path from disk if it exists."""
        import os
        if os.path.exists(".active_context"):
            try:
                with open(".active_context", "r") as f:
                    self.active_file_path = f.read().strip()
                print(f"Orchestrator: Restored active context: {self.active_file_path}")
            except Exception as e:
                print(f"Orchestrator: Failed to load state: {e}")

    def register_file(self, file_path: str):
        self.active_file_path = file_path
        # Persist to disk
        try:
            with open(".active_context", "w") as f:
                f.write(file_path)
        except Exception as e:
            print(f"Orchestrator: Failed to save state: {e}")

    async def run_flow(self, user_query: str, mode: str, history: list = [], critique_loops: int = 0, active_files: list = None, focus_file: str = None, vault: str = None) -> AsyncGenerator[str, None]:
        """
        Orchestrates the Multi-Modal Agentic Flow.
        """
        # Resolve active file context from parameters or fallback to persisted state
        active_file_path = None
        if focus_file:
            from .config import UPLOAD_DIR
            active_file_path = os.path.join(UPLOAD_DIR, focus_file)
        else:
            if self.active_file_path is None:
                self._load_state()
            active_file_path = self.active_file_path

        try:


            # 1. Traffic Cop (Input Router)
            route = self.router.route_input(user_query, active_file_path, len(history))
            yield self._format_event("status", f"Routing request... [{route['type']}]")

            # 2. Dispatch
            if route["type"] == RouteType.EMPTY:
                yield self._format_event("error", "Please provide a document or URL to analyze.")
                return



            elif route["type"] == RouteType.DATA:
                yield self._format_event("status", "engaging Data Analyst...")
                result = self.data_analyst.analyze_file(route['payload'], user_query)
                yield self._format_event("token", result)
                yield self._format_event("done", {})
                return

            elif route["type"] == RouteType.VISION:
                yield self._format_event("status", "Analyzing media with Nemotron-Nano VL...")
                from .nvidia_vision import analyze_media
                try:
                    with open(route["payload"], "rb") as f:
                        media_bytes = f.read()
                    filename = os.path.basename(route["payload"])
                    result = analyze_media(media_bytes, filename, user_query)
                    yield self._format_event("token", result)
                except Exception as ve:
                    yield self._format_event("error", f"Vision analysis failed: {str(ve)}")
                yield self._format_event("done", {})
                return

            elif route["type"] == RouteType.FILE or route["type"] == RouteType.CHAT_ONLY:
                # Flowchart Check
                if "flowchart" in user_query.lower() or "process map" in user_query.lower():
                    yield self._format_event("status", "Generating Flowchart...")
                    # Get context first? Or just ask ProcessMapper?
                    # ProcessMapper needs text. We should retrieve relevant text first.
                    chunks = self.retriever.search(user_query, top_k=5)
                    context = "\n\n".join([c.text for c in chunks])
                    if not context:
                         yield self._format_event("error", "No context found to generate flowchart.")
                         return
                    
                    mermaid_code = self.process_mapper.generate_flowchart(context)
                    yield self._format_event("token", mermaid_code)
                    yield self._format_event("done", {})
                    return
                
                # Standard RAG Flow
                async for event in self._handle_rag_flow(user_query, mode, critique_loops, history, active_files, active_file_path, vault):
                    yield event
                return

        except Exception as e:
            yield self._format_event("error", f"System Error: {str(e)}")

    async def _handle_rag_flow(self, query: str, mode: str, critique_loops: int, history: list = [], active_files: list = None, active_file_path: str = None, vault: str = None) -> AsyncGenerator[str, None]:
        """
        Handles Strict vs Hybrid Logic.
        """
        # Initialize variables
        context_text = ""
        web_context = ""
        chunks = []
        
        # FULL CONTEXT LOGIC (Smart Context Switch)
        current_context_file = active_file_path or self.active_file_path
        
        # Resolve search filters: 
        search_filters = None
        if current_context_file:
            parts = os.path.normpath(current_context_file).split(os.sep)
            if len(parts) >= 2:
                search_filters = [f"{parts[-2]}/{parts[-1]}"]
            else:
                search_filters = [os.path.basename(current_context_file)]
        elif active_files:
            search_filters = active_files
        elif vault:
            from .config import UPLOAD_DIR
            vault_dir = os.path.join(UPLOAD_DIR, vault)
            if os.path.exists(vault_dir):
                search_filters = [f"{vault}/{f}" for f in os.listdir(vault_dir) if os.path.isfile(os.path.join(vault_dir, f))]
            if not search_filters:
                # If vault is empty, prevent searching all workspaces by passing a dummy filter
                search_filters = [f"{vault}/__empty__"]
        
        # Check if we have an active file
        if current_context_file and os.path.exists(current_context_file):
            file_size = os.path.getsize(current_context_file)
            # Heuristic: 120,000 chars ~ 30k tokens.
            CHAR_LIMIT = 120000

            # Always do full read for summarization; also for smaller files
            force_full = "summar" in query.lower() or "overview" in query.lower() or "explain" in query.lower()

            if file_size < CHAR_LIMIT or force_full:
                yield self._format_event("status", "📖 Reading Full Document (Precision Mode)...")
                from .ingest import get_file_content
                all_text = get_file_content(current_context_file)
                if all_text and len(all_text.strip()) > 50:
                    # Second sanity check on actual text length
                    if len(all_text) > CHAR_LIMIT and not force_full:
                        yield self._format_event("status", "⚡ Text too long >30k tokens. Switching to RAG...")
                        chunks = self.retriever.search(query, top_k=10, filters=search_filters)
                    else:
                        context_text = all_text
                        chunks = []  # Skip retrieval — full document loaded
                else:
                    yield self._format_event("status", "⚠️ Full read failed. Falling back to RAG search...")
                    chunks = self.retriever.search(query, top_k=8, filters=search_filters)
            else:
                yield self._format_event("status", "⚡ Large File Detected (>30k tokens). Using RAG (Speed Mode)...")
                chunks = self.retriever.search(query, top_k=10, filters=search_filters)
        else:
            # Standard RAG if no active file — search across all vault files
            yield self._format_event("status", "🔍 Searching across all indexed documents...")
            chunks = self.retriever.search(query, top_k=8, filters=search_filters)

        # LOGGING MODE
        print(f"Orchestrator: Active Mode = {mode.upper()}, context_text_len={len(context_text)}, chunks={len(chunks)}")

        # --- QUERY CONTEXTUALIZATION ---
        # If history exists, rewrite the query to be standalone.
        effective_query = query
        if history and len(history) > 0:
            try:
                hist_text = ""
                recent_hist = history[-6:]
                for msg in recent_hist:
                    role = msg.get("role", "unknown")
                    content = msg.get("parts", [""])[0] if isinstance(msg.get("parts"), list) else msg.get("content", "")
                    hist_text += f"{role}: {content}\n"

                contextualize_prompt = f"""Given the conversation history, rewrite the user's latest query to be a standalone question that can be understood without the history.
Do NOT answer the question. JUST rewrite it.
If the query is already standalone, return it exactly as is.

History:
{hist_text}

Latest Query: {query}

Standalone Query:"""

                rewritten = generate_text(contextualize_prompt, model=MODEL_CHAT).strip()

                if rewritten and len(rewritten) > 5:
                    print(f"Orchestrator: Contextualized Query: '{query}' -> '{rewritten}'")
                    effective_query = rewritten
                    yield self._format_event("status", f"Contextualizing query...")

            except Exception as e:
                print(f"Orchestrator: Contextualization failed: {e}")

        # If we contextualized and were using RAG (not full doc), re-search with better query
        if effective_query != query and not context_text:
            yield self._format_event("status", "Re-ranking with contextualized query...")
            chunks = self.retriever.search(effective_query, top_k=8, filters=search_filters)

        # STRICT MODE: refuse if no context at all
        if mode == "strict" and not context_text and not chunks:
            yield self._format_event("error", "The provided documents do not contain information about this topic. Please upload relevant documents or switch to Hybrid mode.")
            return

        # HYBRID MODE: Always augment with web search if selected
        if mode != "strict":
            yield self._format_event("status", "🌐 Hybrid Mode: Augmenting with Web Search...")
            try:
                web_results = perform_web_search(effective_query)
                if web_results:
                    web_context = f"\n\n=== WEB SEARCH RESULTS ===\n{web_results}\n==========================\n"
            except Exception as we:
                print(f"Web search failed: {we}")


        # Context Assembly
        doc_context = ""
        if context_text:  # Full Read mode
            doc_name = os.path.basename(current_context_file) if current_context_file else "Active Document"
            doc_context = f"[Doc: {doc_name}]\n{context_text}"
        elif chunks:  # RAG mode
            for c in chunks:
                doc_context += f"[Doc: {c.filename}, Page: {c.page_start}]\n{c.text}\n\n"

        full_context = f"=== UPLOADED DOCUMENTS ===\n{doc_context}\n\n{web_context}".strip()

        # PROMPT SELECTION — load from files for both modes
        system_prompt = ""
        if mode == "strict":
            try:
                with open("prompts/strict_system.txt", "r") as f:
                    system_prompt = f.read()
                if "{context_str}" in system_prompt:
                    system_prompt = system_prompt.format(context_str=full_context)
                else:
                    system_prompt += f"\n\nCONTEXT:\n{full_context}"
            except Exception as e:
                print(f"Failed to load strict prompt: {e}. Using fallback.")
                system_prompt = f"""You are a strict document analyst. Answer ONLY using the provided context.
If the answer is not in the context, say: 'The provided documents do not contain information about [topic].'
Do NOT use outside knowledge. Cite sources as [Source: filename, Page: X].

CONTEXT:
{full_context}"""
        else:
            try:
                with open("prompts/hybrid_system.txt", "r") as f:
                    system_prompt = f.read()
                if "{context_str}" in system_prompt:
                    system_prompt = system_prompt.format(context_str=full_context)
                else:
                    system_prompt += f"\n\nCONTEXT:\n{full_context}"
            except Exception as e:
                print(f"Failed to load hybrid prompt: {e}. Using fallback.")
                system_prompt = f"""You are a helpful research assistant. Use the provided context to answer questions accurately.
Always cite your sources. If context is insufficient, supplement with your knowledge but clearly label it as general knowledge.

CONTEXT:
{full_context}"""
        
        final_prompt = system_prompt
        
        # Format History
        history_str = ""
        if history:
            history_str = "\n\nConversation History:\n"
            for msg in history:
                role = msg.get("role", "unknown")
                content = msg.get("parts", [""])[0] if isinstance(msg.get("parts"), list) else msg.get("content", "")
                if role == "user":
                    history_str += f"User: {content}\n"
                elif role == "assistant" or role == "model":
                    history_str += f"AI: {content}\n"
        
        # Generation & Critique Loop
        current_answer = ""
        iteration = 0
        
        # Initial Generation
        yield self._format_event("status", "Streaming Answer...")

        # SECURITY: Anti-Injection XML Wrapping
        combined_prompt = f"{final_prompt}{history_str}\n\n<user_query>{query}</user_query>"
        
        # Select Model based on Mode
        # - Strict Mode Context: MODEL_MAIN (Gemini - Ingestion)
        # - Hybrid Mode Context: MODEL_RESEARCHER (Gemini)
        # BUT for the actual *Conversation* and Final Answer, we use MODEL_CHAT (Nemotron)
        # as per "Dream Team" Specs.
        
        # We capture the answer to critique it
        for token in stream_text(combined_prompt, model=MODEL_CHAT):
            current_answer += token
            yield self._format_event("token", token)
        
        # Self-Correction Loop
        if critique_loops > 0:
            # We need non-streaming for critique to keep it simple, or stream the thought process.
            # Let's stream the status.
            
            for i in range(critique_loops):
                yield self._format_event("status", f"Critique Round {i+1}/{critique_loops}: Reviewing answer...")
                
                critique_prompt = f"""
                CRITIQUE THIS ANSWER.
                Context: {context_text[:10000]}... (truncated)
                User Question: {query}
                Proposed Answer: {current_answer}
                
                Task:
                1. Check for missing citations.
                2. Check for hallucinations not in context.
                3. Check for logic errors.
                
                Output ONLY:
                - "VALID" if the answer is perfect.
                - "ISSUES: [Brief explanation]" if there are problems.
                """
                
                # Use DeepSeek R1 (MODEL_CHAT) for high-reasoning critique
                critique = generate_text(critique_prompt, mode="strict", model=MODEL_CHAT)
                
                if "VALID" in critique:
                    yield self._format_event("status", "Critique Passed. Answer is verified.")
                    break
                else:
                    yield self._format_event("token", f"\n\n**Critique {i+1}:** Found issues. Refining...\n\n")
                    
                    # Refined Prompt for Strict/Hybrid Context
                    refine_prompt = f"""You are a strict data assistant. You must answer the user's question **ONLY** based on the context provided below.
        
                    CRITICAL RULES:
                    1. If the answer is NOT in the Context, you MUST say: "I cannot find information about that in the uploaded document(s)."
                    2. Do NOT use outside knowledge, common sense, or training data to answer.
                    3. If the user asks for a summary, summarize ONLY the text in the Context.
                    4. If the question is greeting like "hi" or "hello", you can answer purely politely but mention you are focused on the documents.
                    
                    Context:
                    {context_text}
                    
                    Original Question: {query}
                    Previous Answer: {current_answer}
                    Critique: {critique}
                    
                    Task: Write a BETTER answer that fixes the critique.
                    """
                    
                    current_answer = "" # Reset for new stream
                    # Refinement uses MODEL_MAIN (Gemini) as it's the best writer/synthesizer
                    for token in stream_text(refine_prompt, model=MODEL_MAIN):
                        current_answer += token
                        yield self._format_event("token", token)
            
        yield self._format_event("done", {})

    def _format_event(self, event_type: str, data: any) -> str:
        try:
            data_str = json.dumps(data)
        except (TypeError, OverflowError):
            data_str = json.dumps(str(data))
        return f"event: {event_type}\ndata: {data_str}\n\n"

# Global Orchestrator
_orchestrator = Orchestrator()

async def handle_query_stream(user_query: str, mode: str, history: list = [], critique_loops: int = 0, active_files: list = None, focus_file: str = None, vault: str = None):
    async for event in _orchestrator.run_flow(user_query, mode, history, critique_loops, active_files, focus_file, vault):
        yield event

def register_data_file(file_path: str):
    _orchestrator.register_file(file_path)
