import pandas as pd
import json
import logging
import io
import sys
import os
import ast # Added for security check
from typing import Dict, Any, Optional
from ..config import MODEL_ANALYST, MODEL_MAIN
from ..llm_client import generate_text
from ..ingest import get_file_content

logger = logging.getLogger(__name__)


class DataAnalyst:
    def __init__(self):
        self.dfs: Dict[str, pd.DataFrame] = {} # filename -> DataFrame mapping
        self.active_filename = None

    def reset_data(self):
        """
        Clears all loaded dataframes to ensure fresh state.
        """
        self.dfs = {}
        self.active_filename = None
        logger.info("DataAnalyst: Memory cleared.")

    def load_data(self, file_path: str, filename: str):
        """
        Loads CSV/Excel into the self.dfs dictionary.
        Smart Naming: 'products.csv' -> stored as key 'products.csv'
        """
        try:
            # edge case: 0-byte file check
            if os.path.getsize(file_path) == 0:
                logger.error(f"File {filename} is empty.")
                return False

            new_df = None
            if filename.endswith('.csv'):
                new_df = pd.read_csv(file_path)
            elif filename.endswith('.xlsx') or filename.endswith('.xls'):
                new_df = pd.read_excel(file_path)
            elif filename.endswith('.pdf'):
                # PDF Table Extraction Strategy
                logger.info(f"Extracting table from PDF: {filename}...")
                raw_text = get_file_content(file_path)
                if not raw_text:
                    raise ValueError("Empty PDF content")
                new_df = self._extract_table_with_llm(raw_text)

            elif filename.endswith('.txt'):
                # TXT Strategy: Try Direct CSV -> Fallback to LLM
                try:
                    new_df = pd.read_csv(file_path, sep=None, engine='python')
                    if len(new_df.columns) < 2:
                        logger.info("TXT read as 1 column. Retrying with LLM extraction...")
                        raise ValueError("Possible unstructured text")
                except Exception as e:
                    logger.info(f"Direct TXT-to-CSV failed ({e}). Using LLM extraction.")
                    raw_text = get_file_content(file_path)
                    if not raw_text:
                         raise ValueError("Empty TXT content")
                    new_df = self._extract_table_with_llm(raw_text)
            
            if new_df is not None:
                self.dfs[filename] = new_df
                self.active_filename = filename # Just for tracking last add
                logger.info(f"DataAnalyst loaded: {filename} with shape {new_df.shape}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Failed to load data file {filename}: {e}")
            return False

    def _extract_table_with_llm(self, raw_text: str) -> pd.DataFrame:
        """
        Helper: Uses LLM to identify and extract CSVs from unstructured text/PDF.
        Implements Sliding Window to handle large files.
        """
        # Chunking Config
        # Aggressively reduced to 4,000 chars (~2500 tokens) to guarantee fit within 6000 TPM limit
        CHUNK_SIZE = 4000 
        OVERLAP = 200
        
        chunks = []
        if len(raw_text) <= CHUNK_SIZE:
             chunks.append(raw_text)
        else:
             for i in range(0, len(raw_text), CHUNK_SIZE - OVERLAP):
                 chunks.append(raw_text[i:i + CHUNK_SIZE])
        
        all_dfs = []
        
        for i, chunk in enumerate(chunks):
            # Limit to 3 chunks to prevent massive API costs in this free-tier demo
            # But technically "Perfect" means all. Let's do max 5 chunks (150k chars / ~40 pages)
            if i >= 5: 
                logger.warning("PDF too large, stopping extraction after 5 chunks.")
                break
                
            extraction_prompt = f"""
            Task: Extract tabular data from the following text and return it as CSV.
            
            Rules:
            1. Output ONLY the CSV data.
            2. No markdown formatting, no explanations.
            3. Include headers.
            4. If no table is found, return "NO_TABLE".
            
            Text Chunk:
            {chunk} 
            """
            try:
                import time
                from ..config import MODEL_SPEEDY
                
                time.sleep(5) # Generous delay to prevent 429s on free tier
                # Use 8B model for extraction - it has Higher Rate Limits & is Faster
                csv_string = generate_text(extraction_prompt, mode="strict", model=MODEL_SPEEDY)
                
                if "NO_TABLE" in csv_string:
                    continue
                    
                # Cleanup markdown code blocks
                if "```csv" in csv_string:
                    csv_string = csv_string.split("```csv")[1].split("```")[0]
                elif "```" in csv_string:
                    csv_string = csv_string.split("```")[1].split("```")[0]
                
                if csv_string.strip():
                    df_chunk = pd.read_csv(io.StringIO(csv_string.strip()))
                    if not df_chunk.empty:
                        all_dfs.append(df_chunk)
                        
            except Exception as e:
                logger.warning(f"Chunk {i} extraction failed: {e}")
                continue
                
        if not all_dfs:
             raise ValueError("No tables found in document.")
             
        # Concatenate all found tables
        # Heuristic: If columns align, it works. If not, it might be messy.
        # We assume headers are consistent or we just take the first one.
        # Concatenate all found tables
        # Heuristic: If columns align, it works. If not, it might be messy.
        final_df = pd.concat(all_dfs, ignore_index=True)
        return final_df

    def analyze_file(self, file_path: str, query: str) -> str:
        """
        Orchestrator-compatible entry point. 
        Loads the file (if provided), runs analysis, and SUMMARIZES the result using the LLM.
        """
        import os
        if file_path:
            filename = os.path.basename(file_path)
            if not self.load_data(file_path, filename):
                 return "Failed to load data file."
        
        # If no path provided, we assume data is already loaded via self.dfs
        if not self.dfs:
             return "No data loaded. Please upload a file."
        
        # 1. Get Raw Result (Dict or Text)
        raw_result_dict = self.analyze(query)
        
        if "error" in raw_result_dict:
            return f"**Analysis Error:** {raw_result_dict['error']}"
            
        raw_answer = raw_result_dict.get("answer", "No answer generated.")
        
        # 2. Synthesize with LLM (The "Narrator")
        from ..config import MODEL_LOGIC 
        
        synthesis_prompt = f"""
        You are an expert Data Analyst presenting findings to a user.
        
        User Query: "{query}"
        
        Raw Analysis Data:
        {raw_answer}
        
        Task:
        1. Interpret the raw data above.
        2. Answer the user's query clearly and professionally.
        3. CRITICAL: If the user asks for Visuals/Charts, YOU MUST output the MermaidJS code block(s).
           - IF THE USER ASKS FOR MULTIPLE CHARTS (e.g., "3 pie charts"), GENERATE MULTIPLE SEPARATE MERMAID BLOCKS.
           - DO NOT just describe the chart. DRAW IT in code.
           
           Required Format for Charts:
           
           Option 1: Pie Chart (Safest)
           ```mermaid
           pie title "Revenue by Product"
               "Product A" : 500
               "Product B" : 300
           ```
           
           Option 2: Bar Chart (xychart-beta) - FOLLOW EXACTLY:
           ```mermaid
           xychart-beta
               title "Sales Visualization"
               x-axis ["Prod A", "Prod B", "Prod C"]
               y-axis "Revenue" 0 --> 100
               bar [10, 50, 90]
           ```
           
           IMPORTANT MERMAID RULES:
           1. **SINGLE SERIES ONLY**: `xychart-beta` DOES NOT support multiple bars/lines. DO NOT try to plot "Revenue" and "Refunds" on the same chart.
              - If you need to compare two metrics, generate TWO separate mermaid blocks.
           2. Remove ALL special characters from "labels".
           3. The `y-axis` range (min --> max) MUST be valid.

        4. Use Markdown tables if the data is tabular.
        5. Be concise but insightful.
        """
        
        try:
            # Use strict mode but with the STABLE model
            from ..config import MODEL_STABLE
            final_response = generate_text(synthesis_prompt, mode="strict", model=MODEL_STABLE)
            return final_response
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return f"### Analysis Findings (Raw Data)\n\n**Here is your data:**\n{raw_answer}\n\n*(Visuals skipped due to temporary load)*"
        """
        Orchestrator-compatible entry point. 
        Loads the file (if provided), runs analysis, and SUMMARIZES the result using the LLM.
        """
        import os
        if file_path:
            filename = os.path.basename(file_path)
            if not self.load_data(file_path, filename):
                 return "Failed to load data file."
        
        # If no path provided, we assume data is already loaded via self.dfs
        if not self.dfs:
             return "No data loaded. Please upload a file."
        
        # 1. Get Raw Result (Dict or Text)
        raw_result_dict = self.analyze(query)
        
        if "error" in raw_result_dict:
            return f"**Analysis Error:** {raw_result_dict['error']}"
            
        raw_answer = raw_result_dict.get("answer", "No answer generated.")
        
        # 2. Synthesize with LLM (The "Narrator")
        # Switching to MODEL_LOGIC (Llama 3.3) for better stability on free tier
        from ..config import MODEL_LOGIC 
        
        synthesis_prompt = f"""
        You are an expert Data Analyst presenting findings to a user.
        
        User Query: "{query}"
        
        Raw Analysis Data:
        {raw_answer}
        
        Task:
        1. Interpret the raw data above.
        2. Answer the user's query clearly and professionally.
        3. CRITICAL: If the user asks for Visuals/Charts, YOU MUST output the MermaidJS code block(s).
           - IF THE USER ASKS FOR MULTIPLE CHARTS (e.g., "3 pie charts"), GENERATE MULTIPLE SEPARATE MERMAID BLOCKS.
           - DO NOT just describe the chart. DRAW IT in code.
           
           Required Format for Charts:
           
           Option 1: Pie Chart (Safest)
           ```mermaid
           pie title "Revenue by Product"
               "Product A" : 500
               "Product B" : 300
           ```
           
           Option 2: Bar Chart (xychart-beta) - FOLLOW EXACTLY:
           ```mermaid
           xychart-beta
               title "Sales Visualization"
               x-axis ["Prod A", "Prod B", "Prod C"]
               y-axis "Revenue" 0 --> 100
               bar [10, 50, 90]
           ```
           
           IMPORTANT MERMAID RULES:
           1. **SINGLE SERIES ONLY**: `xychart-beta` DOES NOT support multiple bars/lines. DO NOT try to plot "Revenue" and "Refunds" on the same chart.
              - If you need to compare two metrics, generate TWO separate mermaid blocks.
           2. Remove ALL special characters from "labels".
           3. The `y-axis` range (min --> max) MUST be valid.

        4. Use Markdown tables if the data is tabular.
        5. Be concise but insightful.
        """
        
        try:
            # Use strict mode but with the STABLE model (Gemini 1.5 Flash direct)
            # This avoids OpenRouter 429 errors for large summary tasks
            from ..config import MODEL_STABLE
            final_response = generate_text(synthesis_prompt, mode="strict", model=MODEL_STABLE)
            return final_response
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return f"### Analysis Findings (Raw Data)\n\nThe detailed analysis was successful, but the AI narrator (chart generator) is currently busy (Rate Limit Reached).\n\n**Here is your data:**\n{raw_answer}\n\n*Tip: Click 'Run Analysis' again in ~30 seconds to generate the visualizations!*"


    def analyze(self, query: str) -> Dict[str, Any]:
        """
        Generates Python code to analyze the data (single or multiple files) and returns the result.
        """
        if not self.dfs:
            return {"error": "No data loaded. Please upload a CSV or Excel file."}

        # 1. Inspect Schema for ALL loaded files
        schema_summary = ""
        debug_vars = []
        
        # Prepare Sandbox Variables
        # We map "filename.csv" -> "df_filename_csv" (sanitized)
        local_vars = {}
        
        for filename, df in self.dfs.items():
            # Sanitize: products.csv -> df_products_csv
            safe_name = "df_" + filename.replace(".", "_").replace(" ", "_").lower()
            local_vars[safe_name] = df
            
            schema_summary += f"\n--- DataFrame: `{safe_name}` (Source: {filename}) ---\n"
            schema_summary += df.dtypes.to_string() + "\n"
            schema_summary += "First 3 rows:\n" + df.head(3).to_string() + "\n"
            debug_vars.append(safe_name)

        # 2. Generate Code
        prompt = f"""
        You are a Python Data Analyst.
        You have access to the following pandas DataFrames:
        {', '.join(debug_vars)}
        
        Schemas:
        {schema_summary}
        
        User Query: "{query}"
        
        Write Python code to answer the query. 
        Rules:
        1. Access the dataframes using the variable names listed above (e.g. {debug_vars[0]}).
        2. Assign the final result to a variable named `result`.
        3. `result` can be a number, string, dataframe (will be displayed as table), or dict.
        4. Wrap code in ```python ... ```.
        5. IMPORT PANDAS is NOT NEEDED. `pd` is available.
        6. DO NOT use matplotlib/seaborn. Return data for charts as a DataFrame/Series.
        7. If joining, use `pd.merge()`.
        """
        
        # 3. Security & Execution Loop (Retry up to 3 times)
        MAX_RETRIES = 3
        last_error = ""

        # Base globals
        safe_globals = {
            "pd": pd, 
            "result": None,
            "__builtins__": {
                "range": range, "len": len, "print": print, 
                "int": int, "float": float, "str": str, 
                "list": list, "dict": dict, "set": set, 
                "__import__": __import__ # Safe because we check AST
            }
        }
        # Inject our dataframes
        safe_globals.update(local_vars) 

        for attempt in range(MAX_RETRIES):
            if attempt > 0:
                 # Refinement Prompt
                 logger.info(f"Retrying code generation (Attempt {attempt+1}/{MAX_RETRIES})")
                 prompt += f"\n\nPREVIOUS CODE FAILED.\nError: {last_error}\n\nTask: Fix the code and try again."
                 llm_response = generate_text(prompt, mode="hybrid", model=MODEL_ANALYST)
                 code_block = self._extract_code(llm_response)
            else:
                 # First Attempt with Anti-Injection Tag
                 full_prompt = f"{prompt}\n\n<user_query>{query}</user_query>"
                 llm_response = generate_text(full_prompt, mode="hybrid", model=MODEL_ANALYST)
                 code_block = self._extract_code(llm_response)

            # Security Check
            if not self.is_safe_code(code_block):
                 last_error = "Security Violation: Forbidden imports detected."
                 logger.warning(last_error)
                 continue # Retry with error feedback

            # Execution (Restricted Environment)
            # safe_globals is already prepared above with __builtins__
            local_scope = {}
            
            try:
                exec(code_block, safe_globals, local_scope)
                
                # Extract Result
                result = local_scope.get("result", safe_globals.get("result"))
                return {"answer": str(result), "code": code_block}
                
            except Exception as e:
                last_error = f"Runtime Error: {str(e)}"
                logger.error(last_error)

        # If we exit loop, we failed
        return {"error": f"Analysis failed after {MAX_RETRIES} attempts. Last error: {last_error}"}

    def is_safe_code(self, code_string: str) -> bool:
        """
        Static Analysis to prevent RCE (Remote Code Execution).
        Blocks imports of 'os', 'sys', 'subprocess', 'shutil', 'requests'.
        """
        forbidden_imports = {'os', 'sys', 'subprocess', 'shutil', 'requests', 'socket', 'urllib', 'time'}
        try:
            tree = ast.parse(code_string)
            for node in ast.walk(tree):
                # 1. Block malicious imports
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split('.')[0] in forbidden_imports:
                            return False
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.module.split('.')[0] in forbidden_imports:
                        return False
                
                # 2. Block Infinite Loops (Timeout Risk)
                elif isinstance(node, ast.While):
                    logger.warning("Safety Check: 'while' loop detected and blocked.")
                    return False
                
                # 3. Block Obfuscation/Internals (Dunder checks)
                elif isinstance(node, ast.Attribute):
                    if node.attr.startswith("__"):
                        logger.warning(f"Safety Check: Dunder attribute '{node.attr}' detected and blocked.")
                        return False

            return True
        except Exception as e:
            logger.error(f"AST Parsing failed: {e}")
            return False

    def _extract_code(self, text: str) -> Optional[str]:
        if "```python" in text:
            return text.split("```python")[1].split("```")[0].strip()
        elif "```" in text:
             return text.split("```")[1].split("```")[0].strip()
        return text.strip() # Fallback if raw code
