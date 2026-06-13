import os
from ..llm_client import generate_text

class ProcessMapperAgent:
    def __init__(self):
        self.system_prompt = """
        You are an Expert Process Mapper. 
        Your goal is to analyze text and generate a Mermaid.js flowchart (graph TD).
        
        INSTRUCTIONS:
        1. Extract the step-by-step process from the user's text.
        2. Create a Mermaid.js `graph TD` flow.
        3. Do NOT include markdown backticks (```mermaid). Just output the raw code.
        4. If the text does not contain a process, return "No process found."
        
        EXAMPLE OUTPUT:
        graph TD
        A[Start] --> B{Decision}
        B -- Yes --> C[Do X]
        B -- No --> D[Do Y]
        """

    def generate_flowchart(self, text_context: str) -> str:
        """
        Generates Mermaid code from text.
        """
        prompt = f"{self.system_prompt}\n\nTEXT TO ANALYZE:\n{text_context}\n\nMERMAID CODE:"
        try:
            # We use the generic LLM client (routes to Groq/Google based on config)
            response = generate_text(prompt)
            # Cleanup if the model added backticks despite instructions
            cleaned = response.replace("```mermaid", "").replace("```", "").strip()
            return f"```mermaid\n{cleaned}\n```"
        except Exception as e:
            return f"Flowchart Generation Failed: {str(e)}"
