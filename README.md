# NLP-based Agentic RAG System with Self-Critique

A local NLP system for Document Question Answering using RAG, Gemini CLI, and a self-critique agentic loop.

## Features
- **Strict Mode**: Answers only from uploaded documents. No hallucinations.
- **Hybrid Mode**: Answers from documents + general LLM knowledge.
- **Self-Critique Agent**: Iteratively refines answers to ensure accuracy and support.
- **Local Embeddings**: Uses `sentence-transformers` locally.
- **Local Vector Store**: Uses `ChromaDB`.
- **Gradio UI**: Simple web interface for uploading files and chatting.

## Prerequisites
1. **Python 3.10+**
2. **Gemini CLI**: Must be installed and configured on your system.
   - Ensure `gemini --version` works in your terminal.
   - Ensure you are authenticated (e.g., `gcloud auth login` or however your Gemini CLI is set up).

## Installation

1. Clone the repository (or navigate to the folder).
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   python -m app.ui
   ```
2. Open the browser link provided (usually `http://127.0.0.1:7860`).
3. Upload PDF or Text files.
4. Select **Strict** or **Hybrid** mode.
5. Ask questions!

## Project Structure
- `app/`: Core application code.
- `prompts/`: LLM prompt templates.
- `data/`: Storage for uploads and ChromaDB.
- `tests/`: Unit tests.
