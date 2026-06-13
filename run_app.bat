@echo off
echo Starting Agentic RAG App...

:: 1. Activate Virtual Environment
if not exist "venv312\Scripts\activate.bat" (
    echo Virtual environment (venv312) not found!
    echo Please create it first or check your setup.
    pause
    exit /b
)
call venv312\Scripts\activate

:: 2. Set PYTHONPATH to include current dir
set PYTHONPATH=%cd%

:: 3. Start Backend (Background)
echo Starting FastAPI Backend...
start "RAG Backend" cmd /k "python -m uvicorn app.api:app --reload --reload-dir app --port 8000"

:: Wait for backend to initialize
echo Waiting for backend to start...
timeout /t 5 /nobreak

:: 4. Start Frontend
echo Starting Streamlit Frontend...
streamlit run ui.py

pause
