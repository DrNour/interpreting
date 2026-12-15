@echo off
setlocal
cd /d "%~dp0"
title Local AI Interpreter

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python first.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Installing interpreter dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

where ollama >nul 2>nul
if errorlevel 1 (
    echo Ollama was not found. Install it from https://ollama.com/download
    pause
    exit /b 1
)

start "Ollama" /min cmd /c "ollama serve"
timeout /t 3 /nobreak >nul
ollama show qwen2.5:14b >nul 2>nul
if errorlevel 1 (
    echo Downloading qwen2.5:14b...
    ollama pull qwen2.5:14b
)

start "Local AI Interpreter" cmd /c ""%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py""
timeout /t 5 /nobreak >nul
start "" http://localhost:8501
