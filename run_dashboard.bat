@echo off
cd /d "%~dp0"
echo Starting PhishGuard AI Web Dashboard...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
