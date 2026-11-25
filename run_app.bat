@echo off
cd /d "%~dp0"
echo Starting MediScan AI at http://localhost:8501 ...
where py >nul 2>nul
if %errorlevel%==0 (
    py -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
