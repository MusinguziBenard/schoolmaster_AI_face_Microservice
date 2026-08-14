@echo off
echo ========================================
echo SchoolMaster Face AI Service
echo ========================================
echo.
echo Starting Python virtual environment...
cd /d C:\xampp\htdocs\face-ai
call venv\Scripts\activate
echo.
echo Starting Face AI Service on http://127.0.0.1:8000
echo Press Ctrl+C to stop
echo.
python app.py
pause