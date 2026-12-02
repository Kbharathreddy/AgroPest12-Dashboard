@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 goto fallback
python -m streamlit run app.py
if errorlevel 1 goto fallback
goto :eof
:fallback
echo Installation or startup failed. Opening offline presentation instead.
start "" "%~dp0Presentation_Offline.html"
pause
