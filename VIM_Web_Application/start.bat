@echo off
setlocal
cd /d "%~dp0"
if not defined VIM_PROJECT_ROOT set "VIM_PROJECT_ROOT=E:\Computervision"
if not defined VIM_PYTHON set "VIM_PYTHON=python"
if not exist frontend\dist\index.html (echo Frontend not built. Run setup.bat first.& exit /b 1)
echo Open http://127.0.0.1:8000 in your browser.
"%VIM_PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
