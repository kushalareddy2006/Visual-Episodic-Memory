@echo off
setlocal
cd /d "%~dp0"
if not defined VIM_PROJECT_ROOT set "VIM_PROJECT_ROOT=E:\Computervision"
if not defined VIM_PYTHON set "VIM_PYTHON=python"
where node >nul 2>nul || (echo Install Node.js 20 or 22 LTS and reopen terminal.& exit /b 1)
where npm >nul 2>nul || (echo npm not found.& exit /b 1)
echo Checking existing Python environment...
"%VIM_PYTHON%" -c "import sys;print(sys.executable);import torch,torchvision,cv2,transformers,ultralytics,numpy,pandas,sklearn,sentence_transformers" || (echo Existing CV dependencies missing or incompatible. Install missing packages in the notebook environment; see README. & exit /b 1)
"%VIM_PYTHON%" -m pip install "fastapi>=0.115,<1" "uvicorn>=0.30,<1" python-multipart pytest httpx || exit /b 1
pushd frontend
call npm install || (popd & exit /b 1)
call npm run build || (popd & exit /b 1)
popd
echo Setup completed. Run start.bat.
