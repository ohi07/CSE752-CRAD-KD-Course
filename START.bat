@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto setup
for %%V in (3.12 3.13 3.11 3.14) do (
  py -%%V -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv .venv
    if exist "%PY%" goto setup
  )
)
python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,14) and sys.maxsize>2**32" || goto needpython
python -m venv .venv || goto fail
:setup
if exist ".venv\ready.flag" goto launch
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install --retries 6 --timeout 120 torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126 || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -c "import torch,torchvision,matplotlib,numpy; print(torch.cuda.get_device_name(0))" || goto gpu
echo Ready > ".venv\ready.flag"
:launch
"%PY%" -u run.py %* || goto fail
echo Check the status above. Use the same launcher to resume.
pause
exit /b 0
:needpython
echo Install 64-bit Python 3.12 with its Windows launcher, then try again.
goto fail
:gpu
echo Check the NVIDIA driver and GPU, then retry.
:fail
echo Stopped. Read the error above. Rerun this launcher to continue.
pause
exit /b 1
