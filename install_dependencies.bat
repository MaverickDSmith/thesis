@echo off
echo Installing required dependencies...
echo.

.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install pytorch-lightning
.venv\Scripts\python -m pip install torchmetrics
.venv\Scripts\python -m pip install tensorboard

echo.
echo Dependencies installed!
echo.
echo To verify, run: python quick_start.py
pause
