@echo off
setlocal enabledelayedexpansion
title NEXUS VISION AI - Intelligent Image Analysis System

echo ====================================================================
echo   NEXUS VISION AI - Intelligent Image Analysis System (Windows 11)
echo ====================================================================
echo.

cd /d "%~dp0"

REM 1. Check Python installation
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.10+ was not found in your PATH.
    echo Please install Python from https://www.python.org/downloads/
    echo and check "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

REM 2. Create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating isolated Python virtual environment ^(.venv^)...
    python -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [SETUP] Upgrading pip...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    echo [SETUP] Installing dependencies from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Dependency installation failed. Check your internet connection.
        pause
        exit /b 1
    )
)

echo.
echo [LAUNCH] Starting NEXUS VISION AI local server at http://127.0.0.1:8000 ...
echo [INFO]   Press CTRL+C in this window to stop the application cleanly.
echo.
".venv\Scripts\python.exe" app.py

pause
