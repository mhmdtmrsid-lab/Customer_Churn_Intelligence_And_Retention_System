@echo off
setlocal EnableExtensions

rem Move to the repository root directory (quoted to support spaces and '&')
cd /d "%~dp0"
if errorlevel 1 (
    echo [ERROR] Could not open the project folder.
    pause
    exit /b 1
)

echo ========================================================================
echo   Customer Churn Intelligence ^& Retention System - Windows Launcher
echo ========================================================================
echo.

rem ------------------------------------------------------------------------
rem Step 1 of 4: Locate supported Python (3.10 - 3.12; developed on 3.11)
rem ------------------------------------------------------------------------
echo Step 1 of 4: Checking Python installation...
set "PY_CMD="
py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3"
    goto found_python
)
python --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    goto found_python
)

echo.
echo [ERROR] Python 3 was not found on this computer.
echo Please install Python 3.10, 3.11, or 3.12 ^(recommended: Python 3.11^) from:
echo   https://www.python.org/downloads/
echo IMPORTANT: During installation, tick "Add python.exe to PATH" before clicking Install.
echo.
pause
exit /b 1

:found_python
%PY_CMD% -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 2)" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Your Python version is not supported by the pinned packages in requirements.txt.
    echo Supported versions: Python 3.10, 3.11, or 3.12 ^(developed and tested on Python 3.11^).
    echo Python 3.13+ and Python 3.9 or older are not supported by pinned NumPy/scikit-learn.
    echo Please install Python 3.11 from: https://www.python.org/downloads/
    echo IMPORTANT: Tick "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" goto check_deps
echo Creating local virtual environment in ".venv"...
%PY_CMD% -m venv ".venv"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to create the Python virtual environment ^(.venv^).
    echo Please check folder write permissions and try again.
    echo.
    pause
    exit /b 1
)

rem ------------------------------------------------------------------------
rem Step 2 of 4: Install dependencies only if requirements.txt hash changed
rem ------------------------------------------------------------------------
:check_deps
".venv\Scripts\python.exe" -c "import hashlib, pathlib, sys; h = hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest(); p = pathlib.Path('.venv/.req_hash'); sys.exit(0 if p.exists() and p.read_text(encoding='utf-8').strip() == h else 1)" >nul 2>&1
if not errorlevel 1 (
    echo Step 2 of 4: Dependencies already installed and up to date ^(skipping^).
    goto check_data
)

echo Step 2 of 4: Installing required packages from requirements.txt ^(first run may take several minutes^)...
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed.
    echo If this is your first run, please check your internet connection and try again.
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import hashlib, pathlib; pathlib.Path('.venv/.req_hash').write_text(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest(), encoding='utf-8')"

rem ------------------------------------------------------------------------
rem Step 3 of 4: Prepare data files if missing (uses tracked model, no retraining)
rem ------------------------------------------------------------------------
:check_data
if not exist "models\best_churn_model.joblib" (
    echo.
    echo [ERROR] Saved model file "models\best_churn_model.joblib" is missing.
    echo Re-download the repository or run: ".venv\Scripts\python.exe" -m src.train
    echo.
    pause
    exit /b 1
)

set "NEED_DATA=0"
if not exist "data\processed\churn.db" set "NEED_DATA=1"
if not exist "data\processed\cleaned_churn.csv" set "NEED_DATA=1"
if not exist "data\processed\scored_customers.csv" set "NEED_DATA=1"

if "%NEED_DATA%"=="0" (
    echo Step 3 of 4: Data files already prepared ^(skipping^).
    goto start_dashboard
)

echo Step 3 of 4: Preparing data and scoring customers ^(this can take a minute^)...
if not exist "data\processed\churn.db" (
    echo   - Building SQLite database ^(python -m src.data_loader^)...
    ".venv\Scripts\python.exe" -m src.data_loader
    if errorlevel 1 (
        echo [ERROR] Failed while building the database ^(src.data_loader^).
        pause
        exit /b 1
    )
)
if not exist "data\processed\cleaned_churn.csv" (
    echo   - Cleaning customer records ^(python -m src.preprocessing^)...
    ".venv\Scripts\python.exe" -m src.preprocessing
    if errorlevel 1 (
        echo [ERROR] Failed while cleaning customer data ^(src.preprocessing^).
        pause
        exit /b 1
    )
)
if not exist "data\processed\scored_customers.csv" (
    echo   - Scoring out-of-fold churn probabilities ^(python -m src.score_all^)...
    ".venv\Scripts\python.exe" -m src.score_all
    if errorlevel 1 (
        echo [ERROR] Failed while scoring customers ^(src.score_all^).
        pause
        exit /b 1
    )
)

rem ------------------------------------------------------------------------
rem Step 4 of 4: Choose free local port and launch dashboard
rem ------------------------------------------------------------------------
:start_dashboard
".venv\Scripts\python.exe" -c "import socket, pathlib; chosen=next((p for p in range(8050,8070) if (lambda port: (lambda s: (s.settimeout(0.05), s.connect_ex(('127.0.0.1', port)), s.close())[1] != 0)(socket.socket()))(p)), 8050); pathlib.Path('.venv/.app_port').write_text(str(chosen), encoding='utf-8')"
if errorlevel 1 (
    set "APP_PORT=8050"
) else (
    set /p APP_PORT=<".venv\.app_port"
)

if not "%APP_PORT%"=="8050" (
    echo Note: Port 8050 is busy. Starting on free port %APP_PORT% instead...
)

set "HOST=127.0.0.1"
set "PORT=%APP_PORT%"
set "DASH_DEBUG=0"

echo Step 4 of 4: Starting dashboard at http://127.0.0.1:%APP_PORT%/
echo ========================================================================
echo   Dashboard URL: http://127.0.0.1:%APP_PORT%/
echo   Press Ctrl+C or close this window to stop the app.
echo ========================================================================
echo.

if "%NO_BROWSER%"=="1" goto run_app

".venv\Scripts\python.exe" -c "import pathlib; pathlib.Path('.venv/.open_browser.py').write_text('import time, urllib.request, webbrowser\nurl = \"http://127.0.0.1:%APP_PORT%/\"\nfor _ in range(60):\n    try:\n        with urllib.request.urlopen(url, timeout=1) as r:\n            if r.status == 200:\n                webbrowser.open(url)\n                break\n    except Exception:\n        time.sleep(0.5)\n', encoding='utf-8')"
start "" /b ".venv\Scripts\python.exe" ".venv\.open_browser.py"

:run_app
".venv\Scripts\python.exe" "dashboard\app.py"
if errorlevel 1 (
    echo.
    echo [ERROR] The dashboard stopped due to an error shown above.
    echo Try closing other dashboard windows or re-running this script.
    pause
    exit /b 1
)

endlocal
