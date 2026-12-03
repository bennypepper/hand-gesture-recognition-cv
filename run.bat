@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PY_EXE=.venv\Scripts\python.exe"
set "MODEL_FILE=assets\models\hand_landmarker.task"

if not exist "%PY_EXE%" (
    echo [Setup] Creating Python 3.11 virtual environment via uv...
    where uv >nul 2>&1
    if errorlevel 1 (
        echo [Error] "uv" was not found on PATH. Install uv first: https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
    uv sync --python 3.11 --link-mode=copy
    if errorlevel 1 (
        echo [Error] Failed to sync environment with uv.
        pause
        exit /b 1
    )
)

if not exist "%MODEL_FILE%" (
    echo [Setup] Downloading MediaPipe hand_landmarker.task model...
    "%PY_EXE%" scripts\download_model.py
    if errorlevel 1 (
        echo [Error] Failed to download hand_landmarker.task.
        pause
        exit /b 1
    )
)

set "CMD=%~1"
set "EXTRA_ARGS="

if /i "%CMD%"=="collect" goto :run_collect
if /i "%CMD%"=="train" goto :run_train
if /i "%CMD%"=="test" goto :run_test

"%PY_EXE%" -m hand_gesture.app %*
goto :done

:run_collect
call :build_extra_args %2 %3 %4 %5 %6 %7 %8 %9
"%PY_EXE%" scripts\collect_data.py %EXTRA_ARGS%
goto :done

:run_train
call :build_extra_args %2 %3 %4 %5 %6 %7 %8 %9
"%PY_EXE%" scripts\train_and_evaluate.py %EXTRA_ARGS%
goto :done

:run_test
call :build_extra_args %2 %3 %4 %5 %6 %7 %8 %9
"%PY_EXE%" -m pytest -v %EXTRA_ARGS%
goto :done

:done
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Error] Application exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%

:build_extra_args
if "%~1"=="" goto :eof
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto :build_extra_args
