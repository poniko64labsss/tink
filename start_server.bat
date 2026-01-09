@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1
cd /d "%~dp0"
echo ============================================================
echo Starting Tinkoff Trading Strategy Web Server
echo ============================================================
echo.

REM Try to read token from Windows Registry
if "%INVEST_TOKEN%"=="" (
    for /f "tokens=3" %%A in ('reg query "HKCU\Environment" /v INVEST_TOKEN 2^>nul ^| findstr "REG_SZ"') do (
        set "INVEST_TOKEN=%%A"
    )
)
if not "%INVEST_TOKEN%"=="" (
    echo [OK] INVEST_TOKEN found in registry
    echo.
)

REM Check if token is set
if "%INVEST_TOKEN%"=="" (
    echo [WARNING] INVEST_TOKEN is not set!
    echo.
    echo Enter your Tinkoff Invest API sandbox token:
    echo ^(you can save it permanently to avoid re-entering after reboot^)
    echo.
    set /p TOKEN_INPUT="Token: "
    REM Validate input
    echo !TOKEN_INPUT! | findstr /i /c:"reg query" /c:"echo" >nul 2>&1
    if not errorlevel 1 (
        echo.
        echo [HINT] This field expects the actual token, not a command.
        echo To check your token, open a separate CMD window and run:
        echo   reg query HKCU\Environment /v INVEST_TOKEN
        echo   echo %%INVEST_TOKEN%%
        echo.
        set "TOKEN_INPUT="
    )
    if "!TOKEN_INPUT!"=="" (
        echo.
        echo [ERROR] Token not entered!
        echo.
        echo To set token permanently:
        echo 1. Run set_token.bat
        echo 2. Or set via System Settings: Control Panel - System - Environment Variables
        echo.
        pause
        exit /b 1
    )
    echo.
    echo How to use this token?
    echo   [1] Save permanently ^(recommended, will persist after reboot^)
    echo   [2] Only for this session
    echo.
    set /p SAVE_CHOICE="Choose 1 or 2 (default is 1): "
    if "!SAVE_CHOICE!"=="" set SAVE_CHOICE=1

    if "!SAVE_CHOICE!"=="1" (
        echo.
        echo Setting token globally...
        setx INVEST_TOKEN "!TOKEN_INPUT!" >nul 2>&1
        if errorlevel 1 (
            echo [WARNING] Failed to set token globally.
            echo Token will be used only for this session.
        ) else (
            echo [OK] Token saved globally.
            echo NOTE: New cmd/PowerShell windows will have token available automatically.
        )
    )

    set INVEST_TOKEN=!TOKEN_INPUT!
    echo.
    echo [OK] Token set for current session
    echo.
) else (
    echo [OK] INVEST_TOKEN already set
    echo.
)

REM Launch Python web server
echo Starting Flask server...
echo.
python run_web.py 2>&1
set PYTHON_EXIT_CODE=%ERRORLEVEL%
if %PYTHON_EXIT_CODE% NEQ 0 (
    echo.
    echo ============================================================
    echo ERROR: Server failed to start (exit code: %PYTHON_EXIT_CODE%)
    echo ============================================================
    echo.
    echo Проверьте вывод выше для подробностей об ошибке.
    echo.
    pause
) else (
    echo.
    echo ============================================================
    echo Server stopped normally
    echo ============================================================
    pause
)
