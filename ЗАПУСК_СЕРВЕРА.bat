@echo off
REM Простой и надежный запуск сервера
setlocal enabledelayedexpansion

REM Переходим в директорию скрипта
pushd "%~dp0"

REM Устанавливаем кодировку UTF-8
chcp 65001 >nul 2>&1

REM Очищаем экран
cls

echo.
echo ============================================================
echo   ЗАПУСК TINKOFF TRADING STRATEGY WEB SERVER
echo ============================================================
echo.

REM Проверка Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в PATH!
    echo.
    echo Установите Python 3.8 или выше с официального сайта:
    echo https://www.python.org/downloads/
    echo.
    echo Или добавьте Python в переменную PATH системы.
    echo.
    pause
    popd
    exit /b 1
)

REM Показываем версию Python
echo [INFO] Версия Python:
python --version
echo.

REM Попытка прочитать токен из реестра
if "%INVEST_TOKEN%"=="" (
    for /f "tokens=3" %%A in ('reg query "HKCU\Environment" /v INVEST_TOKEN 2^>nul ^| findstr "REG_SZ"') do (
        set "INVEST_TOKEN=%%A"
    )
)

REM Проверка токена
if "%INVEST_TOKEN%"=="" (
    echo [ПРЕДУПРЕЖДЕНИЕ] INVEST_TOKEN не найден!
    echo.
    echo Для настройки токена:
    echo   1. Запустите set_token.bat
    echo   2. Или запустите start_server.bat (настроит автоматически)
    echo.
    echo Продолжить без токена? (может не работать)
    set /p continue="Введите Y для продолжения, N для выхода: "
    if /i not "!continue!"=="Y" (
        echo.
        echo Запуск отменен.
        pause
        popd
        exit /b 0
    )
    echo.
) else (
    echo [OK] Токен найден
    echo.
)

REM Проверка наличия run_web.py
if not exist "run_web.py" (
    echo [ОШИБКА] Файл run_web.py не найден!
    echo.
    echo Убедитесь, что вы запускаете скрипт из правильной директории.
    echo Текущая директория: %CD%
    echo.
    pause
    popd
    exit /b 1
)

echo ============================================================
echo   Запуск веб-сервера...
echo ============================================================
echo.
echo   Сервер будет доступен по адресу:
echo   http://localhost:8080
echo.
echo   Для остановки нажмите Ctrl+C
echo.
echo ============================================================
echo.

REM Запуск сервера
python run_web.py

REM Обработка результата
set PYTHON_EXIT_CODE=%ERRORLEVEL%
if %PYTHON_EXIT_CODE% NEQ 0 (
    echo.
    echo ============================================================
    echo   ОШИБКА: Сервер завершился с ошибкой
    echo   Код выхода: %PYTHON_EXIT_CODE%
    echo ============================================================
    echo.
    echo Проверьте сообщения об ошибках выше.
    echo.
    pause
) else (
    echo.
    echo ============================================================
    echo   Сервер остановлен нормально
    echo ============================================================
    echo.
    pause
)

popd
