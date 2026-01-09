#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Кроссплатформенный скрипт для запуска веб-интерфейса
Работает на Windows, Linux и macOS
"""
import os
import sys
import subprocess
import platform

def check_python_version():
    """Проверяет версию Python"""
    # [ERR-RUN-001] Проверка версии Python
    if sys.version_info < (3, 8):
        print("[ERR-RUN-001] [ERROR] Python 3.8 or higher is required")
        print(f"[INFO] Current version: {sys.version}")
        sys.exit(1)

def check_and_install_dependencies():
    """Проверяет и устанавливает зависимости"""
    required_packages = ['flask', 'plotly', 'requests']
    
    missing = []
    for package in required_packages:
        try:
            # [ERR-RUN-002] Проверка импорта библиотеки
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("[INFO] Missing libraries detected. Installing...")
        print(f"[INFO] Installing: {', '.join(missing)}")
        try:
            # [ERR-RUN-003] Установка зависимостей
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-q", "--upgrade"
            ] + missing)
            print("[SUCCESS] Libraries installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"[ERR-RUN-003] [ERROR] Error installing libraries: {e}")
            print("[INFO] Try installing manually:")
            print(f"   pip install {' '.join(missing)}")
            sys.exit(1)

def check_token():
    """Проверяет наличие токена"""
    # [ERR-RUN-004] Проверка токена INVEST_TOKEN
    print("[DEBUG] Проверка токена...", flush=True)
    sys.stdout.flush()
    token = os.getenv('INVEST_TOKEN')
    print(f"[DEBUG] INVEST_TOKEN = {'установлен' if token else 'НЕ установлен'}", flush=True)
    sys.stdout.flush()
    if not token:
        print("[ERR-RUN-004] [ERROR] Environment variable INVEST_TOKEN is not set", flush=True)
        print(flush=True)
        if platform.system() == 'Windows':
            print("Set sandbox token with command:", flush=True)
            print("  set INVEST_TOKEN=your_sandbox_token_here", flush=True)
            print(flush=True)
            print("Or via System Settings:", flush=True)
            print("  Control Panel - System - Environment Variables", flush=True)
        else:
            print("Set sandbox token with command:", flush=True)
            print("  export INVEST_TOKEN='your_sandbox_token_here'", flush=True)
        print(flush=True)
        sys.stdout.flush()
        # НЕ используем input() - просто завершаем с ошибкой
        # Это позволит bat-файлу показать ошибку
        sys.exit(1)
    print("[DEBUG] Токен найден, продолжаем...", flush=True)
    sys.stdout.flush()

def main():
    """Основная функция"""
    # Устанавливаем кодировку для Windows
    if platform.system() == 'Windows':
        try:
            # [ERR-RUN-005] Установка кодировки UTF-8 для консоли Windows
            os.system('chcp 65001 >nul 2>&1')
        except Exception:
            # Игнорируем ошибки установки кодировки
            pass
    
    # Принудительно очищаем буфер вывода
    sys.stdout.flush()
    sys.stderr.flush()
    
    print("=" * 60, flush=True)
    print("[INFO] Starting web interface for trading strategies", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)
    
    # Проверки
    print("[DEBUG] Проверка версии Python...", flush=True)
    try:
        check_python_version()
        print("[DEBUG] Проверка версии Python завершена", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке версии Python: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("[DEBUG] Проверка зависимостей...", flush=True)
    try:
        check_and_install_dependencies()
        print("[DEBUG] Проверка зависимостей завершена", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке зависимостей: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("[DEBUG] Проверка токена...", flush=True)
    try:
        check_token()
        print("[DEBUG] Проверка токена завершена", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке токена: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("[DEBUG] Все проверки пройдены", flush=True)
    
    # Добавляем текущую директорию в PYTHONPATH
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    os.environ['PYTHONPATH'] = os.environ.get('PYTHONPATH', '') + os.pathsep + current_dir
    
    print(flush=True)
    print("[INFO] Starting web server...", flush=True)
    print("[INFO] Open in browser: http://localhost:8080", flush=True)
    print(flush=True)
    print("[INFO] Press Ctrl+C to stop", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)
    
    # Импортируем и запускаем веб-приложение
    try:
        # [ERR-RUN-006] Импорт модуля web_app
        print("[DEBUG] Импорт web_app...", flush=True)
        sys.stdout.flush()
        
        print(f"[DEBUG] Текущая директория: {os.getcwd()}", flush=True)
        print(f"[DEBUG] PYTHONPATH: {sys.path[:3]}", flush=True)
        sys.stdout.flush()
        
        # Пробуем импортировать поэтапно
        print("[DEBUG] Шаг 1: Проверка базовых импортов...", flush=True)
        sys.stdout.flush()
        import flask
        print("[DEBUG] Flask импортирован", flush=True)
        sys.stdout.flush()
        
        print("[DEBUG] Шаг 2: Импорт web_app...", flush=True)
        sys.stdout.flush()
        import web_app
        print("[DEBUG] web_app импортирован успешно", flush=True)
        sys.stdout.flush()
        
        print("[DEBUG] Шаг 3: Проверка web_app.app...", flush=True)
        sys.stdout.flush()
        if not hasattr(web_app, 'app'):
            raise AttributeError("web_app.app не найден!")
        print("[DEBUG] web_app.app найден", flush=True)
        sys.stdout.flush()
        
        print("[DEBUG] Шаг 4: Запуск Flask сервера...", flush=True)
        print("[DEBUG] Flask server starting on http://0.0.0.0:8080", flush=True)
        sys.stdout.flush()
        
        # [ERR-RUN-007] Запуск Flask сервера
        print("[INFO] 🚀 Flask сервер запускается...", flush=True)
        print("[INFO] 📊 Откройте в браузере: http://localhost:8080", flush=True)
        print("[INFO] Для остановки нажмите Ctrl+C", flush=True)
        print(flush=True)
        sys.stdout.flush()
        
        # Автоматически открываем браузер через небольшую задержку
        def open_browser():
            import time
            import webbrowser
            time.sleep(1.5)  # Даем серверу время запуститься
            webbrowser.open('http://localhost:8080')
        
        import threading
        browser_thread = threading.Thread(target=open_browser, daemon=True)
        browser_thread.start()
        
        web_app.app.run(host='0.0.0.0', port=8080, debug=True, use_reloader=False)
    except KeyboardInterrupt:
        print(flush=True)
        print("[INFO] Server stopped by user", flush=True)
        print("[INFO] Graceful shutdown completed", flush=True)
        sys.exit(0)
    except Exception as e:
        print(flush=True)
        print(f"[ERR-RUN-007] [ERROR] Error starting server: {e}", flush=True)
        import traceback
        traceback.print_exc()
        print("\n" + "=" * 60, flush=True)
        print("ОШИБКА: Сервер не запустился", flush=True)
        print("=" * 60, flush=True)
        sys.stdout.flush()
        # Добавляем задержку, чтобы пользователь увидел ошибку
        try:
            import time
            time.sleep(2)
        except:
            pass
        # Не используем input() в неинтерактивном режиме
        try:
            if sys.stdin.isatty():
                input("\nPress Enter to exit...")
        except (EOFError, AttributeError):
            pass
        except Exception:
            pass
        sys.exit(1)

if __name__ == "__main__":
    main()

