#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Веб-интерфейс для визуализации данных Tinkoff Invest API (Sandbox)
Поддерживает Windows и автоматическую установку зависимостей
"""
import os
import sys
import signal
import atexit
from datetime import datetime, timedelta
from decimal import Decimal
from dataclasses import asdict

# Добавляем текущую директорию в PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, jsonify, request, make_response
from tinkoff.invest.sandbox.client import SandboxClient
from tinkoff.invest import CandleInterval, MoneyValue, OperationState, OrderDirection, OrderType, InstrumentIdType
from tinkoff.invest.schemas import GetTechAnalysisRequest, IndicatorType, IndicatorInterval, TypeOfPrice, Deviation, Smoothing
from tinkoff.invest.utils import quotation_to_decimal, money_to_decimal, decimal_to_quotation, now
from uuid import uuid4
import logging
from strategies_backtest import (
    backtest_strategy, Candle as BacktestCandle,
    walk_forward_analysis, export_backtest_results, compare_strategies
)
from strategy_optimizer import StrategyOptimizer, AdaptiveStrategy, OptimizedParams, GenerationData, save_optimized_strategy, load_optimized_strategy
from strategy_ab_tester import run_ab_tests_from_file, run_ab_test_on_candles, format_ab_test_results, ABTestResult
from strategy_auto_retrain import auto_retrain_with_weakened_filters, analyze_ab_test_results
from strategy_anti_overfit_optimizer import auto_optimize_until_profitable
from strategy_multi_timeframe_optimizer import optimize_multi_timeframe
from strategy_smart_optimizer import optimize_with_filter_analysis, adaptive_optimize_with_auto_filter_adjustment
from strategy_archiver import process_new_strategy, archive_strategy
from strategy_validator import is_valid_strategy, validate_strategy_detailed
from instrument_screener import InstrumentScreener, screen_instruments_for_strategy
from advanced_strategy_optimizer import (
    AdvancedStrategyOptimizer, StrategyParameterConfig, ParameterRange, BooleanParameter,
    save_optimization_result, load_optimization_result, get_generation_visualization_data
)
try:
    from strategy_improver import StrategyImprover
except ImportError:
    StrategyImprover = None
try:
    from best_strategy_finder import BestStrategyFinder
except ImportError:
    BestStrategyFinder = None
from auto_trader import start_auto_trader, stop_auto_trader, get_trader_status, get_trader_logs, get_trader_chart_data
import json
import os
import glob
import numpy as np
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_max_period_for_interval(interval_str: str) -> int:
    """
    Получить максимальный период запроса в днях для интервала свечей
    
    ВАЖНО: Это лимиты API Tinkoff на ОДИН запрос get_candles.
    Для загрузки большего периода нужно делать несколько запросов (чанкование).
    
    Args:
        interval_str: строка интервала ('minute', '5minute', '15minute', 'hour', 'day')
    
    Returns:
        максимальный период в днях для одного запроса
    """
    # Реальные лимиты API Tinkoff (на один запрос):
    # https://tinkoff.github.io/investAPI/marketdata/#getcandles
    max_days_map = {
        'minute': 1,       # 1 день для минутных свечей
        '5minute': 1,      # 1 день для 5-минутных свечей  
        '15minute': 1,     # 1 день для 15-минутных свечей
        'hour': 7,         # 7 дней (1 неделя) для часовых свечей
        'day': 365,        # 1 год для дневных свечей
    }
    return max_days_map.get(interval_str, 7)


def validate_period_for_interval(years: float, interval_str: str) -> tuple[bool, str, float]:
    """
    Проверить, не превышает ли период запроса максимальный для интервала
    
    Args:
        years: количество лет истории
        interval_str: строка интервала
    
    Returns:
        (is_valid, error_message, suggested_years)
    """
    max_days = get_max_period_for_interval(interval_str)
    requested_days = years * 365
    
    # Для интервала "hour" API Tinkoff может не принимать ровно 365 дней
    # Поэтому для "hour" максимальный период = 364 дня (чуть меньше 1 года)
    # Для других интервалов используем небольшой запас
    tolerance = 0 if interval_str == 'hour' else 1
    if requested_days > (max_days + tolerance):
        # Вычисляем suggested_years более точно
        suggested_years = max_days / 365.0
        # Для интервала "hour" округляем до 3 знаков после запятой для точности
        if interval_str == 'hour':
            suggested_years = round(suggested_years, 3)
        error_msg = (
            f'Превышен максимальный период запроса для интервала "{interval_str}". '
            f'Максимальный период: {max_days} дней. '
            f'Уменьшите период запроса или используйте интервал "День" для больших периодов.'
        )
        return False, error_msg, suggested_years
    
    return True, '', years

def convert_to_native_types(obj):
    """Конвертирует numpy типы и другие не-JSON-совместимые типы в нативные Python типы"""
    if obj is None:
        return None
    elif isinstance(obj, bool):
        return bool(obj)  # Явно конвертируем в Python bool
    elif isinstance(obj, np.bool_):
        return bool(obj)  # numpy bool в Python bool
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (datetime, timedelta)):
        return obj.isoformat()
    elif isinstance(obj, Decimal):
        return float(obj)
    else:
        return obj

app = Flask(__name__)

# Настройка Content Security Policy для разрешения необходимых подключений
@app.after_request
def set_csp_header(response):
    """Устанавливает заголовки Content Security Policy"""
    # Разрешаем подключения к нашему API, CDN и внешним сервисам
    csp_policy = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net https://cdn.plot.ly; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "font-src 'self' https://cdn.jsdelivr.net data:; "
        "img-src 'self' data: https:; "
        "connect-src 'self' https://invest-public-api.tinkoff.ru https://sandbox-invest-public-api.tinkoff.ru https://cdn.jsdelivr.net https://cdn.plot.ly; "
        "frame-ancestors 'self'; "
        "base-uri 'self';"
    )
    response.headers['Content-Security-Policy'] = csp_policy
    return response

def get_client():
    """Создает клиент для работы с API"""
    # [ERR-WEB-010] Проверка токена INVEST_TOKEN
    token = os.environ.get("INVEST_TOKEN")
    if not token:
        raise ValueError("[ERR-WEB-010] INVEST_TOKEN не установлен")
    # [ERR-WEB-011] Создание SandboxClient
    return SandboxClient(token)

@app.route('/')
def index():
    """Главная страница"""
    try:
        # [ERR-WEB-001] Рендеринг главной страницы
        return render_template('index.html')
    except Exception as e:
        logger.error(f"[ERR-WEB-001] Error rendering index.html: {e}", exc_info=True)
        return f"""
        <html>
        <head><title>Ошибка</title></head>
        <body>
            <h1>Ошибка загрузки страницы</h1>
            <p>Произошла ошибка при загрузке главной страницы.</p>
            <p><strong>Детали ошибки:</strong> {str(e)}</p>
            <p>Проверьте логи сервера для получения дополнительной информации.</p>
        </body>
        </html>
        """, 500

@app.route('/api/accounts')
def get_accounts():
    """Получить список аккаунтов"""
    try:
        # [ERR-WEB-012] Получение списка аккаунтов
        with get_client() as client:
            accounts_response = client.users.get_accounts()
            accounts = []
            for acc in accounts_response.accounts:
                accounts.append({
                    'id': acc.id,
                    'name': acc.name,
                    'type': str(acc.type),
                    'status': str(acc.status),
                })
            return jsonify({'success': True, 'accounts': accounts})
    except Exception as e:
        logger.error(f"[ERR-WEB-012] Error getting accounts: {e}", exc_info=True)
        return jsonify({'success': False, 'error': f'[ERR-WEB-012] {str(e)}'}), 500

@app.route('/api/accounts/create', methods=['POST'])
def create_account():
    """Создать новый sandbox аккаунт"""
    try:
        data = request.get_json() or {}
        account_name = data.get('name', '')
        
        with get_client() as client:
            response = client.sandbox.open_sandbox_account(name=account_name)
            return jsonify({
                'success': True,
                'account_id': response.account_id,
                'message': 'Аккаунт успешно создан'
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/portfolio/<account_id>')
def get_portfolio(account_id):
    """Получить портфель по account_id"""
    try:
        with get_client() as client:
            portfolio = client.operations.get_portfolio(account_id=account_id)
            
            # Конвертируем данные портфеля
            portfolio_data = {
                'account_id': portfolio.account_id,
                'total_amount_portfolio': float(money_to_decimal(portfolio.total_amount_portfolio)) if portfolio.total_amount_portfolio else 0,
                'expected_yield': float(quotation_to_decimal(portfolio.expected_yield)) if portfolio.expected_yield else 0,
                'daily_yield': float(money_to_decimal(portfolio.daily_yield)) if portfolio.daily_yield else 0,
                'positions': []
            }
            
            for pos in portfolio.positions:
                position_data = {
                    'figi': pos.figi,
                    'instrument_type': pos.instrument_type,
                    'quantity': float(quotation_to_decimal(pos.quantity)),
                    'average_position_price': float(quotation_to_decimal(pos.average_position_price)) if pos.average_position_price else 0,
                    'expected_yield': float(quotation_to_decimal(pos.expected_yield)) if pos.expected_yield else 0,
                }
                
                # Получаем информацию об инструменте
                try:
                    instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=pos.figi)
                    if instrument:
                        position_data['ticker'] = instrument.instrument.ticker
                        position_data['name'] = instrument.instrument.name
                except Exception as e:
                    logger.warning(f"Could not get instrument info for {pos.figi}: {e}")
                    position_data['ticker'] = pos.figi[:10]
                    position_data['name'] = pos.figi
                
                portfolio_data['positions'].append(position_data)
            
            return jsonify({'success': True, 'portfolio': portfolio_data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/candles')
def get_candles():
    """Получить свечи для графика"""
    try:
        figi = request.args.get('figi', 'BBG004730N88')  # По умолчанию SBER
        interval = request.args.get('interval', 'hour')
        days = int(request.args.get('days', 7))
        
        # Маппинг интервалов
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        
        candle_interval = interval_map.get(interval, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            candles_data = []
            for candle in candles_response.candles:
                candles_data.append({
                    'time': candle.time.isoformat(),
                    'open': float(quotation_to_decimal(candle.open)),
                    'high': float(quotation_to_decimal(candle.high)),
                    'low': float(quotation_to_decimal(candle.low)),
                    'close': float(quotation_to_decimal(candle.close)),
                    'volume': candle.volume,
                })
            
                # Получаем название инструмента
                try:
                    instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=figi)
                    instrument_name = instrument.instrument.name if instrument else figi
                    instrument_ticker = instrument.instrument.ticker if instrument else figi[:10]
                except Exception as e:
                    logger.warning(f"Could not get instrument info for {figi}: {e}")
                    instrument_name = figi
                    instrument_ticker = figi[:10]
            
            return jsonify({
                'success': True,
                'candles': candles_data,
                'instrument_name': instrument_name,
                'instrument_ticker': instrument_ticker,
                'figi': figi
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/instruments/search', methods=['GET'])
def search_instruments():
    """Поиск инструментов по тикеру"""
    try:
        query = request.args.get('q', '')
        if not query:
            return jsonify({'success': True, 'instruments': []})
        
        with get_client() as client:
            response = client.instruments.find_instrument(query=query)
            instruments = []
            for instr in response.instruments[:20]:  # Ограничиваем 20 результатами
                instruments.append({
                    'figi': instr.figi,
                    'ticker': instr.ticker,
                    'name': instr.name,
                    'type': str(instr.instrument_type),
                })
            return jsonify({'success': True, 'instruments': instruments})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/instruments/screen', methods=['POST'])
def screen_instruments_api():
    """Скрининг инструментов для автоматического отбора подходящих бумаг"""
    try:
        data = request.get_json() or {}
        
        # Параметры скрининга
        max_instruments = int(data.get('max_instruments', 50))
        # min_score теперь используется как ограничение снизу: 0 = вернуть топ-N с максимальным рейтингом
        min_score = float(data.get('min_score', 0.0))
        days = int(data.get('days', 30))
        interval_str = data.get('interval', 'hour')
        
        # Конвертируем интервал
        interval_map = {
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
            '4hour': CandleInterval.CANDLE_INTERVAL_4_HOUR,
        }
        interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        logger.info(f"[SCREENER] Запуск скрининга: max_instruments={max_instruments}, min_score={min_score}, days={days}, interval={interval_str}")
        
        # Получаем токен
        token = os.environ.get("INVEST_TOKEN")
        if not token:
            logger.error("[SCREENER] INVEST_TOKEN не установлен")
            return jsonify({'success': False, 'error': 'INVEST_TOKEN не установлен'}), 500
        
        logger.info(f"[SCREENER] Токен получен, длина: {len(token)} символов")
        
        try:
            # Запускаем скрининг
            logger.info("[SCREENER] Вызов screen_instruments_for_strategy...")
            results = screen_instruments_for_strategy(
                token=token,
                max_instruments=max_instruments,
                min_score=min_score,
                days=days,
                interval=interval,
            )
            
            logger.info(f"[SCREENER] Скрининг завершен. Найдено {len(results)} подходящих инструментов")
            
            return jsonify({
                'success': True,
                'instruments': results,
                'count': len(results),
            })
        except Exception as screener_error:
            logger.error(f"[SCREENER] Ошибка в screen_instruments_for_strategy: {screener_error}", exc_info=True)
            raise
    
    except Exception as e:
        error_msg = str(e)
        logger.error(f"[SCREENER] Ошибка при скрининге: {error_msg}", exc_info=True)
        logger.error(f"[SCREENER] Тип ошибки: {type(e).__name__}")
        return jsonify({
            'success': False, 
            'error': error_msg,
            'error_type': type(e).__name__
        }), 500

@app.route('/api/strategy/optimize_multiple', methods=['POST'])
def optimize_multiple_instruments_api():
    """Массовая оптимизация стратегии для лучших инструментов из скринера"""
    try:
        data = request.get_json() or {}
        
        # Параметры скрининга
        screener_max_instruments = int(data.get('screener_max_instruments', 50))
        screener_min_score = float(data.get('screener_min_score', 60.0))
        screener_days = int(data.get('screener_days', 30))
        screener_interval_str = data.get('screener_interval', 'hour')
        
        # Режим выбора инструментов
        selection_mode = data.get('selection_mode', 'auto')  # 'auto' или 'manual'
        manual_tickers = data.get('manual_tickers', '')  # Список тикеров через запятую
        top_instruments_count = int(data.get('top_instruments_count', 5))
        
        # Параметры оптимизации
        years = float(data.get('years', 1.0))
        interval_str = data.get('interval', 'hour')
        population_size = int(data.get('population_size', 30))
        generations = int(data.get('generations', 15))
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        validation_split = float(data.get('validation_split', 0.2))
        min_trades_per_month = float(data.get('min_trades_per_month', 20))
        
        logger.info(f"[MULTI-OPT] Запуск массовой оптимизации:")
        logger.info(f"  Скринер: max={screener_max_instruments}, min_score={screener_min_score}, days={screener_days}")
        logger.info(f"  Топ инструментов для оптимизации: {top_instruments_count}")
        logger.info(f"  Параметры оптимизации: years={years}, interval={interval_str}, pop={population_size}, gen={generations}")
        
        # Получаем токен
        token = os.environ.get("INVEST_TOKEN")
        if not token:
            return jsonify({'success': False, 'error': 'INVEST_TOKEN не установлен'}), 500
        
        # Шаг 1: Запускаем скринер
        logger.info("[MULTI-OPT] Шаг 1: Запуск скринера инструментов...")
        interval_map = {
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
            '4hour': CandleInterval.CANDLE_INTERVAL_4_HOUR,
        }
        screener_interval = interval_map.get(screener_interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        # Режим выбора инструментов
        if selection_mode in ('manual', 'selected') and manual_tickers:
            # Режим ручного выбора или выбранных из скринера - используем указанные тикеры
            mode_name = "выбранных из скринера" if selection_mode == 'selected' else "ручного выбора"
            logger.info(f"[MULTI-OPT] Режим {mode_name}: {manual_tickers}")
            ticker_list = [t.strip().upper() for t in manual_tickers.split(',') if t.strip()]
            
            if not ticker_list:
                return jsonify({'success': False, 'error': 'Не указаны тикеры для оптимизации'}), 400
            
            # Получаем FIGI для каждого тикера
            top_instruments = []
            with SandboxClient(token) as client:
                # Сначала пробуем найти через find_instrument
                for ticker in ticker_list:
                    try:
                        # Пробуем найти инструмент по тикеру
                        instruments = client.instruments.find_instrument(query=ticker)
                        logger.info(f"[MULTI-OPT] Поиск {ticker}: найдено {len(instruments.instruments) if instruments.instruments else 0} результатов")
                        
                        if instruments.instruments:
                            found_but_filtered = False
                            for instr in instruments.instruments:
                                if instr.ticker.upper() == ticker.upper():
                                    # Проверяем exchange (гибкая проверка, как в скринере)
                                    is_moex = (instr.exchange == 'MOEX' or 
                                              instr.exchange == 'MOEX_MORNING' or 
                                              instr.exchange == 'MOEX_EVENING' or
                                              ('MOEX' in instr.exchange.upper() if instr.exchange else False))
                                    
                                    if is_moex:
                                        top_instruments.append({
                                            'ticker': ticker,
                                            'figi': instr.figi,
                                            'name': instr.name,
                                        })
                                        logger.info(f"[MULTI-OPT] ✅ Найден {ticker}: {instr.figi} ({instr.name}), exchange={instr.exchange}")
                                        break
                                    else:
                                        found_but_filtered = True
                                        logger.debug(f"[MULTI-OPT] {ticker} найден, но exchange={instr.exchange} не MOEX")
                            
                            if not any(t['ticker'] == ticker for t in top_instruments):
                                if found_but_filtered:
                                    # Найдем инструмент для логирования exchange
                                    for instr in instruments.instruments:
                                        if instr.ticker.upper() == ticker.upper():
                                            logger.warning(f"[MULTI-OPT] ⚠️ Инструмент {ticker} найден, но не на MOEX (exchange={instr.exchange})")
                                            break
                                else:
                                    logger.warning(f"[MULTI-OPT] ⚠️ Инструмент {ticker} не найден среди результатов поиска. Найдено {len(instruments.instruments)} результатов, но тикер не совпадает")
                                    # Логируем первые несколько найденных тикеров для отладки
                                    if instruments.instruments:
                                        found_tickers = [instr.ticker for instr in instruments.instruments[:5]]
                                        found_exchanges = [instr.exchange for instr in instruments.instruments[:5]]
                                        logger.debug(f"[MULTI-OPT] Найденные тикеры (первые 5): {list(zip(found_tickers, found_exchanges))}")
                        else:
                            logger.warning(f"[MULTI-OPT] ⚠️ Инструмент {ticker} не найден через find_instrument - API не вернул результатов")
                    except Exception as e:
                        logger.error(f"[MULTI-OPT] ❌ Ошибка при поиске {ticker} через find_instrument: {e}", exc_info=True)
                
                # Если какие-то инструменты не найдены, пробуем альтернативный способ - через get_shares
                not_found_tickers = [t for t in ticker_list if not any(tf['ticker'] == t for tf in top_instruments)]
                if not_found_tickers:
                    logger.info(f"[MULTI-OPT] Пробуем альтернативный способ поиска для: {not_found_tickers}")
                    try:
                        # Получаем все акции и ищем по тикерам
                        shares_response = client.instruments.shares()  # Получаем все акции
                        logger.info(f"[MULTI-OPT] Получено {len(shares_response.instruments)} акций через get_shares")
                        
                        for ticker in not_found_tickers:
                            for share in shares_response.instruments:
                                if share.ticker.upper() == ticker.upper():
                                    # Проверяем exchange (гибкая проверка)
                                    is_moex = (share.exchange == 'MOEX' or 
                                              share.exchange == 'MOEX_MORNING' or 
                                              share.exchange == 'MOEX_EVENING' or
                                              ('MOEX' in share.exchange.upper() if share.exchange else False))
                                    
                                    if is_moex:
                                        top_instruments.append({
                                            'ticker': ticker,
                                            'figi': share.figi,
                                            'name': share.name,
                                        })
                                        logger.info(f"[MULTI-OPT] ✅ Найден {ticker} через get_shares: {share.figi} ({share.name}), exchange={share.exchange}")
                                        break
                    except Exception as e:
                        logger.error(f"[MULTI-OPT] ❌ Ошибка при альтернативном поиске через get_shares: {e}", exc_info=True)
            
            if not top_instruments:
                return jsonify({
                    'success': False,
                    'error': f'Не удалось найти инструменты по указанным тикерам: {", ".join(ticker_list)}'
                }), 400
            
            logger.info(f"[MULTI-OPT] Выбрано {len(top_instruments)} инструментов: {[t['ticker'] for t in top_instruments]}")
        else:
            # Автоматический режим - используем скринер
            screened_instruments = screen_instruments_for_strategy(
                token=token,
                max_instruments=screener_max_instruments,
                min_score=screener_min_score,
                days=screener_days,
                interval=screener_interval,
            )
            
            if not screened_instruments:
                # Пробуем с более низким рейтингом, чтобы понять, есть ли вообще инструменты
                logger.warning(f"[MULTI-OPT] Не найдено инструментов с рейтингом >= {screener_min_score}. Пробуем с рейтингом >= 30...")
                screened_instruments_lower = screen_instruments_for_strategy(
                    token=token,
                    max_instruments=screener_max_instruments,
                    min_score=30.0,  # Пробуем с более низким рейтингом
                    days=screener_days,
                    interval=screener_interval,
                )
                
                if screened_instruments_lower:
                    # Найдены инструменты с более низким рейтингом
                    # screened_instruments_lower - список словарей (возвращается из screen_instruments_for_strategy)
                    try:
                        max_score_found = max(
                            s.get('score', 0) if isinstance(s, dict) else getattr(s, 'score', 0)
                            for s in screened_instruments_lower
                        ) if screened_instruments_lower else 0
                    except (ValueError, TypeError) as e:
                        logger.warning(f"[MULTI-OPT] Ошибка при вычислении max_score_found: {e}")
                        max_score_found = 30.0  # Дефолтное значение
                    return jsonify({
                        'success': False,
                        'error': f'Скринер не нашел инструментов с рейтингом >= {screener_min_score}. '
                                 f'Найдено {len(screened_instruments_lower)} инструментов с рейтингом >= 30. '
                                 f'Максимальный найденный рейтинг: {max_score_found:.1f}. '
                                 f'Рекомендуется уменьшить максимальный рейтинг до {max(30.0, max_score_found - 5):.1f} или ниже.',
                        'suggestion': f'Уменьшите максимальный рейтинг до {max(30.0, max_score_found - 5):.1f}',
                        'max_score_found': max_score_found,
                        'instruments_found': len(screened_instruments_lower),
                    }), 400
                else:
                    # Вообще не найдено инструментов - возможно проблема с API или сетью
                    return jsonify({
                        'success': False,
                        'error': 'Скринер не нашел подходящих инструментов. Возможные причины:\n'
                                 '• Проблемы с сетью или VPN (отключите VPN и попробуйте снова)\n'
                                 '• Недостаточно данных в Sandbox (попробуйте увеличить период истории)\n'
                                 '• Слишком строгие критерии (уменьшите максимальный рейтинг до 30-40)',
                        'suggestion': 'Попробуйте:\n1. Отключить VPN\n2. Увеличить период истории для скринера\n3. Уменьшить максимальный рейтинг до 30-40',
                    }), 400
            
            logger.info(f"[MULTI-OPT] Скринер нашел {len(screened_instruments)} инструментов")
            
            # Шаг 2: Выбираем топ-N инструментов из результатов скринера
            # Если найдено меньше, чем запрошено, используем все найденные
            actual_count = min(len(screened_instruments), top_instruments_count)
            # screen_instruments_for_strategy возвращает список словарей, не объекты
            top_instruments = [{'ticker': s['ticker'], 'figi': s['figi'], 'name': s['name']} 
                             for s in screened_instruments[:actual_count]]
            
            if len(screened_instruments) < top_instruments_count:
                logger.warning(f"[MULTI-OPT] ВНИМАНИЕ: Запрошено {top_instruments_count} инструментов, но скринер нашел только {len(screened_instruments)}. "
                              f"Будет оптимизировано {actual_count} инструментов.")
                logger.warning(f"[MULTI-OPT] Возможные причины:")
                logger.warning(f"  - Недостаточно данных в Sandbox для большинства инструментов")
                logger.warning(f"  - Слишком строгие критерии скринера (попробуйте уменьшить максимальный рейтинг)")
                logger.warning(f"  - Ограничения Sandbox API (не все инструменты имеют исторические данные)")
        
        logger.info(f"[MULTI-OPT] Выбрано {len(top_instruments)} топ инструментов для оптимизации")
        
        # Шаг 3: Оптимизируем стратегию для каждого инструмента
        results = []
        interval_map_opt = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map_opt.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        # Импортируем необходимые модули
        from examples.strategies.breakout_strategy import BreakoutStrategy
        from strategy_smart_optimizer import adaptive_optimize_with_auto_filter_adjustment
        from strategy_optimizer import StrategyOptimizer
        from strategies_backtest import backtest_strategy
        
        for i, instrument in enumerate(top_instruments, 1):
            figi = instrument['figi']
            ticker = instrument['ticker']
            logger.info(f"[MULTI-OPT] [{i}/{len(top_instruments)}] Оптимизация для {ticker} ({figi})...")
            
            try:
                # Загружаем свечи
                with get_client() as client:
                    to_date = now()
                    actual_days = int(years * 365)
                    from_date = to_date - timedelta(days=actual_days)
                    
                    logger.info(f"[MULTI-OPT] {ticker}: Загрузка данных с {from_date} по {to_date}")
                    
                    # Загружаем свечи порциями
                    chunk_days_map = {
                        CandleInterval.CANDLE_INTERVAL_1_MIN: 1,
                        CandleInterval.CANDLE_INTERVAL_5_MIN: 1,
                        CandleInterval.CANDLE_INTERVAL_15_MIN: 1,
                        CandleInterval.CANDLE_INTERVAL_HOUR: 7,
                        CandleInterval.CANDLE_INTERVAL_DAY: 365,
                    }
                    chunk_days = chunk_days_map.get(candle_interval, 7)
                    
                    all_candles = []
                    current_from = from_date
                    
                    while current_from < to_date:
                        current_to = min(current_from + timedelta(days=chunk_days), to_date)
                        try:
                            candles_response = client.market_data.get_candles(
                                instrument_id=figi,
                                from_=current_from,
                                to=current_to,
                                interval=candle_interval
                            )
                            if candles_response.candles:
                                all_candles.extend(candles_response.candles)
                        except Exception as e:
                            logger.warning(f"[MULTI-OPT] {ticker}: Ошибка загрузки свечей для периода {current_from}-{current_to}: {e}")
                        current_from = current_to
                    
                    # Конвертируем в формат для бэктестинга
                    backtest_candles = []
                    for candle in all_candles:
                        backtest_candles.append(BacktestCandle(
                            time=candle.time,
                            open=float(quotation_to_decimal(candle.open)),
                            high=float(quotation_to_decimal(candle.high)),
                            low=float(quotation_to_decimal(candle.low)),
                            close=float(quotation_to_decimal(candle.close)),
                            volume=candle.volume,
                        ))
                
                if not backtest_candles or len(backtest_candles) < 100:
                    logger.warning(f"[MULTI-OPT] {ticker}: недостаточно данных ({len(backtest_candles) if backtest_candles else 0} свечей)")
                    results.append({
                        'figi': figi,
                        'ticker': ticker,
                        'name': instrument.get('name', ticker),
                        'success': False,
                        'error': f'Недостаточно данных: {len(backtest_candles) if backtest_candles else 0} свечей',
                        'score': instrument.get('score', 0.0),
                    })
                    continue
                
                logger.info(f"[MULTI-OPT] {ticker}: Загружено {len(backtest_candles)} свечей, запуск оптимизации...")
                
                # Запускаем адаптивную оптимизацию
                optimal_params, generations_data, filter_analysis = adaptive_optimize_with_auto_filter_adjustment(
                    candles=backtest_candles,
                    strategy_class=BreakoutStrategy,
                    initial_balance=initial_balance,
                    commission=commission,
                    population_size=population_size,
                    generations=generations,
                    validation_split=validation_split,
                    initial_params=None,
                    min_trades_per_month=min_trades_per_month,
                    max_drawdown_pct=15.0,
                    min_profit_pct=5.0,
                    max_iterations=3,
                )
                
                # Валидация
                optimizer = StrategyOptimizer(
                    candles=backtest_candles,
                    initial_balance=initial_balance,
                    commission=commission,
                    validation_split=validation_split,
                )
                
                train_candles, val_candles = optimizer.train_candles, optimizer.val_candles
                
                # Создаем стратегию с оптимальными параметрами
                # Поддержка обратной совместимости со старыми названиями
                strategy_params_dict = {
                    'ema_fast_len': getattr(optimal_params, 'ema_fast_len', getattr(optimal_params, 'kama_len', 20)),
                    'ema_slow_len': getattr(optimal_params, 'ema_slow_len', getattr(optimal_params, 'kama_slow', 50)),
                    'range_len': getattr(optimal_params, 'range_len', 3),
                    'atr_len': optimal_params.atr_len,
                    'sl_atr': getattr(optimal_params, 'sl_atr', getattr(optimal_params, 'atr_sl_mult', getattr(optimal_params, 'entry_mult', 1.0))),
                    'tp_r': getattr(optimal_params, 'tp_r', getattr(optimal_params, 'exit_mult', 1.8)),
                    'body_atr_threshold': getattr(optimal_params, 'body_atr_threshold', getattr(optimal_params, 'body_atr_mult', 0.5)),
                    'atr_phase_len': optimal_params.atr_phase_len,
                    'atr_phase_mult': optimal_params.atr_phase_mult,
                    'bias': getattr(optimal_params, 'bias', 1.0),
                }
                
                strategy = BreakoutStrategy(**strategy_params_dict)
                
                # Бэктест на валидации
                val_result = backtest_strategy(
                    strategy=strategy,
                    candles=val_candles,
                    initial_balance=initial_balance,
                    commission=commission,
                )
                
                # Сохраняем результаты
                results.append({
                    'figi': figi,
                    'ticker': ticker,
                    'name': instrument.get('name', ticker),
                    'success': True,
                    'score': instrument.get('score', 0.0),
                    'screener_score': instrument.get('score', 0.0),
                    'optimization_result': {
                        'total_profit_pct': optimal_params.total_profit_pct,
                        'max_drawdown_pct': optimal_params.max_drawdown_pct,
                        'win_rate': optimal_params.win_rate,
                        'total_trades': optimal_params.total_trades,
                        'sharpe_ratio': optimal_params.sharpe_ratio,
                    },
                    'validation_result': {
                        'total_profit_pct': val_result.total_profit_pct if val_result else 0.0,
                        'max_drawdown_pct': val_result.max_drawdown_pct if val_result else 0.0,
                        'win_rate': val_result.win_rate if val_result else 0.0,
                        'total_trades': val_result.total_trades if val_result else 0,
                    },
                    'params': strategy_params_dict,
                })
                
                logger.info(f"[MULTI-OPT] {ticker}: ✅ Оптимизация завершена. Прибыль: {optimal_params.total_profit_pct:.2f}%")
                
            except Exception as e:
                logger.error(f"[MULTI-OPT] {ticker}: ❌ Ошибка оптимизации: {e}", exc_info=True)
                results.append({
                    'figi': figi,
                    'ticker': ticker,
                    'name': instrument.get('name', ticker),
                    'success': False,
                    'error': str(e),
                    'score': instrument.get('score', 0.0),
                })
        
        # Шаг 4: Сортируем результаты по прибыли валидации
        successful_results = [r for r in results if r.get('success', False)]
        successful_results.sort(
            key=lambda x: x.get('validation_result', {}).get('total_profit_pct', 0.0),
            reverse=True
        )
        
        logger.info(f"[MULTI-OPT] ✅ Массовая оптимизация завершена:")
        logger.info(f"  Успешно: {len(successful_results)}/{len(results)}")
        if successful_results:
            logger.info(f"  Лучший инструмент: {successful_results[0]['ticker']} - прибыль: {successful_results[0]['validation_result']['total_profit_pct']:.2f}%")
        
        response_data = {
            'success': True,
            'results': results,
            'successful_count': len(successful_results),
            'total_count': len(results),
            'best_instrument': successful_results[0] if successful_results else None,
        }
        
        # Добавляем предупреждение, если найдено меньше инструментов, чем запрошено (только для автоматического режима)
        if selection_mode == 'auto' and 'screened_instruments' in locals() and len(screened_instruments) < top_instruments_count:
            response_data['warning'] = {
                'message': f'Запрошено {top_instruments_count} инструментов, но скринер нашел только {len(screened_instruments)}. Будет оптимизировано {len(top_instruments)} инструментов.',
                'requested_count': top_instruments_count,
                'found_count': len(screened_instruments),
                'optimized_count': len(top_instruments),
                'suggestion': 'Попробуйте уменьшить максимальный рейтинг скринера (например, до 30-35) или увеличьте период анализа'
            }
        
        return jsonify(response_data)
    
    except Exception as e:
        logger.error(f"[MULTI-OPT] Ошибка массовой оптимизации: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e),
            'error_type': type(e).__name__
        }), 500

@app.route('/api/user/info')
def get_user_info():
    """Получить информацию о пользователе"""
    try:
        with get_client() as client:
            user_info = client.users.get_info()
            return jsonify({
                'success': True,
                'user': {
                    'premium_status': user_info.premium_status,
                    'qualified_for_work_with': list(user_info.qualified_for_work_with) if user_info.qualified_for_work_with else [],
                }
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/positions/<account_id>')
def get_positions(account_id):
    """Получить позиции по account_id"""
    try:
        with get_client() as client:
            positions = client.operations.get_positions(account_id=account_id)
            
            positions_data = {
                'account_id': positions.account_id,
                'money': [],
                'securities': [],
                'futures': [],
                'options': []
            }
            
            # Денежные позиции
            for money in positions.money:
                positions_data['money'].append({
                    'currency': money.currency,
                    'value': float(money_to_decimal(money))
                })
            
            # Ценные бумаги
            for sec in positions.securities:
                position_info = {
                    'figi': sec.figi,
                    'balance': float(quotation_to_decimal(sec.balance)),
                    'blocked': float(quotation_to_decimal(sec.blocked)) if sec.blocked else 0,
                    'instrument_type': str(sec.instrument_type),
                }
                # Получаем информацию об инструменте
                try:
                    instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=sec.figi)
                    if instrument:
                        position_info['ticker'] = instrument.instrument.ticker
                        position_info['name'] = instrument.instrument.name
                except Exception as e:
                    logger.warning(f"Could not get instrument info for {sec.figi}: {e}")
                    position_info['ticker'] = sec.figi[:10]
                    position_info['name'] = sec.figi
                
                positions_data['securities'].append(position_info)
            
            return jsonify({'success': True, 'positions': positions_data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/operations/<account_id>')
def get_operations(account_id):
    """Получить операции по account_id"""
    try:
        days = int(request.args.get('days', 30))
        figi = request.args.get('figi', '')
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            operations = client.operations.get_operations(
                account_id=account_id,
                from_=from_date,
                to=to_date,
                figi=figi if figi else '',
                state=OperationState.OPERATION_STATE_EXECUTED
            )
            
            operations_data = []
            for op in operations.operations:
                op_data = {
                    'id': op.id,
                    'parent_operation_id': op.parent_operation_id if op.parent_operation_id else '',
                    'currency': op.currency,
                    'payment': float(money_to_decimal(op.payment)) if op.payment else 0,
                    'price': float(money_to_decimal(op.price)) if op.price else 0,
                    'state': str(op.state),
                    'quantity': op.quantity,
                    'quantity_rest': op.quantity_rest,
                    'figi': op.figi if op.figi else '',
                    'instrument_type': str(op.instrument_type),
                    'date': op.date.isoformat() if op.date else '',
                    'operation_type': str(op.operation_type),
                    'trades': []
                }
                
                # Информация об инструменте
                if op.figi:
                    try:
                        instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=op.figi)
                        if instrument:
                            op_data['ticker'] = instrument.instrument.ticker
                            op_data['name'] = instrument.instrument.name
                    except Exception as e:
                        logger.warning(f"Could not get instrument info for {op.figi}: {e}")
                        op_data['ticker'] = op.figi[:10]
                        op_data['name'] = op.figi
                
                operations_data.append(op_data)
            
            return jsonify({'success': True, 'operations': operations_data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/orders/<account_id>')
def get_orders(account_id):
    """Получить заявки по account_id"""
    try:
        with get_client() as client:
            orders = client.orders.get_orders(account_id=account_id)
            
            orders_data = []
            for order in orders.orders:
                order_data = {
                    'order_id': order.order_id,
                    'figi': order.figi,
                    'direction': str(order.direction),
                    'order_type': str(order.order_type),
                    'quantity': order.quantity,
                    'initial_order_price': float(quotation_to_decimal(order.initial_order_price)) if order.initial_order_price else 0,
                    'executed_order_price': float(quotation_to_decimal(order.executed_order_price)) if order.executed_order_price else 0,
                    'total_order_amount': float(money_to_decimal(order.total_order_amount)) if order.total_order_amount else 0,
                    'initial_commission': float(money_to_decimal(order.initial_commission)) if order.initial_commission else 0,
                    'executed_commission': float(money_to_decimal(order.executed_commission)) if order.executed_commission else 0,
                    'aci_value': float(money_to_decimal(order.aci_value)) if order.aci_value else 0,
                    'instrument_type': str(order.instrument_type),
                    'order_date': order.order_date.isoformat() if order.order_date else '',
                    'execution_report_status': str(order.execution_report_status),
                    'lots_requested': order.lots_requested,
                    'lots_executed': order.lots_executed,
                }
                
                # Информация об инструменте
                try:
                    instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=order.figi)
                    if instrument:
                        order_data['ticker'] = instrument.instrument.ticker
                        order_data['name'] = instrument.instrument.name
                except Exception as e:
                    logger.warning(f"Could not get instrument info for {order.figi}: {e}")
                    order_data['ticker'] = order.figi[:10]
                    order_data['name'] = order.figi
                
                orders_data.append(order_data)
            
            return jsonify({'success': True, 'orders': orders_data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/account/pay_in', methods=['POST'])
def pay_in():
    """Пополнить sandbox счет"""
    try:
        data = request.get_json() or {}
        account_id = data.get('account_id')
        amount = float(data.get('amount', 0))
        currency = data.get('currency', 'rub')
        
        if not account_id or amount <= 0:
            return jsonify({'success': False, 'error': 'Неверные параметры'}), 400
        
        with get_client() as client:
            # Конвертируем сумму в MoneyValue
            quotation = decimal_to_quotation(Decimal(str(amount)))
            money_value = MoneyValue(
                currency=currency,
                units=quotation.units,
                nano=quotation.nano
            )
            
            response = client.sandbox.sandbox_pay_in(
                account_id=account_id,
                amount=money_value
            )
            
            balance = float(money_to_decimal(response.balance)) if response.balance else 0
            
            return jsonify({
                'success': True,
                'balance': balance,
                'currency': currency,
                'message': 'Счет успешно пополнен'
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/instrument/<figi>')
def get_instrument_info(figi):
    """Получить информацию об инструменте по FIGI"""
    try:
        with get_client() as client:
            try:
                instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=figi)
                if instrument:
                    instr = instrument.instrument
                    return jsonify({
                        'success': True,
                        'figi': instr.figi,
                        'ticker': instr.ticker,
                        'name': instr.name,
                        'lot': instr.lot,
                        'currency': instr.currency,
                        'min_price_increment': float(quotation_to_decimal(instr.min_price_increment)) if instr.min_price_increment else 0,
                        'buy_available_flag': instr.buy_available_flag,
                        'sell_available_flag': instr.sell_available_flag,
                        'api_trade_available_flag': instr.api_trade_available_flag
                    })
            except Exception as e:
                logger.error(f"Error getting instrument {figi}: {e}")
                # Попробуем через поиск
                try:
                    response = client.instruments.find_instrument(query=figi)
                    if response.instruments:
                        instr = response.instruments[0]
                        return jsonify({
                            'success': True,
                            'figi': instr.figi,
                            'ticker': instr.ticker,
                            'name': instr.name,
                            'lot': 1,  # По умолчанию
                            'currency': 'rub',
                            'min_price_increment': 0.01,
                            'buy_available_flag': True,
                            'sell_available_flag': True,
                            'api_trade_available_flag': True
                        })
                except:
                    pass
            
            return jsonify({'success': False, 'error': 'Инструмент не найден'}), 404
    except Exception as e:
        logger.error(f"Error in get_instrument_info: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/last_price/<figi>')
def get_last_price(figi):
    """Получить последнюю цену по FIGI"""
    try:
        with get_client() as client:
            response = client.market_data.get_last_prices(figi=[figi])
            if response.last_prices:
                price_data = response.last_prices[0]
                return jsonify({
                    'success': True,
                    'figi': price_data.figi,
                    'price': float(quotation_to_decimal(price_data.price)) if price_data.price else 0,
                    'time': price_data.time.isoformat() if price_data.time else ''
                })
            return jsonify({'success': False, 'error': 'Цена не найдена'}), 404
    except Exception as e:
        logger.error(f"Error in get_last_price: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/account/balance/<account_id>')
def get_account_balance(account_id):
    """Получить баланс и доступные средства"""
    try:
        with get_client() as client:
            positions = client.operations.get_positions(account_id=account_id)
            portfolio = client.operations.get_portfolio(account_id=account_id)
            
            balance_data = {
                'money': [],
                'total_amount_portfolio': float(money_to_decimal(portfolio.total_amount_portfolio)) if portfolio.total_amount_portfolio else 0,
                'total_amount_currencies': float(money_to_decimal(portfolio.total_amount_currencies)) if portfolio.total_amount_currencies else 0,
                'securities': {}
            }
            
            # Денежные позиции
            for money in positions.money:
                balance_data['money'].append({
                    'currency': money.currency,
                    'value': float(money_to_decimal(money))
                })
            
            # Позиции по бумагам
            for sec in positions.securities:
                balance_data['securities'][sec.figi] = {
                    'balance': float(quotation_to_decimal(sec.balance)),
                    'available': float(quotation_to_decimal(sec.balance)) - float(quotation_to_decimal(sec.blocked)) if sec.blocked else float(quotation_to_decimal(sec.balance)),
                    'blocked': float(quotation_to_decimal(sec.blocked)) if sec.blocked else 0
                }
            
            return jsonify({'success': True, 'balance': balance_data})
    except Exception as e:
        logger.error(f"Error in get_account_balance: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/order/create', methods=['POST'])
def create_order():
    """Создать ордер (покупка/продажа) с проверками"""
    try:
        data = request.get_json() or {}
        account_id = data.get('account_id')
        figi = data.get('figi') or data.get('instrument_id', '')
        quantity = int(data.get('quantity', 0))
        direction_str = data.get('direction', 'BUY')
        order_type_str = data.get('order_type', 'MARKET')
        price = data.get('price')  # Optional для лимитных ордеров
        
        if not account_id or not figi or quantity <= 0:
            return jsonify({'success': False, 'error': 'Неверные параметры: укажите account_id, figi и quantity > 0'}), 400
        
        # Конвертируем направление
        direction_map = {
            'BUY': OrderDirection.ORDER_DIRECTION_BUY,
            'SELL': OrderDirection.ORDER_DIRECTION_SELL
        }
        direction = direction_map.get(direction_str.upper(), OrderDirection.ORDER_DIRECTION_BUY)
        
        # Конвертируем тип ордера
        order_type_map = {
            'MARKET': OrderType.ORDER_TYPE_MARKET,
            'LIMIT': OrderType.ORDER_TYPE_LIMIT,
            'BESTPRICE': OrderType.ORDER_TYPE_BESTPRICE
        }
        order_type = order_type_map.get(order_type_str.upper(), OrderType.ORDER_TYPE_MARKET)
        
        with get_client() as client:
            # Получаем информацию об инструменте
            try:
                instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=figi)
                if not instrument:
                    return jsonify({'success': False, 'error': 'Инструмент не найден'}), 404
                instr = instrument.instrument
                lot_size = instr.lot
                currency = instr.currency
                
                # Проверка доступности торговли
                if direction == OrderDirection.ORDER_DIRECTION_BUY and not instr.buy_available_flag:
                    return jsonify({'success': False, 'error': 'Покупка недоступна для этого инструмента'}), 400
                if direction == OrderDirection.ORDER_DIRECTION_SELL and not instr.sell_available_flag:
                    return jsonify({'success': False, 'error': 'Продажа недоступна для этого инструмента'}), 400
                if not instr.api_trade_available_flag:
                    return jsonify({'success': False, 'error': 'Торговля через API недоступна для этого инструмента'}), 400
            except Exception as e:
                logger.error(f"Error getting instrument info: {e}")
                lot_size = 1  # По умолчанию
                currency = 'rub'
            
            # Проверка кратности лоту
            if quantity % lot_size != 0:
                return jsonify({
                    'success': False, 
                    'error': f'Количество должно быть кратно лоту ({lot_size}). Укажите количество, кратное {lot_size}'
                }), 400
            
            # Получаем баланс и позиции
            positions = client.operations.get_positions(account_id=account_id)
            portfolio = client.operations.get_portfolio(account_id=account_id)
            
            # Проверки перед созданием ордера
            if direction == OrderDirection.ORDER_DIRECTION_BUY:
                # Проверка баланса для покупки
                available_money = 0
                for money in positions.money:
                    if money.currency.lower() == currency.lower():
                        available_money = float(money_to_decimal(money))
                        break
                
                # Получаем текущую цену для расчета стоимости
                try:
                    price_response = client.market_data.get_last_prices(figi=[figi])
                    if price_response.last_prices:
                        current_price = float(quotation_to_decimal(price_response.last_prices[0].price))
                        estimated_cost = current_price * quantity * lot_size
                        
                        if available_money < estimated_cost * 1.01:  # 1% запас на комиссию
                            return jsonify({
                                'success': False,
                                'error': f'Недостаточно средств. Доступно: {available_money:.2f} {currency.upper()}, требуется: ~{estimated_cost:.2f} {currency.upper()}'
                            }), 400
                except Exception as e:
                    logger.warning(f"Could not check price: {e}")
                    # Для лимитного ордера используем указанную цену
                    if order_type == OrderType.ORDER_TYPE_LIMIT and price:
                        estimated_cost = float(price) * quantity * lot_size
                        if available_money < estimated_cost * 1.01:
                            return jsonify({
                                'success': False,
                                'error': f'Недостаточно средств. Доступно: {available_money:.2f} {currency.upper()}, требуется: ~{estimated_cost:.2f} {currency.upper()}'
                            }), 400
                
            elif direction == OrderDirection.ORDER_DIRECTION_SELL:
                # Проверка доступного количества для продажи
                available_quantity = 0
                for sec in positions.securities:
                    if sec.figi == figi:
                        available_quantity = float(quotation_to_decimal(sec.balance))
                        blocked = float(quotation_to_decimal(sec.blocked)) if sec.blocked else 0
                        available_quantity = available_quantity - blocked
                        break
                
                required_quantity = quantity * lot_size
                if available_quantity < required_quantity:
                    return jsonify({
                        'success': False,
                        'error': f'Недостаточно бумаг для продажи. Доступно: {available_quantity:.0f}, требуется: {required_quantity:.0f} (лотов: {quantity})'
                    }), 400
            
            # Конвертируем цену если указана
            price_quotation = None
            if price and order_type == OrderType.ORDER_TYPE_LIMIT:
                price_quotation = decimal_to_quotation(Decimal(str(price)))
            
            response = client.orders.post_order(
                account_id=account_id,
                instrument_id=figi,
                quantity=quantity,
                direction=direction,
                order_type=order_type,
                order_id=str(uuid4()),
                price=price_quotation
            )
            
            return jsonify({
                'success': True,
                'order_id': response.order_id,
                'execution_report_status': str(response.execution_report_status),
                'message': 'Ордер создан успешно'
            })
    except Exception as e:
        logger.error(f"Error in create_order: {e}", exc_info=True)
        error_msg = str(e)
        # Улучшенная обработка ошибок
        if 'insufficient' in error_msg.lower() or 'недостаточно' in error_msg.lower():
            return jsonify({'success': False, 'error': f'Недостаточно средств или бумаг: {error_msg}'}), 400
        elif 'invalid' in error_msg.lower() or 'неверный' in error_msg.lower():
            return jsonify({'success': False, 'error': f'Неверные параметры: {error_msg}'}), 400
        else:
            return jsonify({'success': False, 'error': error_msg}), 500

@app.route('/api/order/cancel', methods=['POST'])
def cancel_order():
    """Отменить ордер"""
    try:
        data = request.get_json() or {}
        account_id = data.get('account_id')
        order_id = data.get('order_id')
        
        if not account_id or not order_id:
            return jsonify({'success': False, 'error': 'Неверные параметры'}), 400
        
        with get_client() as client:
            response = client.orders.cancel_order(
                account_id=account_id,
                order_id=order_id
            )
            
            return jsonify({
                'success': True,
                'time': response.time.isoformat() if response.time else '',
                'message': 'Ордер отменен'
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/indicators/<figi>')
def get_indicators(figi):
    """Получить технические индикаторы"""
    try:
        indicator_type_str = request.args.get('type', 'RSI')
        days = int(request.args.get('days', 7))
        
        # Маппинг типов индикаторов
        indicator_map = {
            'RSI': IndicatorType.INDICATOR_TYPE_RSI,
            'MACD': IndicatorType.INDICATOR_TYPE_MACD,
            'SMA': IndicatorType.INDICATOR_TYPE_SMA,
            'EMA': IndicatorType.INDICATOR_TYPE_EMA,
            'BB': IndicatorType.INDICATOR_TYPE_BB,
        }
        indicator_type = indicator_map.get(indicator_type_str.upper(), IndicatorType.INDICATOR_TYPE_RSI)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            # Получаем instrument_uid по figi
            try:
                instrument = client.instruments.get_instrument_by(id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI, id=figi)
                instrument_uid = instrument.instrument.uid if instrument else figi
            except Exception as e:
                logger.warning(f"Could not get instrument uid for {figi}: {e}")
                instrument_uid = figi
            
            request_obj = GetTechAnalysisRequest(
                indicator_type=indicator_type,
                instrument_uid=instrument_uid,
                from_=from_date,
                to=to_date,
                interval=IndicatorInterval.INDICATOR_INTERVAL_HOUR,
                type_of_price=TypeOfPrice.TYPE_OF_PRICE_CLOSE,
                length=14,  # Период для RSI и других индикаторов
                smoothing=Smoothing(fast_length=12, slow_length=26, signal_smoothing=9) if indicator_type == IndicatorType.INDICATOR_TYPE_MACD else None,
                deviation=Deviation(deviation_multiplier=decimal_to_quotation(Decimal('2.0'))) if indicator_type == IndicatorType.INDICATOR_TYPE_BB else None
            )
            
            response = client.market_data.get_tech_analysis(request=request_obj)
            
            indicators_data = []
            for indicator in response.technical_indicators:
                ind_data = {
                    'time': indicator.timestamp.isoformat() if indicator.timestamp else '',
                }
                if indicator.signal:
                    ind_data['signal'] = float(quotation_to_decimal(indicator.signal))
                if indicator.macd:
                    ind_data['macd'] = float(quotation_to_decimal(indicator.macd))
                if indicator.middle_band:
                    ind_data['middle_band'] = float(quotation_to_decimal(indicator.middle_band))
                if indicator.upper_band:
                    ind_data['upper_band'] = float(quotation_to_decimal(indicator.upper_band))
                if indicator.lower_band:
                    ind_data['lower_band'] = float(quotation_to_decimal(indicator.lower_band))
                indicators_data.append(ind_data)
            
            return jsonify({
                'success': True,
                'indicators': indicators_data,
                'indicator_type': indicator_type_str
            })
    except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/backtest', methods=['POST'])
def backtest_strategy_api():
    """Бэктест стратегии на исторических данных"""
    try:
        # [ERR-WEB-020] Получение данных запроса для бэктеста
        data = request.get_json() or {}
        figi = data.get('figi')
        strategy_type = data.get('strategy_type', '')
        days = int(data.get('days', 30))
        interval_str = data.get('interval', 'hour')
        
        # Параметры стратегии
        strategy_params = data.get('strategy_params', {})
        
        # Начальный баланс
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not figi:
            return jsonify({'success': False, 'error': '[ERR-WEB-020] Не указан FIGI'}), 400
        
        # [ERR-WEB-020-1] Проверка максимального периода для интервала
        max_days = get_max_period_for_interval(interval_str)
        if days > max_days:
            return jsonify({
                'success': False,
                'error': f'[ERR-WEB-020-1] Превышен максимальный период для интервала "{interval_str}". Максимальный период: {max_days} дней. Запрошено: {days} дней.'
            }), 400
        
        # Маппинг интервалов
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        with get_client() as client:
            # [ERR-WEB-021] Загрузка исторических данных для бэктеста
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            if not candles_response.candles:
                return jsonify({'success': False, 'error': '[ERR-WEB-021] Нет данных для тестирования'}), 404
            
            # [ERR-WEB-022] Конвертация свечей в формат для бэктестинга
            backtest_candles = []
            for candle in candles_response.candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # [ERR-WEB-023] Определяем стратегию для тестирования
            strategy = None
            strategy_file = data.get('strategy_file')
            
            if strategy_file:
                # Загружаем сохраненную стратегию
                try:
                    # [ERR-WEB-024] Загрузка стратегии из файла
                    loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                    
                    # ВАЖНО: ВСЕГДА создаем стратегию заново из параметров файла,
                    # чтобы гарантировать использование правильных параметров из файла
                    # Не используем loaded_strategy.strategy, так как он может быть создан с неправильными параметрами
                    from examples.strategies.breakout_strategy import BreakoutStrategy
                    
                    # Создаем стратегию из параметров вручную
                    params = loaded_strategy.optimized_params
                    strategy_params = {}
                    
                    # Маппинг параметров из OptimizedParams в BreakoutStrategy
                    # Поддержка обратной совместимости со старыми названиями (kama_len, kama_slow, atr_sl_mult, exit_mult, body_atr_mult)
                    strategy_params['ema_fast_len'] = int(getattr(params, 'ema_fast_len', getattr(params, 'kama_len', 20)))
                    strategy_params['ema_slow_len'] = int(getattr(params, 'ema_slow_len', getattr(params, 'kama_slow', 50)))
                    strategy_params['range_len'] = int(getattr(params, 'range_len', 3))
                    strategy_params['atr_len'] = params.atr_len
                    strategy_params['sl_atr'] = float(getattr(params, 'sl_atr', getattr(params, 'atr_sl_mult', getattr(params, 'entry_mult', 1.0))))
                    strategy_params['tp_r'] = float(getattr(params, 'tp_r', getattr(params, 'exit_mult', 1.8)))
                    strategy_params['body_atr_threshold'] = float(getattr(params, 'body_atr_threshold', getattr(params, 'body_atr_mult', 0.5)))
                    strategy_params['atr_phase_len'] = params.atr_phase_len
                    strategy_params['atr_phase_mult'] = params.atr_phase_mult
                    strategy_params['bias'] = float(getattr(params, 'bias', 1.0))
                    # range_len не сохраняется в OptimizedParams, используем дефолт или atr_phase_len
                    strategy_params['range_len'] = getattr(params, 'range_len', params.atr_phase_len if params.atr_phase_len <= 10 else 3)
                    # bias не сохраняется в OptimizedParams, используем дефолт
                    strategy_params['bias'] = getattr(params, 'bias', 1.0)
                    
                    logger.info(f"🔧 Создание BreakoutStrategy из параметров файла {strategy_file}: {strategy_params}")
                    strategy = BreakoutStrategy(**strategy_params)
                    logger.info(f"✅ Стратегия создана из параметров файла {strategy_file}, параметры: ema_fast={strategy.ema_fast_len}, ema_slow={strategy.ema_slow_len}, atr_len={strategy.atr_len}, sl_atr={strategy.sl_atr}, tp_r={strategy.tp_r}, body_atr={strategy.body_atr_threshold}, atr_phase_len={strategy.atr_phase_len}, atr_phase_mult={strategy.atr_phase_mult}, bias={strategy.bias}")
                except Exception as e:
                    logger.error(f"[ERR-WEB-024] Ошибка загрузки стратегии из файла {strategy_file}: {e}", exc_info=True)
                    return jsonify({
                        'success': False,
                        'error': f'[ERR-WEB-024] Не удалось загрузить стратегию из файла {strategy_file}: {str(e)}'
                    }), 400
            elif strategy_type == 'KAMA':
                return jsonify({
                    'success': False,
                    'error': 'KAMAStrategy больше не поддерживается. Эта стратегия показала плохие результаты и приносит финансовые убытки. Используйте Breakout-Core или создайте новую стратегию через вкладку "Добавить стратегию из кода".'
                }), 400
            elif strategy_type == 'Breakout':
                # [ERR-WEB-026] Создание BreakoutStrategy из параметров
                try:
                    from examples.strategies.breakout_strategy import BreakoutStrategy
                    strategy = BreakoutStrategy(
                        ema_fast_len=int(strategy_params.get('ema_fast_len', 20)),
                        ema_slow_len=int(strategy_params.get('ema_slow_len', 50)),
                        range_len=int(strategy_params.get('range_len', 3)),
                        atr_len=int(strategy_params.get('atr_len', 14)),
                        sl_atr=float(strategy_params.get('sl_atr', 1.0)),
                        tp_r=float(strategy_params.get('tp_r', 1.8)),
                        body_atr_threshold=float(strategy_params.get('body_atr_threshold', 0.5)),
                        atr_phase_len=int(strategy_params.get('atr_phase_len', 10)),
                        atr_phase_mult=float(strategy_params.get('atr_phase_mult', 1.0)),
                        bias=float(strategy_params.get('bias', 1.0)),
                    )
                    logger.info(f"Создана BreakoutStrategy с параметрами: {strategy_params}")
                except Exception as e:
                    logger.error(f"[ERR-WEB-026] Ошибка создания BreakoutStrategy: {e}", exc_info=True)
                    return jsonify({
                        'success': False,
                        'error': f'[ERR-WEB-026] Не удалось создать BreakoutStrategy: {str(e)}'
                }), 400
            else:
                return jsonify({
                    'success': False,
                    'error': 'Не указана стратегия для тестирования. Выберите Breakout-Core, сохраненную стратегию из списка или создайте новую через вкладку "Добавить стратегию из кода".'
                }), 400
            
            if not strategy:
                return jsonify({
                    'success': False,
                    'error': 'Не удалось создать стратегию для тестирования'
                }), 400
            
            # Сохраняем информацию о стратегии ДО тестирования (чтобы не загружать дважды)
            strategy_info = {}
            if strategy_file:
                # Используем уже загруженную стратегию, если она есть
                if 'loaded_strategy' in locals():
                    strategy_info = {
                        'strategy_file': strategy_file,
                        'strategy_name': getattr(loaded_strategy, 'name', 'Breakout-Core'),
                        'figi': loaded_strategy.figi,
                        'timeframe': getattr(loaded_strategy, 'timeframe', None),
                    }
                    logger.info(f"Добавлена информация о стратегии в результат: {strategy_info}")
                else:
                    # Если стратегия не была загружена ранее, загружаем только для информации
                    try:
                        loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                        strategy_info = {
                            'strategy_file': strategy_file,
                            'strategy_name': getattr(loaded_strategy, 'name', 'Breakout-Core'),
                            'figi': loaded_strategy.figi,
                            'timeframe': getattr(loaded_strategy, 'timeframe', None),
                        }
                        logger.info(f"Добавлена информация о стратегии в результат: {strategy_info}")
                    except Exception as e:
                        logger.warning(f"Не удалось загрузить информацию о стратегии из {strategy_file}: {e}")
                        strategy_info = {'strategy_file': strategy_file}
            
            # [ERR-WEB-025] Запуск бэктеста
            result = backtest_strategy(
                candles=backtest_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            # Форматируем результат
            trades_data = []
            for trade in result.trades:
                trades_data.append({
                    'entry_time': trade.entry_time.isoformat() if trade.entry_time else None,
                    'exit_time': trade.exit_time.isoformat() if trade.exit_time else None,
                    'entry_price': trade.entry_price,
                    'exit_price': trade.exit_price,
                    'quantity': trade.quantity,
                    'direction': trade.direction,
                    'profit': trade.profit,
                    'profit_pct': trade.profit_pct,
                })
            
            result_data = {
                'success': True,
                'strategy_info': strategy_info,  # Добавляем информацию о стратегии
                'result': {
                    'total_trades': int(result.total_trades),
                    'winning_trades': int(result.winning_trades),
                    'losing_trades': int(result.losing_trades),
                    'total_profit': float(result.total_profit),
                    'total_profit_pct': float(result.total_profit_pct),
                    'max_drawdown': float(result.max_drawdown),
                    'max_drawdown_pct': float(result.max_drawdown_pct),
                    'sharpe_ratio': float(result.sharpe_ratio),
                    'sortino_ratio': float(result.sortino_ratio),
                    'calmar_ratio': float(result.calmar_ratio),
                    'profit_factor': float(result.profit_factor),
                    'average_win': float(result.average_win),
                    'average_loss': float(result.average_loss),
                    'largest_win': float(result.largest_win),
                    'largest_loss': float(result.largest_loss),
                    'win_rate': float(result.win_rate),
                    'average_trade_duration_days': float(result.average_trade_duration_days),
                    'max_consecutive_wins': int(result.max_consecutive_wins),
                    'max_consecutive_losses': int(result.max_consecutive_losses),
                    'recovery_factor': float(result.recovery_factor),
                    'expectancy': float(result.expectancy),
                    'risk_reward_ratio': float(result.risk_reward_ratio),
                    'final_balance': float(result.final_balance),
                    'trades': trades_data,
                    'equity_curve': [float(x) for x in result.equity_curve],
                    'filter_blocked_stats': result.filter_blocked_stats if hasattr(result, 'filter_blocked_stats') and result.filter_blocked_stats else None,
                }
            }
            return jsonify(convert_to_native_types(result_data))
    
    except Exception as e:
        logger.error(f"[ERR-WEB-020] Error in backtest_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': f'[ERR-WEB-020] {str(e)}'}), 500

@app.route('/api/strategy/optimize', methods=['POST'])
def optimize_strategy_api():
    """Оптимизация стратегии на исторических данных (4-5 лет)"""
    try:
        # [ERR-WEB-030] Получение данных запроса для оптимизации
        logger.info("[ERR-WEB-030] ========== Начало оптимизации стратегии ==========")
        data = request.get_json() or {}
        figi = data.get('figi')
        optimization_method = data.get('method', 'genetic')  # 'grid' or 'genetic'
        years = float(data.get('years', 4))  # Количество лет истории (поддерживает дробные значения, например 0.1)
        interval_str = data.get('interval', 'day')  # Используем дневные свечи для длинной истории
        
        # Проверяем, нужно ли оптимизировать на нескольких таймфреймах (H1 и H4)
        multi_timeframe = data.get('multi_timeframe', False)
        
        logger.info(f"[ERR-WEB-030] Данные запроса: figi={figi}, method={optimization_method}, years={years}, interval={interval_str}, multi_timeframe={multi_timeframe}")
        
        # Валидация периода запроса для интервала
        # Если включена мультитаймфрейм оптимизация, НЕ валидируем исходный интервал,
        # так как он не используется (используются H1 и H4, валидация будет внутри optimize_multi_timeframe)
        # Для интервалов с коротким лимитом (hour, 15minute и т.д.) 
        # данные загружаются чанками, поэтому пользователь может выбирать любой период
        # Валидация периода не нужна - чанкование обработает любой период
        logger.info(f"Запрошен период: {years} года ({int(years * 365)} дней) для интервала '{interval_str}'")
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Маппинг интервалов
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        # Начальный баланс
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        # Если включена мультитаймфрейм оптимизация, используем специальный модуль
        if multi_timeframe:
            with get_client() as client:
                population_size = int(data.get('population_size', 30))
                generations = int(data.get('generations', 15))
                years = float(data.get('years', 1.0))  # Для H1/H4 используем 1 год
                
                logger.info(f"Мультитаймфрейм оптимизация: H1 и H4 для {figi}")
                
                # Оптимизируем на H1 и H4
                best_strategy, timeframe_results, recommendation = optimize_multi_timeframe(
                    figi=figi,
                    client=client,
                    years=years,
                    initial_balance=initial_balance,
                    commission=commission,
                    population_size=population_size,
                    generations=generations,
                )
                
                if not best_strategy:
                    return jsonify({
                        'success': False,
                        'error': 'Не удалось получить прибыльную стратегию ни на одном таймфрейме',
                        'timeframe_results': [
                            {
                                'timeframe': r.timeframe,
                                'val_profit': r.val_profit,
                                'val_sharpe': r.val_sharpe,
                                'val_trades': r.val_trades,
                                'success': r.success,
                            }
                            for r in timeframe_results
                        ],
                    }), 400
                
                # Сохраняем стратегию
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                strategy_file = f"strategies/{figi}_optimized_{best_strategy.timeframe}_{timestamp}.json"
                save_optimized_strategy(best_strategy, strategy_file)
                
                # Обрабатываем новую стратегию: сравниваем с предыдущей и архивируем
                archive_result = None
                try:
                    archive_result = process_new_strategy(best_strategy, strategy_file)
                    
                    if archive_result and isinstance(archive_result, dict):
                        if archive_result.get('new_is_better') and archive_result.get('old_archived'):
                            logger.info(f"Новая стратегия лучше старой. Старая ({archive_result.get('old_file', 'N/A')}) архивирована.")
                        elif archive_result.get('new_is_better'):
                            logger.info(f"Новая стратегия становится основной (нет предыдущей).")
                        else:
                            logger.info(f"Новая стратегия хуже старой. Старая остается основной.")
                        
                        if archive_result.get('deleted_from_archive', 0) > 0:
                            logger.info(f"Из архива удалено {archive_result['deleted_from_archive']} старых стратегий.")
                except Exception as arch_error:
                    logger.error(f"Ошибка при архивировании стратегии: {arch_error}", exc_info=True)
                
                # Формируем результаты
                optimized_params_dict = asdict(best_strategy.optimized_params)
                optimized_params_dict = convert_to_json_safe(optimized_params_dict)
                
                # Находим best_result для получения метрик
                best_result = None
                for r in timeframe_results:
                    if r.timeframe == best_strategy.timeframe:
                        best_result = r
                        break
                
                # Формируем данные о таймфреймах
                timeframe_comparison = []
                for r in timeframe_results:
                    timeframe_comparison.append({
                        'timeframe': r.timeframe,
                        'train_profit': r.train_profit,
                        'val_profit': r.val_profit,
                        'train_sharpe': r.train_sharpe,
                        'val_sharpe': r.val_sharpe,
                        'train_trades': r.train_trades,
                        'val_trades': r.val_trades,
                        'overfitting_score': r.overfitting_score,
                        'fitness_score': r.fitness_score,
                        'success': r.success,
                    })
                
                # Используем метрики из best_result
                result_data = {
                    'success': True,
                    'figi': figi,
                    'optimized_params': optimized_params_dict,
                    'strategy_file': strategy_file,
                    'timeframe': best_strategy.timeframe,  # Сохраняем таймфрейм
                    'timeframe_recommendation': recommendation,
                    'timeframe_comparison': timeframe_comparison,
                    'archive_result': archive_result,  # Результат архивирования
                    'metrics': {
                        'fitness_score': float(best_strategy.optimized_params.fitness_score),
                        'train_profit_pct': float(best_result.train_profit) if best_result else float(best_strategy.optimized_params.total_profit_pct),
                        'val_profit_pct': float(best_result.val_profit) if best_result else float(best_strategy.optimized_params.total_profit_pct),
                        'train_sharpe_ratio': float(best_result.train_sharpe) if best_result else float(best_strategy.optimized_params.sharpe_ratio),
                        'val_sharpe_ratio': float(best_result.val_sharpe) if best_result else float(best_strategy.optimized_params.sharpe_ratio),
                        'train_max_drawdown_pct': float(best_strategy.optimized_params.max_drawdown_pct),
                        'val_max_drawdown_pct': float(best_strategy.optimized_params.max_drawdown_pct),
                        'train_win_rate': float(best_strategy.optimized_params.win_rate),
                        'val_win_rate': float(best_strategy.optimized_params.win_rate),
                        'train_total_trades': int(best_result.train_trades) if best_result else int(best_strategy.optimized_params.total_trades),
                        'val_total_trades': int(best_result.val_trades) if best_result else int(best_strategy.optimized_params.total_trades),
                    },
                    'multi_timeframe': True,
                }
                
                return jsonify(convert_to_native_types(result_data))
        
        with get_client() as client:
            # Загружаем длинную историю (4-5 лет)
            to_date = now()
            # Для часовых свечей используем ровно max_days, чтобы избежать ошибки 30014
            actual_days = int(years * 365)  # Округляем вниз до целого числа дней
            from_date = to_date - timedelta(days=actual_days)
            
            logger.info(f"Загрузка исторических данных с {from_date} по {to_date} для {figi} (период: {actual_days} дней)")
            
            # Загружаем свечи порциями согласно лимитам API Tinkoff
            # Лимиты на один запрос: minute/5min/15min = 1 день, hour = 7 дней, day = 365 дней
            chunk_days_map = {
                CandleInterval.CANDLE_INTERVAL_1_MIN: 1,
                CandleInterval.CANDLE_INTERVAL_5_MIN: 1,
                CandleInterval.CANDLE_INTERVAL_15_MIN: 1,
                CandleInterval.CANDLE_INTERVAL_HOUR: 7,  # 7 дней для часовых свечей
                CandleInterval.CANDLE_INTERVAL_DAY: 365,
            }
            chunk_days = chunk_days_map.get(candle_interval, 7)
            logger.info(f"Загрузка чанками по {chunk_days} дней для интервала {interval_str}")
            
            all_candles = []
            current_from = from_date
            
            while current_from < to_date:
                current_to = min(current_from + timedelta(days=chunk_days), to_date)
                
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=current_from,
                        to=current_to,
                        interval=candle_interval
                    )
                    
                    if candles_response.candles:
                        all_candles.extend(candles_response.candles)
                except Exception as e:
                    error_str = str(e)
                    # Обработка ошибки 30014 - превышен максимальный период для интервала
                    if '30014' in error_str or 'maximum request period' in error_str.lower():
                        # Определяем максимальный период для интервала
                        max_days_map = {
                            CandleInterval.CANDLE_INTERVAL_1_MIN: 1,
                            CandleInterval.CANDLE_INTERVAL_5_MIN: 7,
                            CandleInterval.CANDLE_INTERVAL_15_MIN: 30,
                            CandleInterval.CANDLE_INTERVAL_HOUR: 7,  # API ограничивает 7 дней на запрос
                            CandleInterval.CANDLE_INTERVAL_DAY: 365 * 5,
                        }
                        max_days = max_days_map.get(candle_interval, 365)
                        interval_name = interval_str
                        
                        # Вычисляем suggested_years более точно
                        suggested_years = max_days / 365.0
                        # Для интервала "hour" округляем до 3 знаков после запятой для точности
                        if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR:
                            suggested_years = round(suggested_years, 3)
                        
                        logger.error(f"Ошибка 30014: превышен максимальный период для интервала {interval_name}")
                        return jsonify({
                            'success': False,
                            'error': f'Превышен максимальный период запроса для интервала "{interval_name}". Максимальный период: {max_days} дней. Уменьшите период запроса или используйте интервал "День" для больших периодов.',
                            'error_code': '30014',
                            'max_days': max_days,
                            'interval': interval_name,
                            'suggested_years': suggested_years,
                            'suggestion': f'Попробуйте уменьшить период до {suggested_years:.3f} года ({max_days} дней) или используйте интервал "День"'
                        }), 400
                    else:
                        # Другие ошибки
                        logger.error(f"Ошибка при загрузке свечей: {e}")
                        raise
                
                current_from = current_to
                
                if len(all_candles) > 0:
                    logger.info(f"Загружено {len(all_candles)} свечей...")
            
            if len(all_candles) < 100:
                # Проверяем, возможно это не FIGI, а тикер
                instrument_info = None
                try:
                    with get_client() as client:
                        # Пытаемся найти инструмент по введенному значению
                        search_response = client.instruments.find_instrument(query=figi)
                        if search_response.instruments:
                            instrument_info = {
                                'name': search_response.instruments[0].name,
                                'ticker': search_response.instruments[0].ticker,
                                'figi': search_response.instruments[0].figi
                            }
                except:
                    pass
                
                error_msg = f'Недостаточно данных для оптимизации: загружено только {len(all_candles)} свечей (требуется минимум 100)'
                suggestions = [
                    'Увеличьте период истории (выберите больше лет)',
                    'Проверьте, что введен правильный FIGI или тикер',
                    'Убедитесь, что инструмент торгуется на бирже достаточно долго',
                ]
                
                if instrument_info and instrument_info['figi'] != figi:
                    suggestions.insert(0, f'Возможно, вы имели в виду "{instrument_info["name"]}" ({instrument_info["ticker"]}) с FIGI: {instrument_info["figi"]}')
                
                return jsonify({
                    'success': False,
                    'error': error_msg,
                    'error_code': 'INSUFFICIENT_DATA',
                    'candles_count': len(all_candles),
                    'min_required': 100,
                    'suggestions': suggestions,
                    'suggestion': ' • '.join(suggestions),
                    'instrument_info': instrument_info
                }), 400
            
            # Конвертируем в формат для бэктестинга
            backtest_candles = []
            for candle in all_candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            logger.info(f"Начало оптимизации на {len(backtest_candles)} свечах методом {optimization_method}")
            
            # Определяем класс стратегии
            # Приоритет: 1) код стратегии, 2) файл стратегии, 3) BreakoutStrategy по умолчанию
            strategy_file = data.get('strategy_file')
            strategy_code = data.get('strategy_code')
            strategy_class = None
            
            # Если передан код стратегии, выполняем его и извлекаем класс
            if strategy_code:
                try:
                    logger.info("Выполнение кода стратегии для определения класса...")
                    # Создаем безопасное окружение для выполнения кода
                    safe_globals = {
                        '__builtins__': __builtins__,
                    }
                    # Добавляем необходимые импорты
                    try:
                        from examples.strategies.breakout_strategy import BreakoutStrategy
                        safe_globals['BreakoutStrategy'] = BreakoutStrategy
                    except ImportError:
                        pass
                    
                    # Выполняем код
                    exec(strategy_code, safe_globals)
                    
                    # Ищем переменную strategy
                    if 'strategy' not in safe_globals:
                        return jsonify({
                            'success': False,
                            'error': 'В коде должна быть определена переменная strategy'
                        }), 400
                    
                    strategy_instance = safe_globals['strategy']
                    # Извлекаем класс из экземпляра
                    strategy_class = type(strategy_instance)
                    logger.info(f"Используется класс стратегии из кода: {strategy_class.__name__}")
                except Exception as e:
                    logger.error(f"Ошибка при выполнении кода стратегии: {e}", exc_info=True)
                    return jsonify({
                        'success': False,
                        'error': f'Ошибка при выполнении кода стратегии: {str(e)}'
                    }), 400
            
            # Если класс стратегии не определен и указан файл, загружаем из файла
            if strategy_class is None and strategy_file:
                # Загружаем сохраненную стратегию
                try:
                    loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                    # Получаем класс стратегии из загруженной стратегии
                    if loaded_strategy.strategy is not None:
                        strategy_class = type(loaded_strategy.strategy)
                        logger.info(f"Используется класс стратегии из файла: {strategy_class.__name__}")
                    else:
                        # strategy is None - используем BreakoutStrategy по умолчанию
                        logger.warning(f"loaded_strategy.strategy is None, используем BreakoutStrategy")
                        from examples.strategies.breakout_strategy import BreakoutStrategy
                        strategy_class = BreakoutStrategy
                    
                    # Важно: FIGI из запроса имеет приоритет над FIGI из загруженной стратегии
                    # Это позволяет переобучить стратегию на другом инструменте
                    if loaded_strategy.figi != figi:
                        logger.info(f"⚠️ ПЕРЕОБУЧЕНИЕ: Стратегия из файла {strategy_file} была обучена на {loaded_strategy.figi}, "
                                  f"но будет переобучена на {figi}")
                except Exception as e:
                    logger.warning(f"Не удалось загрузить стратегию из файла {strategy_file}: {e}")
            
            # Если класс стратегии не определен, используем BreakoutStrategy по умолчанию
            if strategy_class is None:
                logger.info("Класс стратегии не определен, пытаемся импортировать BreakoutStrategy...")
                try:
                    from examples.strategies.breakout_strategy import BreakoutStrategy
                    strategy_class = BreakoutStrategy
                    logger.info(f"✅ Успешно импортирован BreakoutStrategy: {strategy_class}")
                except ImportError as e:
                    logger.error(f"❌ Не удалось импортировать BreakoutStrategy: {e}", exc_info=True)
                    return jsonify({
                        'success': False,
                        'error': f'Не удалось определить класс стратегии. Ошибка импорта: {str(e)}'
                    }), 400
                except Exception as e:
                    logger.error(f"❌ Неожиданная ошибка при импорте BreakoutStrategy: {e}", exc_info=True)
                    return jsonify({
                        'success': False,
                        'error': f'Неожиданная ошибка при импорте стратегии: {str(e)}'
                    }), 400
            
            # Финальная проверка strategy_class
            if strategy_class is None:
                logger.error("❌ КРИТИЧЕСКАЯ ОШИБКА: strategy_class всё ещё None после всех попыток импорта")
                return jsonify({
                    'success': False,
                    'error': '[ERR-WEB-030] Критическая ошибка: strategy_class is None. Не удалось определить класс стратегии ни одним из способов.'
                }), 500
            
            logger.info(f"✅ Класс стратегии определён: {strategy_class.__name__}")
            
            # Проверяем, использовать ли умную оптимизацию (только для BreakoutStrategy)
            validation_split = float(data.get('validation_split', 0.2))
            # Конвертируем smart_optimization в булево значение (может прийти как строка "true"/"false" или число)
            smart_opt_value = data.get('smart_optimization', True)
            if isinstance(smart_opt_value, str):
                use_smart_optimization = smart_opt_value.lower() in ('true', '1', 'yes', 'on')
            elif isinstance(smart_opt_value, (int, float)):
                use_smart_optimization = bool(smart_opt_value)
            else:
                use_smart_optimization = bool(smart_opt_value) if smart_opt_value is not None else True
            
            logger.info(f"[SMART-OPT] Проверка условий умной оптимизации:")
            logger.info(f"[SMART-OPT]   smart_optimization из запроса: {data.get('smart_optimization')} (type: {type(data.get('smart_optimization'))})")
            logger.info(f"[SMART-OPT]   use_smart_optimization (после конвертации) = {use_smart_optimization} (type: {type(use_smart_optimization)})")
            logger.info(f"[SMART-OPT]   strategy_class = {strategy_class} (type: {type(strategy_class)})")
            logger.info(f"[SMART-OPT]   strategy_class.__name__ = {strategy_class.__name__ if strategy_class else 'None'}")
            
            if use_smart_optimization and strategy_class and strategy_class.__name__ == 'BreakoutStrategy':
                logger.info("✅ [SMART-OPT] Используется умная оптимизация с анализом фильтров")
            else:
                logger.info("❌ [SMART-OPT] Умная оптимизация НЕ будет использоваться:")
                if not use_smart_optimization:
                    logger.info("  - use_smart_optimization = False")
                if not strategy_class:
                    logger.info("  - strategy_class = None")
                elif strategy_class.__name__ != 'BreakoutStrategy':
                    logger.info(f"  - strategy_class.__name__ = '{strategy_class.__name__}' (не 'BreakoutStrategy')")
            
            if use_smart_optimization and strategy_class and strategy_class.__name__ == 'BreakoutStrategy':
                
                # Дополнительная проверка strategy_class
                if strategy_class is None:
                    logger.error("strategy_class is None перед вызовом optimize_with_filter_analysis")
                    return jsonify({
                        'success': False,
                        'error': '[ERR-WEB-030] strategy_class is None - класс стратегии не определен'
                    }), 400
                
                # Используем умную оптимизацию с анализом фильтров
                population_size = int(data.get('population_size', 50))
                generations = int(data.get('generations', 20))
                
                # Получаем параметры фильтров из запроса
                use_trend_filter = data.get('use_trend_filter', True)
                use_body_atr_filter = data.get('use_body_atr_filter', True)
                use_atr_phase_filter = data.get('use_atr_phase_filter', True)
                use_volume_filter = data.get('use_volume_filter', True)
                use_adx_filter = data.get('use_adx_filter', True)
                use_fakeout_protection = data.get('use_fakeout_protection', True)
                
                # Конвертируем в булевы значения (могут прийти как строки)
                def to_bool(value, default=True):
                    if isinstance(value, bool):
                        return value
                    if isinstance(value, str):
                        return value.lower() in ('true', '1', 'yes', 'on')
                    if isinstance(value, (int, float)):
                        return bool(value)
                    return default
                
                use_trend_filter = to_bool(use_trend_filter, True)
                use_body_atr_filter = to_bool(use_body_atr_filter, True)
                use_atr_phase_filter = to_bool(use_atr_phase_filter, True)
                use_volume_filter = to_bool(use_volume_filter, True)
                use_adx_filter = to_bool(use_adx_filter, True)
                use_fakeout_protection = to_bool(use_fakeout_protection, True)
                
                logger.info(f"[FILTERS] Параметры фильтров из запроса:")
                logger.info(f"[FILTERS]   use_trend_filter: {use_trend_filter}")
                logger.info(f"[FILTERS]   use_body_atr_filter: {use_body_atr_filter}")
                logger.info(f"[FILTERS]   use_atr_phase_filter: {use_atr_phase_filter} (⚠️ блокирует сигналы)")
                logger.info(f"[FILTERS]   use_volume_filter: {use_volume_filter}")
                logger.info(f"[FILTERS]   use_adx_filter: {use_adx_filter}")
                logger.info(f"[FILTERS]   use_fakeout_protection: {use_fakeout_protection}")
                
                # Извлекаем начальные параметры из выбранной стратегии (если есть)
                initial_params = {}
                
                # Сначала добавляем параметры фильтров из запроса (имеют приоритет)
                initial_params['use_trend_filter'] = use_trend_filter
                initial_params['use_body_atr_filter'] = use_body_atr_filter
                initial_params['use_atr_phase_filter'] = use_atr_phase_filter
                initial_params['use_volume_filter'] = use_volume_filter
                initial_params['use_adx_filter'] = use_adx_filter
                initial_params['use_fakeout_protection'] = use_fakeout_protection
                
                logger.info(f"[DEBUG] strategy_file из запроса: '{strategy_file}'")
                if strategy_file:
                    try:
                        loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                        params = loaded_strategy.optimized_params
                        # Преобразуем OptimizedParams в формат для BreakoutStrategy
                        # Поддержка обратной совместимости со старыми названиями
                        initial_params.update({
                            'ema_fast_len': int(getattr(params, 'ema_fast_len', getattr(params, 'kama_len', 20))),
                            'ema_slow_len': int(getattr(params, 'ema_slow_len', getattr(params, 'kama_slow', 50))),
                            'range_len': int(getattr(params, 'range_len', 3)),
                            'atr_len': params.atr_len,
                            'sl_atr': float(getattr(params, 'sl_atr', getattr(params, 'atr_sl_mult', getattr(params, 'entry_mult', 1.0)))),
                            'tp_r': float(getattr(params, 'tp_r', getattr(params, 'exit_mult', 1.8))),
                            'body_atr_threshold': float(getattr(params, 'body_atr_threshold', getattr(params, 'body_atr_mult', 0.5))),
                            'atr_phase_len': params.atr_phase_len,
                            'atr_phase_mult': params.atr_phase_mult,
                            'bias': getattr(params, 'bias', 1.0),
                        })
                        logger.info(f"✅ Используются начальные параметры из стратегии {strategy_file}")
                    except Exception as e:
                        logger.warning(f"Не удалось извлечь параметры из {strategy_file}: {e}")
                
                try:
                    # Используем адаптивную оптимизацию, которая сама решает, как настраивать фильтры
                    min_trades_per_month = float(data.get('min_trades_per_month', 20))
                    max_drawdown_pct = 20.0  # Целевая максимальная просадка (ИСПРАВЛЕНО: было 30.0)
                    min_profit_pct = 0.0  # Минимальная прибыль (может быть отрицательной для начала)
                    min_winrate_pct = 50.0  # Минимальный винрейт (%)
                    
                    logger.info(f"[SMART-OPT] Вызов adaptive_optimize_with_auto_filter_adjustment:")
                    logger.info(f"[SMART-OPT]   candles: {len(backtest_candles)} шт")
                    logger.info(f"[SMART-OPT]   strategy_class: {strategy_class.__name__}")
                    logger.info(f"[SMART-OPT]   population_size: {population_size}, generations: {generations}")
                    logger.info(f"[SMART-OPT]   initial_params: {initial_params is not None}")
                    logger.info(f"[SMART-OPT]   Цели: сделок ≥{min_trades_per_month}/мес, просадка ≤{max_drawdown_pct}%, винрейт ≥{min_winrate_pct}%, прибыль ≥{min_profit_pct}%")
                    
                    # Извлекаем настройки фильтров для передачи в анализ
                    filter_settings = {
                        'use_trend_filter': use_trend_filter,
                        'use_body_atr_filter': use_body_atr_filter,
                        'use_atr_phase_filter': use_atr_phase_filter,
                        'use_volume_filter': use_volume_filter,
                        'use_adx_filter': use_adx_filter,
                        'use_fakeout_protection': use_fakeout_protection,
                    }
                    
                    optimal_params, generations_data, filter_analysis = adaptive_optimize_with_auto_filter_adjustment(
                        candles=backtest_candles,
                        strategy_class=strategy_class,
                        initial_balance=initial_balance,
                        commission=commission,
                        population_size=population_size,
                        generations=generations,
                        validation_split=validation_split,
                        initial_params=initial_params,  # Передаем начальные параметры
                        min_trades_per_month=min_trades_per_month,
                        max_drawdown_pct=max_drawdown_pct,
                        min_winrate_pct=min_winrate_pct,  # НОВЫЙ ПАРАМЕТР: минимальный винрейт
                        min_profit_pct=min_profit_pct,
                        max_iterations=3,  # Максимум 3 итерации адаптации
                        filter_settings=filter_settings,  # НОВЫЙ: передаем настройки фильтров
                    )
                    
                    logger.info(f"[SMART-OPT] ✅ adaptive_optimize_with_auto_filter_adjustment завершилась успешно")
                    logger.info(f"[SMART-OPT]   optimal_params: {optimal_params}")
                    logger.info(f"[SMART-OPT]   filter_analysis: {filter_analysis is not None}")
                except Exception as e:
                    import traceback
                    error_traceback = traceback.format_exc()
                    logger.error(f"[SMART-OPT] ❌ ОШИБКА в adaptive_optimize_with_auto_filter_adjustment:")
                    logger.error(f"[SMART-OPT]   Тип ошибки: {type(e).__name__}")
                    logger.error(f"[SMART-OPT]   Сообщение: {str(e)}")
                    logger.error(f"[SMART-OPT]   Traceback:\n{error_traceback}")
                    # Пробрасываем ошибку дальше, чтобы она была обработана общим обработчиком
                    raise Exception(f"Ошибка адаптивной оптимизации: {str(e)}") from e
                
                # Создаем оптимизатор для получения валидационной выборки
                optimizer = StrategyOptimizer(
                    candles=backtest_candles,
                    initial_balance=initial_balance,
                    commission=commission,
                    validation_split=validation_split,
                )
                
                # Создаем стратегию с оптимальными параметрами для валидации
                import inspect
                sig = inspect.signature(strategy_class.__init__)
                strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                
                # Преобразуем OptimizedParams в параметры стратегии
                # Поддержка обратной совместимости со старыми названиями
                strategy_params_dict = {}
                for param_name in strategy_params:
                    if 'ema_fast' in param_name.lower() or ('fast' in param_name.lower() and 'slow' not in param_name.lower()):
                        strategy_params_dict[param_name] = int(getattr(optimal_params, 'ema_fast_len', getattr(optimal_params, 'kama_len', 20)))
                    elif 'ema_slow' in param_name.lower() or ('slow' in param_name.lower() and 'fast' not in param_name.lower()):
                        strategy_params_dict[param_name] = int(getattr(optimal_params, 'ema_slow_len', getattr(optimal_params, 'kama_slow', 50)))
                    elif 'range' in param_name.lower() and 'len' in param_name.lower():
                        strategy_params_dict[param_name] = int(getattr(optimal_params, 'range_len', 3))
                    elif 'sl' in param_name.lower() and 'atr' in param_name.lower():
                        strategy_params_dict[param_name] = float(getattr(optimal_params, 'sl_atr', getattr(optimal_params, 'atr_sl_mult', getattr(optimal_params, 'entry_mult', 1.0))))
                    elif ('tp' in param_name.lower() and 'r' in param_name.lower()) or param_name.lower() == 'tp_r':
                        strategy_params_dict[param_name] = float(getattr(optimal_params, 'tp_r', getattr(optimal_params, 'exit_mult', 1.8)))
                    elif 'atr' in param_name.lower() and 'len' in param_name.lower() and 'phase' not in param_name.lower():
                        strategy_params_dict[param_name] = int(optimal_params.atr_len)
                    elif 'body_atr' in param_name.lower() and 'threshold' in param_name.lower():
                        strategy_params_dict[param_name] = float(getattr(optimal_params, 'body_atr_threshold', getattr(optimal_params, 'body_atr_mult', 0.5)))
                    elif 'atr_phase_len' in param_name.lower():
                        strategy_params_dict[param_name] = int(optimal_params.atr_phase_len)
                    elif 'atr_phase_mult' in param_name.lower():
                        strategy_params_dict[param_name] = float(optimal_params.atr_phase_mult)
                    elif 'bias' in param_name.lower():
                        strategy_params_dict[param_name] = float(getattr(optimal_params, 'bias', 1.0))
                    # Фильтры и другие параметры
                    elif 'use_trend_filter' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_trend_filter', True)
                    elif 'use_body_atr_filter' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_body_atr_filter', True)
                    elif 'use_atr_phase_filter' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_atr_phase_filter', True)
                    elif 'use_volume_filter' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_volume_filter', True)
                    elif 'use_adx_filter' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_adx_filter', True)
                    elif 'use_fakeout_protection' in param_name.lower():
                        strategy_params_dict[param_name] = getattr(optimal_params, 'use_fakeout_protection', True)
                
                # Запускаем валидацию на валидационной выборке
                val_result = None
                if optimizer.val_candles and len(optimizer.val_candles) > 0:
                    try:
                        validation_strategy = strategy_class(**strategy_params_dict)
                        val_result = backtest_strategy(
                            candles=optimizer.val_candles,
                            strategy=validation_strategy,
                            initial_balance=initial_balance,
                            commission=commission,
                        )
                        logger.info(f"Валидация завершена: {val_result.total_trades} сделок, прибыль {val_result.total_profit_pct:.2f}%")
                    except Exception as e:
                        logger.warning(f"Ошибка при валидации: {e}")
                        val_result = None
                
                # Создаем AdaptiveStrategy из оптимальных параметров
                best_strategy = AdaptiveStrategy(
                    figi=figi,
                    optimized_params=optimal_params,
                    strategy_class=strategy_class,
                    name="Breakout-Core",
                )
                # Устанавливаем timeframe отдельно, если он поддерживается
                if hasattr(best_strategy, 'timeframe'):
                    best_strategy.timeframe = None  # Для обычной оптимизации таймфрейм не указывается
                
                # Сохраняем стратегию
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                strategy_file = f"strategies/{figi}_optimized_{timestamp}.json"
                save_optimized_strategy(best_strategy, strategy_file)
                
                # Обрабатываем новую стратегию
                archive_result = None
                try:
                    archive_result = process_new_strategy(best_strategy, strategy_file)
                    
                    # Логируем результат для пользователя
                    if archive_result:
                        if archive_result.get('new_is_better'):
                            logger.info(f"✅ Новая стратегия сохранена и стала основной для {figi}")
                        else:
                            logger.info(f"ℹ️  Новая стратегия сохранена как {strategy_file}, но старая осталась основной (score: {archive_result.get('old_score', 0):.2f} > {archive_result.get('new_score', 0):.2f})")
                            logger.info(f"   Новая стратегия доступна для переобучения, но не будет показана в списке лучших")
                except Exception as e:
                    logger.warning(f"Ошибка при архивировании стратегии: {e}")
                
                # Формируем результаты с информацией об анализе фильтров
                try:
                    optimized_params_dict = asdict(optimal_params)
                    optimized_params_dict = convert_to_native_types(optimized_params_dict)
                except Exception as e:
                    logger.error(f"Ошибка при преобразовании optimal_params: {e}")
                    raise Exception(f"Ошибка при преобразовании параметров: {str(e)}") from e
                
                # Используем реальные результаты валидации, если они есть
                try:
                    val_profit_pct = float(val_result.total_profit_pct) if val_result else float(optimal_params.total_profit_pct)
                    val_sharpe_ratio = float(val_result.sharpe_ratio) if val_result else float(optimal_params.sharpe_ratio)
                    val_max_drawdown_pct = float(val_result.max_drawdown_pct) if val_result else float(optimal_params.max_drawdown_pct)
                    val_win_rate = float((val_result.winning_trades / val_result.total_trades * 100) if val_result and val_result.total_trades > 0 else 0.0) if val_result else float(optimal_params.win_rate)
                    val_total_trades = int(val_result.total_trades) if val_result else int(optimal_params.total_trades)
                except Exception as e:
                    logger.error(f"Ошибка при вычислении метрик валидации: {e}")
                    val_profit_pct = float(optimal_params.total_profit_pct)
                    val_sharpe_ratio = float(optimal_params.sharpe_ratio)
                    val_max_drawdown_pct = float(optimal_params.max_drawdown_pct)
                    val_win_rate = float(optimal_params.win_rate)
                    val_total_trades = int(optimal_params.total_trades)
                
                # Формируем сообщение для пользователя
                strategy_status_message = None
                try:
                    if archive_result and isinstance(archive_result, dict):
                        if archive_result.get('new_is_better'):
                            strategy_status_message = f"✅ Новая стратегия сохранена и стала основной для {figi}"
                        else:
                            old_score = archive_result.get('old_score', 0) or 0
                            new_score = archive_result.get('new_score', 0) or 0
                            # Безопасное извлечение имени файла без использования os.path
                            if strategy_file:
                                strategy_file_basename = strategy_file.replace('\\', '/').split('/')[-1]
                            else:
                                strategy_file_basename = 'новая стратегия'
                            strategy_status_message = f"ℹ️  Новая стратегия сохранена как {strategy_file_basename}, но старая осталась основной (score: {old_score:.2f} > {new_score:.2f}). Стратегия доступна в списке для переобучения."
                except Exception as e:
                    logger.warning(f"Ошибка при формировании strategy_status_message: {e}")
                    strategy_status_message = None
                
                # Безопасное извлечение данных filter_analysis
                filter_analysis_data = {}
                if filter_analysis:
                    try:
                        filter_analysis_data = {
                            'total_signals': filter_analysis.get('total_signals', 0) if isinstance(filter_analysis, dict) else 0,
                            'accepted': filter_analysis.get('accepted', 0) if isinstance(filter_analysis, dict) else 0,
                            'acceptance_rate': filter_analysis.get('acceptance_rate', 0) if isinstance(filter_analysis, dict) else 0,
                            'blocked_by_trend': filter_analysis.get('blocked_by_trend', 0) if isinstance(filter_analysis, dict) else 0,
                            'blocked_by_body_atr': filter_analysis.get('blocked_by_body_atr', 0) if isinstance(filter_analysis, dict) else 0,
                            'blocked_by_atr_phase': filter_analysis.get('blocked_by_atr_phase', 0) if isinstance(filter_analysis, dict) else 0,
                            'blocking_ratio': filter_analysis.get('blocking_ratio', {}) if isinstance(filter_analysis, dict) else {},
                            'recommendations': filter_analysis.get('recommendations', []) if isinstance(filter_analysis, dict) else [],
                        }
                    except Exception as e:
                        logger.warning(f"Ошибка при извлечении filter_analysis: {e}")
                        filter_analysis_data = {}
                
                result_data = {
                    'success': True,
                    'figi': figi,
                    'optimized_params': optimized_params_dict,
                    'strategy_file': strategy_file,
                    'timeframe': None,
                    'archive_result': archive_result,
                    'strategy_status_message': strategy_status_message,
                    'filter_analysis': filter_analysis_data,
                    'metrics': {
                        'fitness_score': float(optimal_params.fitness_score),
                        'train_profit_pct': float(optimal_params.total_profit_pct),
                        'val_profit_pct': val_profit_pct,
                        'train_sharpe_ratio': float(optimal_params.sharpe_ratio),
                        'val_sharpe_ratio': val_sharpe_ratio,
                        'train_max_drawdown_pct': float(optimal_params.max_drawdown_pct),
                        'val_max_drawdown_pct': val_max_drawdown_pct,
                        'train_win_rate': float(optimal_params.win_rate),
                        'val_win_rate': val_win_rate,
                        'train_total_trades': int(optimal_params.total_trades),
                        'val_total_trades': val_total_trades,
                    },
                    'smart_optimization': True,
                    'generations_data': convert_to_native_types([asdict(g) for g in generations_data]) if generations_data and len(generations_data) > 0 else [],
                }
                
                try:
                    return jsonify(convert_to_native_types(result_data))
                except Exception as e:
                    logger.error(f"Ошибка при сериализации результата: {e}")
                    logger.error(f"result_data keys: {list(result_data.keys()) if result_data else 'None'}")
                    raise Exception(f"Ошибка при формировании ответа: {str(e)}") from e
            
            # Стандартная оптимизация (без анализа фильтров)
            optimizer = StrategyOptimizer(
                candles=backtest_candles,
                initial_balance=initial_balance,
                commission=commission,
                validation_split=validation_split,
            )
            
            # [ERR-WEB-030] Запускаем оптимизацию
            logger.info(f"[ERR-WEB-030] Запуск оптимизации методом: {optimization_method}")
            generations_data = None
            try:
                if optimization_method == 'genetic':
                    population_size = int(data.get('population_size', 50))
                    generations = int(data.get('generations', 20))
                    logger.info(f"[ERR-WEB-030] Параметры генетического алгоритма: population_size={population_size}, generations={generations}")
                    optimized_params, generations_data = optimizer.optimize_genetic(
                        strategy_class=strategy_class,
                        population_size=population_size,
                        generations=generations,
                        return_generations_data=True,
                    )
                    logger.info(f"[ERR-WEB-030] Оптимизация завершена успешно")
                else:  # grid
                    max_iterations = int(data.get('max_iterations', 500))
                    logger.info(f"[ERR-WEB-030] Параметры grid search: max_iterations={max_iterations}")
                    optimized_params = optimizer.optimize_grid_search(
                        strategy_class=strategy_class,
                        max_iterations=max_iterations,
                    )
                    logger.info(f"[ERR-WEB-030] Grid search завершен успешно")
            except ValueError as ve:
                # Перехватываем ошибки оптимизации и передаем их дальше
                error_msg = str(ve)
                logger.error(f"[ERR-WEB-030] Ошибка оптимизации: {error_msg}", exc_info=True)
                return jsonify({'success': False, 'error': error_msg}), 400
            except Exception as opt_error:
                # Перехватываем все остальные ошибки оптимизации
                error_msg = f"[ERR-WEB-030] Неожиданная ошибка оптимизации: {type(opt_error).__name__}: {str(opt_error)}"
                logger.error(error_msg, exc_info=True)
                return jsonify({'success': False, 'error': error_msg}), 500
            
            # [ERR-WEB-031] Создаем адаптивную стратегию
            try:
                # Определяем название стратегии
                strategy_name = None
                if strategy_class:
                    # Используем название класса стратегии
                    class_name = strategy_class.__name__
                    if class_name == 'BreakoutStrategy':
                        strategy_name = 'Breakout-Core'
                    else:
                        strategy_name = class_name
                
                adaptive_strategy = AdaptiveStrategy(
                    figi=figi,
                    optimized_params=optimized_params,
                    strategy_class=strategy_class,  # Передаем класс стратегии
                    name=strategy_name,  # Устанавливаем название стратегии
                )
            except Exception as e:
                logger.error(f"[ERR-WEB-031] Ошибка создания AdaptiveStrategy: {type(e).__name__}: {e}", exc_info=True)
                return jsonify({'success': False, 'error': f'[ERR-WEB-031] Не удалось создать адаптивную стратегию: {str(e)}'}), 500
            
            # Сохраняем стратегию с уникальным именем (дата и время обучения)
            import os
            os.makedirs('strategies', exist_ok=True)
            
            # Создаем уникальное имя файла с датой и временем
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            strategy_file = f"strategies/{figi}_optimized_{timestamp}.json"
            
            # Также сохраняем как последнюю версию для обратной совместимости
            latest_file = f"strategies/{figi}_optimized.json"
            
            # Тестируем на валидационной выборке
            # KAMAStrategy больше не используется - стратегия уже создана в adaptive_strategy
            strategy = adaptive_strategy.strategy
            
            val_result = None
            validation_results = []
            
            # Валидация только если есть валидационная выборка
            if optimizer.val_candles and len(optimizer.val_candles) > 0:
                try:
                    # Проверяем размер валидационной выборки
                    logger.info(f"[ERR-WEB-030] Размер валидационной выборки: {len(optimizer.val_candles)} свечей")
                    logger.info(f"[ERR-WEB-030] Размер обучающей выборки: {len(optimizer.train_candles)} свечей")
                    
                    # Оцениваем минимальный размер для стратегии (приблизительно)
                    # BreakoutStrategy требует max(ema_slow_len, atr_len, range_len + 1) свечей
                    # Берем консервативную оценку: 100 свечей минимум
                    min_val_size = 100
                    if len(optimizer.val_candles) < min_val_size:
                        logger.warning(f"[ERR-WEB-030] Валидационная выборка слишком мала: {len(optimizer.val_candles)} свечей. Рекомендуется минимум {min_val_size} свечей для корректной работы индикаторов.")
                    
                    val_result = backtest_strategy(
                        candles=optimizer.val_candles,
                        strategy=strategy,
                        initial_balance=initial_balance,
                        commission=commission,
                    )
                    
                    logger.info(f"[ERR-WEB-030] Валидация завершена: {val_result.total_trades} сделок, прибыль {val_result.total_profit_pct:.2f}%")
                    
                    # Валидация топовых индивидов (пока пропускаем - нужен список топовых индивидов)
                    # validation_results будет пустым списком
                    validation_results = []
                except Exception as e:
                    logger.warning(f"[ERR-WEB-030] Ошибка при валидации: {e}", exc_info=True)
                    import traceback
                    logger.warning(f"[ERR-WEB-030] Traceback валидации: {traceback.format_exc()}")
                    val_result = None
            
            # Валидация стратегии перед сохранением
            validation_data = {
                "train_metrics": {
                    "trades": optimized_params.total_trades,
                    "profit": optimized_params.total_profit_pct,
                    "winrate": optimized_params.win_rate,
                    "max_drawdown": optimized_params.max_drawdown_pct,
                },
                "validation_metrics": {
                    "trades": val_result.total_trades if val_result else 0,
                    "profit": val_result.total_profit_pct if val_result else 0.0,
                    "winrate": (val_result.winning_trades / val_result.total_trades * 100) if val_result and val_result.total_trades > 0 else 0.0,
                    "max_drawdown": val_result.max_drawdown_pct if val_result else 0.0,
                } if val_result else {},
            }
            
            is_valid, validation_reason = is_valid_strategy(validation_data)
            if not is_valid:
                logger.warning(f"[ERR-WEB-030] Стратегия не прошла валидацию: {validation_reason}")
            
            # Сохраняем стратегию (сохраняем даже если не прошла валидацию)
            archive_result = None
            try:
                save_optimized_strategy(adaptive_strategy, strategy_file)
                logger.info(f"[ERR-WEB-032] Стратегия сохранена в файл: {strategy_file}")
                
                # Обрабатываем новую стратегию: сравниваем с предыдущей и архивируем
                try:
                    archive_result = process_new_strategy(adaptive_strategy, strategy_file)
                    
                    if archive_result and isinstance(archive_result, dict):
                        if archive_result.get('new_is_better') and archive_result.get('old_archived'):
                            logger.info(f"[ERR-WEB-032] Новая стратегия лучше старой. Старая ({archive_result.get('old_file', 'N/A')}) архивирована.")
                        elif archive_result.get('new_is_better'):
                            logger.info(f"[ERR-WEB-032] Новая стратегия становится основной (нет предыдущей).")
                        else:
                            logger.info(f"[ERR-WEB-032] Новая стратегия хуже старой. Старая остается основной.")
                        
                        if archive_result.get('deleted_from_archive', 0) > 0:
                            logger.info(f"[ERR-WEB-032] Из архива удалено {archive_result['deleted_from_archive']} старых стратегий.")
                except Exception as arch_error:
                    logger.error(f"[ERR-WEB-032] Ошибка при архивировании стратегии: {arch_error}", exc_info=True)
                    # Продолжаем, даже если архивирование не удалось
                    
            except Exception as save_error:
                logger.error(f"[ERR-WEB-032] Ошибка при сохранении стратегии в {strategy_file}: {save_error}", exc_info=True)
                # Продолжаем, даже если не удалось сохранить в файл с timestamp
            
            try:
                save_optimized_strategy(adaptive_strategy, latest_file)
                logger.info(f"[ERR-WEB-032] Стратегия сохранена в latest файл: {latest_file}")
            except Exception as save_error:
                logger.error(f"[ERR-WEB-032] Ошибка при сохранении стратегии в {latest_file}: {save_error}", exc_info=True)
                # Продолжаем, даже если не удалось сохранить в latest файл
            
            logger.info(f"[ERR-WEB-032] Сохранение стратегии завершено" + (f" (валидация: {validation_reason})" if not is_valid else " (валидация пройдена)"))
            
            # Конвертируем все значения в нативные Python типы
            # Создаем словарь параметров из OptimizedParams, исключая kama параметры, если они есть
            optimized_params_dict = {}
            if hasattr(optimized_params, 'entry_mult'):
                optimized_params_dict['entry_mult'] = float(optimized_params.entry_mult)
            if hasattr(optimized_params, 'exit_mult'):
                optimized_params_dict['exit_mult'] = float(optimized_params.exit_mult)
            if hasattr(optimized_params, 'atr_len'):
                optimized_params_dict['atr_len'] = int(optimized_params.atr_len)
            if hasattr(optimized_params, 'atr_sl_mult'):
                optimized_params_dict['atr_sl_mult'] = float(optimized_params.atr_sl_mult)
            if hasattr(optimized_params, 'atr_phase_len'):
                optimized_params_dict['atr_phase_len'] = int(optimized_params.atr_phase_len)
            if hasattr(optimized_params, 'atr_phase_mult'):
                optimized_params_dict['atr_phase_mult'] = float(optimized_params.atr_phase_mult)
            if hasattr(optimized_params, 'body_atr_mult'):
                optimized_params_dict['body_atr_mult'] = float(optimized_params.body_atr_mult)
            # Добавляем новые параметры BreakoutStrategy
            if hasattr(optimized_params, 'ema_fast_len'):
                optimized_params_dict['ema_fast_len'] = int(optimized_params.ema_fast_len)
            if hasattr(optimized_params, 'ema_slow_len'):
                optimized_params_dict['ema_slow_len'] = int(optimized_params.ema_slow_len)
            if hasattr(optimized_params, 'range_len'):
                optimized_params_dict['range_len'] = int(optimized_params.range_len)
            if hasattr(optimized_params, 'sl_atr'):
                optimized_params_dict['sl_atr'] = float(optimized_params.sl_atr)
            if hasattr(optimized_params, 'tp_r'):
                optimized_params_dict['tp_r'] = float(optimized_params.tp_r)
            if hasattr(optimized_params, 'body_atr_threshold'):
                optimized_params_dict['body_atr_threshold'] = float(optimized_params.body_atr_threshold)
            if hasattr(optimized_params, 'bias'):
                optimized_params_dict['bias'] = float(optimized_params.bias)
            # Добавляем старые kama параметры только для обратной совместимости (если существуют)
            if hasattr(optimized_params, 'kama_len'):
                optimized_params_dict['kama_len'] = int(optimized_params.kama_len)
            if hasattr(optimized_params, 'kama_fast'):
                optimized_params_dict['kama_fast'] = int(optimized_params.kama_fast)
            if hasattr(optimized_params, 'kama_slow'):
                optimized_params_dict['kama_slow'] = int(optimized_params.kama_slow)
            
            # Функция для конвертации boolean и других типов в JSON-совместимые
            def convert_to_json_safe(obj):
                """Рекурсивно конвертирует объекты в JSON-совместимые типы"""
                if isinstance(obj, bool):
                    return obj  # JSON поддерживает boolean, но убедимся
                elif isinstance(obj, (int, float, str, type(None))):
                    return obj
                elif isinstance(obj, dict):
                    return {k: convert_to_json_safe(v) for k, v in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_to_json_safe(item) for item in obj]
                else:
                    # Для других типов (numpy types, etc.) конвертируем в базовые Python типы
                    try:
                        return float(obj) if isinstance(obj, (np.integer, np.floating)) else str(obj)
                    except (ValueError, TypeError):
                        return str(obj)
            
            # Конвертируем generations_data с обработкой boolean значений
            generations_data_json = []
            if generations_data:
                for gen in generations_data:
                    gen_dict = asdict(gen)
                    # Конвертируем best_params, который может содержать boolean
                    if 'best_params' in gen_dict:
                        gen_dict['best_params'] = convert_to_json_safe(gen_dict['best_params'])
                    generations_data_json.append(convert_to_json_safe(gen_dict))
            
            result_data = {
                'success': True,
                'figi': figi,
                'optimized_params': optimized_params_dict,
                'generations_data': generations_data_json,
                'validation_results': validation_results,
                'train_result': convert_to_json_safe(asdict(val_result)) if val_result else None,
                'archive_result': archive_result,  # Результат архивирования
                'metrics': {
                    'fitness_score': float(optimized_params.fitness_score),
                    'train_profit_pct': float(optimized_params.total_profit_pct),
                    'train_sharpe_ratio': float(optimized_params.sharpe_ratio),
                    'train_max_drawdown_pct': float(optimized_params.max_drawdown_pct),
                    'train_win_rate': float(optimized_params.win_rate),
                    'train_total_trades': int(optimized_params.total_trades),
                    'val_profit_pct': float(val_result.total_profit_pct) if val_result else 0.0,
                    'val_sharpe_ratio': float(val_result.sharpe_ratio) if val_result else 0.0,
                    'val_max_drawdown_pct': float(val_result.max_drawdown_pct) if val_result else 0.0,
                    'val_win_rate': float((val_result.winning_trades / val_result.total_trades * 100) if val_result and val_result.total_trades > 0 else 0),
                    'val_total_trades': int(val_result.total_trades) if val_result else 0,
                },
                'strategy_file': strategy_file,
                'timeframe': getattr(adaptive_strategy, 'timeframe', None),  # Сохраняем таймфрейм, если есть
                'validation_passed': is_valid,
                'validation_reason': validation_reason,
                'overfitting_detected': False,
                'auto_retry_available': False,
            }
            
            # Проверяем на критическое переобучение
            train_profit = optimized_params.total_profit_pct
            val_profit = val_result.total_profit_pct if val_result else 0.0
            
            if train_profit > 0 and val_profit < 0:
                # Критическое переобучение - предлагаем автоматический перебор
                result_data['overfitting_detected'] = True
                result_data['auto_retry_available'] = True
                result_data['overfitting_info'] = {
                    'train_profit': train_profit,
                    'val_profit': val_profit,
                    'message': 'Обучение прибыльно, но валидация убыточна. Рекомендуется автоматический перебор параметров.',
                }
            
            return jsonify(result_data)
    
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        error_type = type(e).__name__
        error_message = str(e)
        
        # Получаем оригинальную ошибку, если она была обернута
        original_error = None
        if hasattr(e, '__cause__') and e.__cause__:
            original_error = str(e.__cause__)
            error_message = f"{error_message} (Исходная ошибка: {original_error})"
        
        logger.error(f"[ERR-WEB-030] ========== КРИТИЧЕСКАЯ ОШИБКА В optimize_strategy_api ==========")
        logger.error(f"[ERR-WEB-030] Тип ошибки: {error_type}")
        logger.error(f"[ERR-WEB-030] Сообщение: {error_message}")
        if original_error:
            logger.error(f"[ERR-WEB-030] Исходная ошибка: {original_error}")
        logger.error(f"[ERR-WEB-030] Traceback:\n{error_traceback}")
        logger.error(f"[ERR-WEB-030] =================================================================")
        
        # Извлекаем последние 5 строк traceback для деталей
        traceback_lines = error_traceback.split('\n')
        details = traceback_lines[-10:] if len(traceback_lines) > 10 else traceback_lines
        
        # Возвращаем более детальную информацию об ошибке
        return jsonify({
            'success': False,
            'error': f'[ERR-WEB-030] {error_message}',
            'error_type': error_type,
            'error_code': 'ERR-WEB-030',
            'details': details,
            'original_error': original_error if original_error else None
        }), 500

@app.route('/api/strategy/optimize_anti_overfit', methods=['POST'])
def optimize_anti_overfit_api():
    """Автоматическая оптимизация с защитой от переобучения - перебор параметров до получения прибыльной стратегии"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        years = float(data.get('years', 1.0))
        interval_str = data.get('interval', 'day')
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        max_attempts = int(data.get('max_attempts', 5))
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Загружаем свечи
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=years * 365)
            
            logger.info(f"Автоматическая оптимизация с защитой от переобучения: {figi}")
            
            all_candles = []
            current_from = from_date
            
            # Лимиты API на один запрос: hour = 7 дней, day = 365 дней
            chunk_days = 7 if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
            
            while current_from < to_date:
                current_to = min(current_from + timedelta(days=chunk_days), to_date)
                
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=current_from,
                        to=current_to,
                        interval=candle_interval
                    )
                    
                    if candles_response.candles:
                        all_candles.extend(candles_response.candles)
                except Exception as e:
                    logger.error(f"Ошибка при загрузке свечей: {e}")
                    break
                
                current_from = current_to
            
            if len(all_candles) < 100:
                return jsonify({'success': False, 'error': f'Недостаточно данных: {len(all_candles)} свечей'}), 400
            
            # Конвертируем в формат для бэктестинга
            backtest_candles = []
            for candle in all_candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # Запускаем автоматическую оптимизацию
            optimal_strategy, attempts = auto_optimize_until_profitable(
                figi=figi,
                candles=backtest_candles,
                initial_balance=initial_balance,
                commission=commission,
                max_attempts=max_attempts,
                min_val_profit=1.0,
                max_overfitting_ratio=0.5,
            )
            
            if optimal_strategy:
                # НЕ сохраняем стратегию автоматически - пользователь должен подтвердить
                # Сохраняем стратегию во временный файл для предпросмотра
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                temp_strategy_file = f"strategies/{figi}_optimized_anti_overfit_{timestamp}.json"
                
                # Сохраняем стратегию, но помечаем как требующую подтверждения
                save_optimized_strategy(optimal_strategy, temp_strategy_file)
                
                # Формируем данные о попытках
                attempts_data = []
                for attempt in attempts:
                    attempts_data.append({
                        'attempt_number': attempt.attempt_number,
                        'train_profit': attempt.train_profit,
                        'val_profit': attempt.val_profit,
                        'overfitting_score': attempt.overfitting_score,
                        'success': attempt.success,
                    })
                
                return jsonify(convert_to_native_types({
                    'success': True,
                    'strategy_file': temp_strategy_file.replace('strategies/', ''),
                    'figi': figi,
                    'attempts': attempts_data,
                    'total_attempts': len(attempts),
                    'final_profit': optimal_strategy.optimized_params.total_profit_pct,
                    'final_val_profit': optimal_strategy.optimized_params.total_profit_pct,
                    'requires_confirmation': True,  # Требует подтверждения перед сохранением
                    'strategy_params': convert_to_native_types(asdict(optimal_strategy.optimized_params)),  # Параметры для отображения
                }))
            else:
                # Все попытки неудачны
                attempts_data = []
                for attempt in attempts:
                    attempts_data.append({
                        'attempt_number': attempt.attempt_number,
                        'train_profit': attempt.train_profit,
                        'val_profit': attempt.val_profit,
                        'overfitting_score': attempt.overfitting_score,
                        'success': attempt.success,
                    })
                
                return jsonify(convert_to_native_types({
                    'success': False,
                    'error': f'Не удалось получить прибыльную стратегию за {max_attempts} попыток',
                    'attempts': attempts_data,
                    'total_attempts': len(attempts),
                }))
    
    except Exception as e:
        logger.error(f"Error in optimize_anti_overfit_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/ab_test', methods=['POST'])
def ab_test_strategy_api():
    """A/B тестирование фильтров стратегии"""
    try:
        data = request.get_json() or {}
        strategy_file = data.get('strategy_file')
        figi = data.get('figi')
        years = float(data.get('years', 1.0))  # Период для тестирования
        interval_str = data.get('interval', 'day')
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not strategy_file:
            return jsonify({'success': False, 'error': 'Не указан файл стратегии'}), 400
        
        # Загружаем стратегию
        strategy_path = f"strategies/{strategy_file}"
        if not os.path.exists(strategy_path):
            return jsonify({'success': False, 'error': f'Файл стратегии не найден: {strategy_file}'}), 404
        
        base_strategy = load_optimized_strategy(strategy_path)
        
        # Определяем FIGI из стратегии или из запроса
        if not figi:
            figi = base_strategy.figi
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Загружаем свечи для тестирования
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=years * 365)
            
            logger.info(f"A/B тестирование: загрузка данных с {from_date} по {to_date} для {figi}")
            
            all_candles = []
            current_from = from_date
            
            # Лимиты API на один запрос: hour = 7 дней, day = 365 дней
            chunk_days = 7 if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
            
            while current_from < to_date:
                current_to = min(current_from + timedelta(days=chunk_days), to_date)
                
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=current_from,
                        to=current_to,
                        interval=candle_interval
                    )
                    
                    if candles_response.candles:
                        all_candles.extend(candles_response.candles)
                except Exception as e:
                    logger.error(f"Ошибка при загрузке свечей: {e}")
                    break
                
                current_from = current_to
            
            if len(all_candles) < 100:
                return jsonify({'success': False, 'error': f'Недостаточно данных для A/B тестирования: {len(all_candles)} свечей'}), 400
            
            # Конвертируем в формат для бэктестинга
            backtest_candles = []
            for candle in all_candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # Запускаем A/B тесты
            results = []
            from strategy_ab_tester import FILTERS
            
            for filter_name in FILTERS.keys():
                try:
                    result = run_ab_test_on_candles(
                        base_strategy=base_strategy,
                        candles=backtest_candles,
                        filter_to_disable=filter_name,
                        initial_balance=initial_balance,
                        commission=commission,
                    )
                    results.append(convert_to_native_types({
                        'filter_name': result.filter_name,
                        'base_metrics': result.base_metrics,
                        'test_metrics': result.test_metrics,
                        'deltas': result.deltas,
                        'improvement': result.improvement,
                    }))
                except Exception as e:
                    logger.error(f"Ошибка при A/B тестировании фильтра {filter_name}: {e}")
                    continue
            
            # Анализируем результаты и определяем рекомендации
            base_metrics = results[0]['base_metrics'] if results else {}
            base_profit = base_metrics.get('profit', 0.0)
            
            # Конвертируем результаты в ABTestResult для анализа
            ab_test_results = []
            for r in results:
                from strategy_ab_tester import ABTestResult
                ab_test_results.append(ABTestResult(
                    filter_name=r['filter_name'],
                    base_metrics=r['base_metrics'],
                    test_metrics=r['test_metrics'],
                    deltas=r['deltas'],
                    improvement=r['improvement'],
                ))
            
            # Анализируем результаты
            from strategy_auto_retrain import analyze_ab_test_results
            recommendations = analyze_ab_test_results(ab_test_results, base_profit, min_profit_threshold=1.0)
            
            # Формируем рекомендации
            recommendations_data = []
            for rec in recommendations:
                recommendations_data.append({
                    'filter_name': rec.filter_name,
                    'should_disable': rec.should_disable,
                    'should_weaken': rec.should_weaken,
                    'improvement_score': rec.improvement_score,
                    'current_profit': rec.current_profit,
                    'test_profit': rec.test_profit,
                })
            
            # Определяем, нужна ли автоматическая переобучка
            needs_retrain = base_profit < 1.0 and any(r.should_disable or r.should_weaken for r in recommendations)
            
            return jsonify(convert_to_native_types({
                'success': True,
                'strategy_file': strategy_file,
                'figi': figi,
                'results': results,
                'base_metrics': base_metrics,
                'recommendations': recommendations_data,
                'needs_retrain': needs_retrain,
                'base_profit': base_profit,
            }))
    
    except Exception as e:
        logger.error(f"Error in ab_test_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_retrain', methods=['POST'])
def auto_retrain_strategy_api():
    """Автоматическое переобучение стратегии с ослабленными фильтрами"""
    try:
        data = request.get_json() or {}
        strategy_file = data.get('strategy_file')
        figi = data.get('figi')
        years = float(data.get('years', 1.0))
        interval_str = data.get('interval', 'day')
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not strategy_file:
            return jsonify({'success': False, 'error': 'Не указан файл стратегии'}), 400
        
        # Загружаем стратегию
        strategy_path = f"strategies/{strategy_file}"
        if not os.path.exists(strategy_path):
            return jsonify({'success': False, 'error': f'Файл стратегии не найден: {strategy_file}'}), 404
        
        base_strategy = load_optimized_strategy(strategy_path)
        
        if not figi:
            figi = base_strategy.figi
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Загружаем свечи для тестирования
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=years * 365)
            
            logger.info(f"Автоматическое переобучение: загрузка данных с {from_date} по {to_date} для {figi}")
            
            all_candles = []
            current_from = from_date
            
            # Лимиты API на один запрос: hour = 7 дней, day = 365 дней
            chunk_days = 7 if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
            
            while current_from < to_date:
                current_to = min(current_from + timedelta(days=chunk_days), to_date)
                
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=current_from,
                        to=current_to,
                        interval=candle_interval
                    )
                    
                    if candles_response.candles:
                        all_candles.extend(candles_response.candles)
                except Exception as e:
                    logger.error(f"Ошибка при загрузке свечей: {e}")
                    break
                
                current_from = current_to
            
            if len(all_candles) < 100:
                return jsonify({'success': False, 'error': f'Недостаточно данных: {len(all_candles)} свечей'}), 400
            
            # Конвертируем в формат для бэктестинга
            backtest_candles = []
            for candle in all_candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # Запускаем A/B тесты для анализа
            from strategy_ab_tester import FILTERS, run_ab_test_on_candles
            ab_results = []
            
            for filter_name in FILTERS.keys():
                try:
                    result = run_ab_test_on_candles(
                        base_strategy=base_strategy,
                        candles=backtest_candles,
                        filter_to_disable=filter_name,
                        initial_balance=initial_balance,
                        commission=commission,
                    )
                    ab_results.append(result)
                except Exception as e:
                    logger.error(f"Ошибка при A/B тестировании фильтра {filter_name}: {e}")
                    continue
            
            # Создаем оптимизатор для переобучения
            optimizer = StrategyOptimizer(
                candles=backtest_candles,
                initial_balance=initial_balance,
                commission=commission,
                validation_split=0.2,
            )
            
            # Запускаем автоматическое переобучение
            from strategy_auto_retrain import auto_retrain_with_weakened_filters
            new_strategy, messages = auto_retrain_with_weakened_filters(
                base_strategy=base_strategy,
                candles=backtest_candles,
                ab_results=ab_results,
                optimizer=optimizer,
                min_profit_threshold=1.0,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            if new_strategy:
                # Сохраняем новую стратегию
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                new_strategy_file = f"strategies/{figi}_optimized_weakened_{timestamp}.json"
                save_optimized_strategy(new_strategy, new_strategy_file)
                
                return jsonify(convert_to_native_types({
                    'success': True,
                    'strategy_file': new_strategy_file.replace('strategies/', ''),
                    'figi': figi,
                    'messages': messages,
                    'profit': new_strategy.optimized_params.total_profit_pct,
                }))
            else:
                return jsonify(convert_to_native_types({
                    'success': False,
                    'messages': messages,
                    'error': 'Не удалось получить положительный результат после ослабления фильтров',
                }))
    
    except Exception as e:
        logger.error(f"Error in auto_retrain_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/list')
def list_strategies_api():
    """Получить список всех сохраненных стратегий"""
    try:
        # Параметр для включения необученных стратегий (для списка переобучения)
        include_unlearned = request.args.get('include_unlearned', 'false').lower() == 'true'
        strategies_dir = "strategies"
        if not os.path.exists(strategies_dir):
            return jsonify({'success': True, 'strategies': []})
        
        # Ищем все файлы стратегий (включая версии с timestamp)
        # Исключаем архивные файлы из списка
        strategy_files = [
            f for f in glob.glob(f"{strategies_dir}/*_optimized*.json")
            if not os.path.basename(f).startswith('archive_')
        ]
        strategies = []
        
        # Фильтруем latest файлы - показываем только если нет файлов с timestamp
        # latest файл: {figi}_optimized.json (без timestamp)
        # timestamp файл: {figi}_optimized_{timestamp}.json
        latest_files = set()  # Множество FIGI, для которых есть файлы с timestamp
        for file_path in strategy_files:
            file_name = os.path.basename(file_path)
            if '_optimized_' in file_name and file_name.endswith('.json'):
                # Это файл с timestamp - извлекаем FIGI
                parts = file_name.replace('_optimized_', '|').replace('.json', '').split('|')
                if len(parts) == 2:
                    figi = parts[0]
                    latest_files.add(figi)  # Для этого FIGI есть файл с timestamp
        
        for file_path in strategy_files:
            try:
                file_name = os.path.basename(file_path)
                
                # Пропускаем latest файлы, если для этого FIGI есть файлы с timestamp
                if '_optimized_' not in file_name:  # Это latest файл (без timestamp)
                    # Извлекаем FIGI из имени файла: {figi}_optimized.json
                    if file_name.endswith('_optimized.json'):
                        figi = file_name.replace('_optimized.json', '')
                        if figi in latest_files:
                            # Для этого FIGI есть файлы с timestamp - пропускаем latest файл
                            continue
                
                # Оптимизация: загружаем только метаданные из JSON, не создавая экземпляр стратегии
                # Это намного быстрее для списка стратегий
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        strategy_data = json.load(f)
                    
                    # Извлекаем данные напрямую из JSON
                    params = strategy_data.get('params', {})
                    figi = strategy_data.get('figi', '')
                    
                    # Пропускаем стратегии с нулевыми метриками (необученные шаблоны)
                    # Но только если не запрошены необученные стратегии (для списка переобучения)
                    if not include_unlearned:
                        total_trades = params.get('total_trades', 0)
                        fitness_score = params.get('fitness_score', 0.0)
                        total_profit_pct = params.get('total_profit_pct', 0.0)
                        # Проверяем, что стратегия была обучена (есть хотя бы одна сделка или положительный fitness)
                        if (total_trades == 0 and fitness_score == 0.0 and total_profit_pct == 0.0):
                            # Это необученный шаблон - пропускаем
                            continue
                    
                    # Извлекаем timestamp из имени файла, если есть
                    timestamp_str = None
                    if '_optimized_' in file_name and file_name.endswith('.json'):
                        # Формат: {figi}_optimized_{timestamp}.json
                        parts = file_name.replace('_optimized_', '|').replace('.json', '').split('|')
                        if len(parts) == 2:
                            timestamp_str = parts[1]
                    
                    # Парсим дату последнего переобучения
                    last_retrain_date_str = strategy_data.get('last_retrain_date', '')
                    try:
                        from datetime import datetime
                        last_retrain_date = datetime.fromisoformat(last_retrain_date_str) if last_retrain_date_str else datetime.now()
                        retrain_period_days = strategy_data.get('retrain_period_days', 30)
                        days_since_retrain = (datetime.now() - last_retrain_date).days
                        should_retrain = days_since_retrain >= retrain_period_days
                    except:
                        should_retrain = False
                    
                    # Вычисляем score для сравнения
                    profit = params.get('total_profit_pct', 0.0)
                    trades = params.get('total_trades', 0)
                    sharpe = params.get('sharpe_ratio', 0.0)
                    winrate = params.get('win_rate', 0.0)
                    drawdown = abs(params.get('max_drawdown_pct', 0.0))
                    
                    trades_bonus = min(trades / 100.0, 1.0) * 5.0
                    sharpe_bonus = max(sharpe * 10, 0)
                    winrate_bonus = (winrate / 100.0) * 3.0
                    drawdown_penalty = drawdown * 0.5
                    score = profit + trades_bonus + sharpe_bonus + winrate_bonus - drawdown_penalty
                    
                    strategies.append({
                        'figi': figi,
                        'file': file_name,
                        'timestamp': timestamp_str,
                        'last_retrain_date': last_retrain_date_str,
                        'should_retrain': should_retrain,
                        'fitness_score': params.get('fitness_score', 0.0),
                        'total_profit_pct': params.get('total_profit_pct', 0.0),
                        'win_rate': params.get('win_rate', 0.0),
                        'has_pinescript': bool(strategy_data.get('pinescript_code')),
                        'name': strategy_data.get('name', None),
                        'timeframe': strategy_data.get('timeframe', None),  # Сохраняем таймфрейм, если есть
                        '_score': score,  # Внутренний score для сравнения
                        'file_path': file_path,  # Сохраняем путь для архивирования
                    })
                except json.JSONDecodeError as e:
                    logger.warning(f"Ошибка парсинга JSON файла {file_path}: {e}")
                    continue
            except Exception as e:
                logger.warning(f"Не удалось загрузить стратегию из {file_path}: {e}")
                continue
        
        # Если нет стратегий, возвращаем пустой список
        if not strategies:
            return jsonify({'success': True, 'strategies': []})
        
        # Если запрошены все стратегии (для переобучения), показываем все
        if include_unlearned:
            # Показываем все стратегии, отсортированные по FIGI и дате (новые первыми)
            for s in strategies:
                if '_score' in s:
                    s.pop('_score', None)
                if 'file_path' in s:
                    s.pop('file_path', None)
            # Безопасная сортировка с обработкой отсутствующих ключей
            try:
                strategies.sort(key=lambda x: (
                    x.get('figi', ''),
                    x.get('last_retrain_date', '') or ''
                ), reverse=True)
            except Exception as e:
                logger.warning(f"Ошибка при сортировке стратегий: {e}")
                # Просто сортируем по FIGI
                strategies.sort(key=lambda x: x.get('figi', ''), reverse=True)
            best_strategies = strategies
        else:
            # Группируем стратегии по FIGI и оставляем только лучшую для каждого
            strategies_by_figi = defaultdict(list)
            for s in strategies:
                figi = s.get('figi', '')
                if figi:  # Пропускаем стратегии без FIGI
                    strategies_by_figi[figi].append(s)
            
            # Для каждого FIGI выбираем лучшую стратегию (по score) для показа в списке
            # НО НЕ архивируем остальные автоматически - архивирование происходит только
            # при сохранении новой стратегии через process_new_strategy
            best_strategies = []
            
            for figi, figi_strategies in strategies_by_figi.items():
                if not figi_strategies:
                    continue  # Пропускаем пустые списки
                    
                # Сортируем по score (лучшие первыми)
                figi_strategies.sort(key=lambda x: x.get('_score', float('-inf')), reverse=True)
                
                # Лучшая стратегия идет в список
                best = figi_strategies[0]
                # Удаляем служебные поля перед возвратом
                if '_score' in best:
                    best.pop('_score', None)
                if 'file_path' in best:
                    best.pop('file_path', None)
                best_strategies.append(best)
                
                # НЕ архивируем остальные стратегии автоматически
                # Они останутся в папке strategies/ и могут быть выбраны пользователем
                # Архивирование происходит только при сохранении новой стратегии,
                # если она лучше старой (через process_new_strategy)
            
            # Сортируем финальный список: сначала по FIGI, потом по дате обучения (новые первыми)
            try:
                best_strategies.sort(key=lambda x: (
                    x.get('figi', ''),
                    x.get('last_retrain_date', '') or ''
                ), reverse=True)
            except Exception as e:
                logger.warning(f"Ошибка при сортировке best_strategies: {e}")
                # Просто сортируем по FIGI
                best_strategies.sort(key=lambda x: x.get('figi', ''), reverse=True)
        
        # Конвертируем все значения в нативные типы
        strategies_converted = [convert_to_native_types(s) for s in best_strategies]
        return jsonify({'success': True, 'strategies': strategies_converted})
    except Exception as e:
        logger.error(f"Error in list_strategies_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/best/<figi>', methods=['GET'])
def get_best_strategy_api(figi):
    """Получить лучшую стратегию для указанного FIGI (по fitness_score)"""
    try:
        strategies_dir = "strategies"
        if not os.path.exists(strategies_dir):
            return jsonify({'success': False, 'error': 'Папка strategies не найдена'}), 404
        
        # Ищем все файлы стратегий для этого FIGI
        strategy_files = glob.glob(f"{strategies_dir}/{figi}_optimized*.json")
        
        if not strategy_files:
            return jsonify({'success': False, 'error': f'Стратегии для {figi} не найдены'}), 404
        
        best_strategy = None
        best_fitness = float('-inf')
        
        for file_path in strategy_files:
            try:
                strategy = load_optimized_strategy(file_path)
                # Пропускаем стратегии с нулевыми метриками
                if (strategy.optimized_params.total_trades == 0 and 
                    strategy.optimized_params.fitness_score == 0.0 and 
                    strategy.optimized_params.total_profit_pct == 0.0):
                    continue
                
                # Ищем стратегию с максимальным fitness_score
                if strategy.optimized_params.fitness_score > best_fitness:
                    best_fitness = strategy.optimized_params.fitness_score
                    best_strategy = strategy
            except Exception as e:
                logger.warning(f"Не удалось загрузить стратегию из {file_path}: {e}")
                continue
        
        if not best_strategy:
            return jsonify({'success': False, 'error': f'Не найдено обученных стратегий для {figi}'}), 404
        
        # Формируем параметры для Breakout-Core
        params = best_strategy.optimized_params
        strategy_params = {}
        
        # Маппинг параметров из OptimizedParams в параметры Breakout-Core
        if hasattr(params, 'ema_fast_len') and params.ema_fast_len is not None:
            strategy_params['ema_fast_len'] = int(params.ema_fast_len)
        elif hasattr(params, 'kama_len') and params.kama_len is not None:
            strategy_params['ema_fast_len'] = int(params.kama_len)
        else:
            strategy_params['ema_fast_len'] = 20  # Исправлен дефолт: 20 (было 21)
        
        if hasattr(params, 'ema_slow_len') and params.ema_slow_len is not None:
            strategy_params['ema_slow_len'] = int(params.ema_slow_len)
        elif hasattr(params, 'kama_slow') and params.kama_slow is not None:
            strategy_params['ema_slow_len'] = int(params.kama_slow)
        else:
            strategy_params['ema_slow_len'] = 50
        
        if hasattr(params, 'range_len') and params.range_len is not None:
            strategy_params['range_len'] = int(params.range_len)
        elif hasattr(params, 'atr_phase_len') and params.atr_phase_len is not None:
            strategy_params['range_len'] = int(params.atr_phase_len)
        else:
            strategy_params['range_len'] = 3
        
        if hasattr(params, 'atr_len') and params.atr_len is not None:
            strategy_params['atr_len'] = int(params.atr_len)
        else:
            strategy_params['atr_len'] = 14
        
        if hasattr(params, 'sl_atr') and params.sl_atr is not None:
            strategy_params['sl_atr'] = float(params.sl_atr)
        elif hasattr(params, 'atr_sl_mult') and params.atr_sl_mult is not None:
            strategy_params['sl_atr'] = float(params.atr_sl_mult)
        elif hasattr(params, 'entry_mult') and params.entry_mult is not None:
            strategy_params['sl_atr'] = float(params.entry_mult)
        else:
            strategy_params['sl_atr'] = 1.0
        
        if hasattr(params, 'tp_r') and params.tp_r is not None:
            strategy_params['tp_r'] = float(params.tp_r)
        elif hasattr(params, 'exit_mult') and params.exit_mult is not None:
            strategy_params['tp_r'] = float(params.exit_mult)
        else:
            strategy_params['tp_r'] = 1.8
        
        if hasattr(params, 'body_atr_threshold') and params.body_atr_threshold is not None:
            strategy_params['body_atr_threshold'] = float(params.body_atr_threshold)
        elif hasattr(params, 'body_atr_mult') and params.body_atr_mult is not None:
            strategy_params['body_atr_threshold'] = float(params.body_atr_mult)
        else:
            strategy_params['body_atr_threshold'] = 0.5
        
        if hasattr(params, 'atr_phase_len') and params.atr_phase_len is not None:
            strategy_params['atr_phase_len'] = int(params.atr_phase_len)
        else:
            strategy_params['atr_phase_len'] = 10
        
        if hasattr(params, 'atr_phase_mult') and params.atr_phase_mult is not None:
            strategy_params['atr_phase_mult'] = float(params.atr_phase_mult)
        else:
            strategy_params['atr_phase_mult'] = 1.0
        
        if hasattr(params, 'bias') and params.bias is not None:
            strategy_params['bias'] = float(params.bias)
        else:
            strategy_params['bias'] = 1.0
        
        return jsonify({
            'success': True,
            'figi': figi,
            'fitness_score': float(best_strategy.optimized_params.fitness_score),
            'total_profit_pct': float(best_strategy.optimized_params.total_profit_pct),
            'total_trades': int(best_strategy.optimized_params.total_trades),
            'params': strategy_params
        })
    except Exception as e:
        logger.error(f"Error in get_best_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/delete', methods=['POST'])
def delete_strategy_api():
    """Удалить стратегию по имени файла"""
    try:
        data = request.get_json() or {}
        file_name = data.get('file')
        
        if not file_name:
            return jsonify({'success': False, 'error': 'Не указано имя файла'}), 400
        
        # Безопасность: проверяем, что файл находится в директории strategies
        if '..' in file_name or '/' in file_name.replace('\\', '/') or file_name.startswith('/'):
            return jsonify({'success': False, 'error': 'Недопустимое имя файла'}), 400
        
        file_path = os.path.join('strategies', file_name)
        
        if not os.path.exists(file_path):
            return jsonify({'success': False, 'error': 'Файл не найден'}), 404
        
        # Удаляем файл
        os.remove(file_path)
        logger.info(f"Стратегия удалена: {file_path}")
        
        return jsonify({
            'success': True,
            'message': f'Стратегия {file_name} успешно удалена'
        })
    
    except Exception as e:
        logger.error(f"Error in delete_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/load/<figi>')
def load_strategy_api(figi):
    """Загрузить сохраненную оптимизированную стратегию (latest файл)"""
    try:
        strategy_file = f"strategies/{figi}_optimized.json"
        
        if not os.path.exists(strategy_file):
            return jsonify({'success': False, 'error': 'Стратегия не найдена'}), 404
        
        strategy = load_optimized_strategy(strategy_file)
        
        params_dict = asdict(strategy.optimized_params)
        result_data = {
            'success': True,
            'figi': strategy.figi,
            'params': convert_to_native_types(params_dict),
            'last_retrain_date': strategy.last_retrain_date.isoformat(),
            'should_retrain': strategy.should_retrain(),
            'name': getattr(strategy, 'name', 'Breakout-Core'),
            'timeframe': getattr(strategy, 'timeframe', None),
        }
        return jsonify(result_data)
    except Exception as e:
        logger.error(f"Error in load_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/load_file', methods=['GET'])
def load_strategy_file_api():
    """Загрузить сохраненную оптимизированную стратегию по имени файла"""
    try:
        file_name = request.args.get('file', '')
        
        if not file_name:
            return jsonify({'success': False, 'error': 'Не указано имя файла'}), 400
        
        # Безопасность: проверяем, что файл находится в директории strategies
        if '..' in file_name or '/' in file_name.replace('\\', '/') or file_name.startswith('/'):
            return jsonify({'success': False, 'error': 'Недопустимое имя файла'}), 400
        
        strategy_file = os.path.join('strategies', file_name)
        
        if not os.path.exists(strategy_file):
            return jsonify({'success': False, 'error': 'Файл стратегии не найден'}), 404
        
        strategy = load_optimized_strategy(strategy_file)
        
        params_dict = asdict(strategy.optimized_params)
        result_data = {
            'success': True,
            'figi': strategy.figi,
            'params': convert_to_native_types(params_dict),
            'last_retrain_date': strategy.last_retrain_date.isoformat() if strategy.last_retrain_date else None,
            'should_retrain': strategy.should_retrain() if hasattr(strategy, 'should_retrain') else False,
            'name': getattr(strategy, 'name', 'Breakout-Core'),
            'timeframe': getattr(strategy, 'timeframe', None),
        }
        return jsonify(result_data)
    except Exception as e:
        logger.error(f"Error in load_strategy_file_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_trade/start', methods=['POST'])
def start_auto_trade_api():
    """Запустить автоматическую торговлю"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        account_id = data.get('account_id')
        interval_str = data.get('interval', 'hour')
        trade_percent = float(data.get('trade_percent', 100.0))
        
        if not figi or not account_id:
            return jsonify({'success': False, 'error': 'Не указан FIGI или account_id'}), 400
        
        strategy_file = f"strategies/{figi}_optimized.json"
        if not os.path.exists(strategy_file):
            return jsonify({'success': False, 'error': 'Стратегия не найдена. Обучите стратегию сначала.'}), 404
        
        token = os.environ.get("INVEST_TOKEN")
        if not token:
            return jsonify({'success': False, 'error': 'INVEST_TOKEN не установлен'}), 500
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        trader = start_auto_trader(
            figi=figi,
            account_id=account_id,
            strategy_file=strategy_file,
            token=token,
            interval=interval,
            trade_percent=trade_percent,
        )
        
        return jsonify({
            'success': True,
            'message': 'Автоматическая торговля запущена',
            'status': trader.get_status(),
        })
    
    except Exception as e:
        logger.error(f"Error in start_auto_trade_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_trade/stop', methods=['POST'])
def stop_auto_trade_api():
    """Остановить автоматическую торговлю"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        account_id = data.get('account_id')
        
        if not figi or not account_id:
            return jsonify({'success': False, 'error': 'Не указан FIGI или account_id'}), 400
        
        stopped = stop_auto_trader(figi=figi, account_id=account_id)
        
        if stopped:
            return jsonify({
                'success': True,
                'message': 'Автоматическая торговля остановлена',
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Автоматическая торговля не найдена',
            }), 404
    
    except Exception as e:
        logger.error(f"Error in stop_auto_trade_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_trade/status')
def auto_trade_status_api():
    """Получить статус автоматической торговли"""
    try:
        figi = request.args.get('figi')
        account_id = request.args.get('account_id')
        
        if not figi or not account_id:
            return jsonify({'success': False, 'error': 'Не указан FIGI или account_id'}), 400
        
        status = get_trader_status(figi=figi, account_id=account_id)
        
        if status:
            return jsonify({
                'success': True,
                'status': status,
            })
        else:
            return jsonify({
                'success': True,
                'status': {'is_running': False},
            })
    
    except Exception as e:
        logger.error(f"Error in auto_trade_status_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_trade/logs')
def auto_trade_logs_api():
    """Получить логи автоматической торговли"""
    try:
        figi = request.args.get('figi')
        account_id = request.args.get('account_id')
        limit = int(request.args.get('limit', 100))
        
        if not figi or not account_id:
            return jsonify({'success': False, 'error': 'Не указан FIGI или account_id'}), 400
        
        logs = get_trader_logs(figi=figi, account_id=account_id, limit=limit)
        
        if logs is not None:
            return jsonify({
                'success': True,
                'logs': logs,
            })
        else:
            return jsonify({
                'success': True,
                'logs': [],
            })
    
    except Exception as e:
        logger.error(f"Error in auto_trade_logs_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/auto_trade/chart_data')
def auto_trade_chart_data_api():
    """Получить данные для графика автоторговли"""
    try:
        figi = request.args.get('figi')
        account_id = request.args.get('account_id')
        
        if not figi or not account_id:
            return jsonify({'success': False, 'error': 'Не указан FIGI или account_id'}), 400
        
        chart_data = get_trader_chart_data(figi=figi, account_id=account_id)
        
        if chart_data is not None:
            # Конвертируем данные для JSON
            converted_data = convert_to_native_types(chart_data)
            return jsonify({
                'success': True,
                'chart_data': converted_data,
            })
        else:
            return jsonify({
                'success': True,
                'chart_data': {
                    'price_history': [],
                    'signals_history': [],
                    'equity_history': [],
                    'current_position': 0,
                    'last_signal': None,
                    'candles_count': 0,
                },
            })
    
    except Exception as e:
        logger.error(f"Error in auto_trade_chart_data_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/save_from_code', methods=['POST'])
def save_strategy_from_code_api():
    """Сохранить стратегию из кода (Python или PineScript)"""
    try:
        data = request.get_json() or {}
        code = data.get('code', '')
        pinescript_code = data.get('pinescript_code', '')
        figi = data.get('figi', '')
        strategy_name = data.get('name', '')
        code_type = data.get('code_type', 'python')  # 'python' или 'pinescript'
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Если это PineScript, сохраняем его отдельно
        logger.info(f"Получен запрос на сохранение стратегии: code_type={code_type}, has_code={bool(code)}, has_pinescript_code={bool(pinescript_code)}")
        
        if code_type == 'pinescript' or pinescript_code:
            pinescript_code = pinescript_code or code
            
            if not pinescript_code:
                logger.error("Не указан код PineScript")
                return jsonify({'success': False, 'error': 'Не указан код PineScript'}), 400
            
            logger.info(f"Сохранение PineScript стратегии для FIGI: {figi}, длина кода: {len(pinescript_code)}")
            
            # Создаем базовую стратегию с дефолтными параметрами
            # Для использования PineScript стратегии её нужно будет обучить
            default_params = OptimizedParams(
                kama_len=21,
                kama_fast=2,
                kama_slow=20,
                entry_mult=1.6,
                exit_mult=0.8,
                atr_len=14,
                atr_sl_mult=2.2,
                atr_phase_len=50,
                atr_phase_mult=1.0,
                body_atr_mult=0.5,
                fitness_score=0.0,
                total_profit_pct=0.0,
                sharpe_ratio=0.0,
                max_drawdown_pct=0.0,
                win_rate=0.0,
                total_trades=0
            )
            
            strategy = AdaptiveStrategy(
                figi=figi,
                optimized_params=default_params,
                pinescript_code=pinescript_code,
                name=strategy_name if strategy_name else None,
            )
            
            # Сохраняем стратегию с уникальным именем
            os.makedirs('strategies', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            strategy_file = f"strategies/{figi}_optimized_{timestamp}.json"
            latest_file = f"strategies/{figi}_optimized.json"
            
            try:
                save_optimized_strategy(strategy, strategy_file)
                save_optimized_strategy(strategy, latest_file)
                logger.info(f"Стратегия из PineScript успешно сохранена: {strategy_file} и {latest_file}")
                logger.info(f"PineScript код сохранен, длина: {len(pinescript_code)} символов")
            except Exception as save_error:
                logger.error(f"Ошибка при сохранении PineScript стратегии: {save_error}", exc_info=True)
                return jsonify({'success': False, 'error': f'Ошибка при сохранении файла: {str(save_error)}'}), 500
            
            return jsonify({
                'success': True,
                'message': 'Стратегия из PineScript успешно сохранена. Для использования необходимо обучить стратегию на исторических данных.',
                'file': strategy_file,
            })
        
        # Обычный Python код
        if not code:
            return jsonify({'success': False, 'error': 'Не указан код стратегии'}), 400
        
        # Пытаемся выполнить код и получить стратегию
        try:
            # Создаем безопасное окружение для выполнения кода
            safe_globals = {
                'OptimizedParams': OptimizedParams,
                'AdaptiveStrategy': AdaptiveStrategy,
                '__builtins__': __builtins__,
            }
            
            # Выполняем код
            exec(code, safe_globals)
            
            # Ищем переменную strategy в результате выполнения
            if 'strategy' not in safe_globals:
                return jsonify({'success': False, 'error': 'В коде должна быть определена переменная strategy'}), 400
            
            strategy = safe_globals['strategy']
            
            if not isinstance(strategy, AdaptiveStrategy):
                return jsonify({'success': False, 'error': 'Переменная strategy должна быть экземпляром AdaptiveStrategy'}), 400
            
            # Используем FIGI из стратегии, если он указан, иначе используем переданный FIGI
            strategy_figi = strategy.figi if strategy.figi else figi
            if figi and strategy_figi != figi:
                # Если передан FIGI и он отличается от FIGI в стратегии, обновляем его
                strategy.figi = figi
                strategy_figi = figi
                logger.info(f"FIGI обновлен с {strategy.figi} на {figi}")
            
            # Сохраняем PineScript код если он был передан
            if pinescript_code:
                strategy.pinescript_code = pinescript_code
            
            # Сохраняем стратегию с уникальным именем (дата и время)
            os.makedirs('strategies', exist_ok=True)
            
            # Создаем уникальное имя файла с датой и временем
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            strategy_file = f"strategies/{strategy_figi}_optimized_{timestamp}.json"
            
            # Также сохраняем как последнюю версию для обратной совместимости
            latest_file = f"strategies/{strategy_figi}_optimized.json"
            
            try:
                save_optimized_strategy(strategy, strategy_file)
                save_optimized_strategy(strategy, latest_file)
                logger.info(f"Стратегия из кода сохранена: {strategy_file} и {latest_file}")
            except Exception as save_error:
                logger.error(f"Ошибка при сохранении стратегии: {save_error}", exc_info=True)
                return jsonify({'success': False, 'error': f'Ошибка при сохранении файла: {str(save_error)}'}), 500
            
            return jsonify({
                'success': True,
                'message': 'Стратегия успешно сохранена',
                'file': strategy_file,
            })
        
        except SyntaxError as e:
            return jsonify({'success': False, 'error': f'Синтаксическая ошибка в коде: {e}'}), 400
        except Exception as e:
            return jsonify({'success': False, 'error': f'Ошибка выполнения кода: {e}'}), 400
    
    except Exception as e:
        logger.error(f"Error in save_strategy_from_code_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/walk_forward', methods=['POST'])
def walk_forward_api():
    """Walk-forward анализ стратегии"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        strategy_type = data.get('strategy_type', '')
        train_period_days = int(data.get('train_period_days', 365))
        test_period_days = int(data.get('test_period_days', 90))
        step_days = int(data.get('step_days', 30))
        interval_str = data.get('interval', 'day')
        
        strategy_params = data.get('strategy_params', {})
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        with get_client() as client:
            # Загружаем исторические данные
            to_date = now()
            from_date = to_date - timedelta(days=train_period_days + test_period_days + 365)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            if not candles_response.candles:
                return jsonify({'success': False, 'error': 'Нет данных для анализа'}), 404
            
            backtest_candles = []
            for candle in candles_response.candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            if strategy_type == 'KAMA':
                return jsonify({
                    'success': False,
                    'error': 'KAMAStrategy больше не поддерживается. Эта стратегия показала плохие результаты и приносит финансовые убытки. Используйте создание стратегии через код или выберите сохраненную стратегию.'
                }), 400
            else:
                return jsonify({'success': False, 'error': f'Неизвестный тип стратегии: {strategy_type}. Используйте сохраненную стратегию или создайте новую через код.'}), 400
            
            return jsonify(convert_to_native_types({
                'success': True,
                'walk_forward': wf_result,
            }))
    
    except Exception as e:
        logger.error(f"Error in walk_forward_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/export', methods=['POST'])
def export_strategy_results_api():
    """Экспорт результатов бэктестинга"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        format = data.get('format', 'json')  # 'json' или 'csv'
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Выполняем бэктест для получения результатов
        strategy_type = data.get('strategy_type', '')
        days = int(data.get('days', 30))
        interval_str = data.get('interval', 'hour')
        strategy_params = data.get('strategy_params', {})
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            if not candles_response.candles:
                return jsonify({'success': False, 'error': 'Нет данных для тестирования'}), 404
            
            backtest_candles = []
            for candle in candles_response.candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            if strategy_type == 'KAMA':
                return jsonify({
                    'success': False,
                    'error': 'KAMAStrategy больше не поддерживается. Эта стратегия показала плохие результаты и приносит финансовые убытки. Используйте создание стратегии через код.'
                }), 400
            else:
                return jsonify({'success': False, 'error': f'Неизвестный тип стратегии: {strategy_type}'}), 400
            
            result = backtest_strategy(
                candles=backtest_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            # Сохраняем в файл
            import os
            os.makedirs('exports', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"exports/{figi}_backtest_{timestamp}.{format}"
            
            export_backtest_results(result, filepath, format=format)
            
            return jsonify({
                'success': True,
                'filepath': filepath,
                'message': f'Результаты экспортированы в {filepath}',
            })
    
    except Exception as e:
        logger.error(f"Error in export_strategy_results_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/compare', methods=['POST'])
def compare_strategies_api():
    """Сравнение нескольких стратегий"""
    try:
        data = request.get_json() or {}
        figi = data.get('figi')
        strategies_config = data.get('strategies', [])  # [{'name': '...', 'type': 'KAMA', 'params': {...}}, ...]
        days = int(data.get('days', 30))
        interval_str = data.get('interval', 'hour')
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not figi or not strategies_config:
            return jsonify({'success': False, 'error': 'Не указан FIGI или стратегии'}), 400
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        with get_client() as client:
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            if not candles_response.candles:
                return jsonify({'success': False, 'error': 'Нет данных для тестирования'}), 404
            
            backtest_candles = []
            for candle in candles_response.candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # Подготавливаем стратегии для сравнения
            strategies = []
            for strat_config in strategies_config:
                name = strat_config.get('name', 'Unnamed')
                strat_type = strat_config.get('type', 'KAMA')
                params = strat_config.get('params', {})
                
                if strat_type == 'KAMA':
                    return jsonify({
                        'success': False,
                        'error': 'KAMAStrategy больше не поддерживается. Эта стратегия показала плохие результаты и приносит финансовые убытки. Используйте создание стратегии через код или выберите сохраненную стратегию.'
                    }), 400
                else:
                    return jsonify({'success': False, 'error': f'Неизвестный тип стратегии: {strat_type}. Используйте сохраненную стратегию или создайте новую через код.'}), 400
            
            comparison = compare_strategies(
                candles=backtest_candles,
                strategies=strategies,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            # Конвертируем результаты для JSON
            comparison_json = convert_to_native_types(comparison)
            
            return jsonify({
                'success': True,
                'comparison': comparison_json,
            })
    
    except Exception as e:
        logger.error(f"Error in compare_strategies_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/optimize_advanced', methods=['POST'])
def optimize_strategy_advanced_api():
    """Продвинутая оптимизация стратегии с параметризацией и составной целевой функцией"""
    try:
        # Безопасное получение данных запроса
        try:
            data = request.get_json()
        except Exception as e:
            logger.error(f"Ошибка парсинга JSON: {e}")
            return jsonify({'success': False, 'error': f'Ошибка парсинга JSON: {str(e)}'}), 400
        
        # Проверяем, что data не None и является словарем
        if data is None:
            logger.warning("request.get_json() вернул None, используем пустой словарь")
            data = {}
        elif not isinstance(data, dict):
            logger.warning(f"request.get_json() вернул не словарь: {type(data)}, используем пустой словарь")
            data = {}
        
        # Безопасное извлечение параметров с проверкой типа
        def safe_get(key, default=None):
            """Безопасное получение значения из data"""
            if not isinstance(data, dict):
                return default
            return data.get(key, default)
        
        figi = safe_get('figi')
        years = float(safe_get('years', 4))  # Поддерживает дробные значения (например, 0.1 года)
        interval_str = safe_get('interval', 'day')
        
        # Валидация периода запроса для интервала
        is_valid, error_msg, suggested_years = validate_period_for_interval(years, interval_str)
        if not is_valid:
            logger.warning(f"Превышен максимальный период: {error_msg}")
            return jsonify({
                'success': False,
                'error': error_msg,
                'error_code': '30014',
                'max_days': get_max_period_for_interval(interval_str),
                'interval': interval_str,
                'suggested_years': suggested_years,
                'suggestion': f'Попробуйте уменьшить период до {suggested_years:.1f} года или используйте интервал "День"'
            }), 400
        
        # Параметры оптимизации
        population_size = int(safe_get('population_size', 50))
        generations = int(safe_get('generations', 20))
        mutation_rate = float(safe_get('mutation_rate', 0.1))
        min_trades_per_month = int(safe_get('min_trades_per_month', 20))
        
        # Конфигурация параметров стратегии
        param_config_dict = safe_get('param_config', {})
        
        # Настройки валидации
        train_period = safe_get('train_period')  # {'start': '...', 'end': '...'}
        val_period = safe_get('val_period')  # {'start': '...', 'end': '...'}
        validate_on_val = safe_get('validate_on_val', True)
        filter_overfitted = safe_get('filter_overfitted', True)
        
        initial_balance = float(safe_get('initial_balance', 100000.0))
        commission = float(safe_get('commission', 0.05))
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        # Определяем класс стратегии ПЕРЕД созданием конфигурации параметров
        strategy_file = safe_get('strategy_file')
        strategy_class = None
        
        if strategy_file:
            # Загружаем сохраненную стратегию
            try:
                loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                # Получаем класс стратегии из загруженной стратегии
                if loaded_strategy.strategy is not None:
                    strategy_class = type(loaded_strategy.strategy)
                    logger.info(f"Используется класс стратегии из файла: {strategy_class.__name__}")
                else:
                    # strategy is None - используем BreakoutStrategy по умолчанию
                    logger.warning(f"loaded_strategy.strategy is None, используем BreakoutStrategy")
                    from examples.strategies.breakout_strategy import BreakoutStrategy
                    strategy_class = BreakoutStrategy
            except Exception as e:
                logger.error(f"Ошибка загрузки стратегии из файла {strategy_file}: {e}", exc_info=True)
                return jsonify({
                    'success': False,
                    'error': f'Не удалось загрузить стратегию из файла {strategy_file}: {str(e)}'
                }), 400
        
        if strategy_class is None:
            return jsonify({
                'success': False,
                'error': 'Не указана стратегия для оптимизации. Выберите сохраненную стратегию из списка или создайте новую через вкладку "Добавить стратегию из кода".'
            }), 400
        
        interval_map = {
                'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
                '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
                '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
                'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
                'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        with get_client() as client:
                # Загружаем исторические данные
                to_date = now()
                from_date = to_date - timedelta(days=years * 365)
                
                logger.info(f"Загрузка исторических данных с {from_date} по {to_date} для {figi}")
                
                all_candles = []
                current_from = from_date
                
                # Для интервала HOUR используем 360 дней для избежания ошибки 30014
                chunk_days = 360 if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
                
                while current_from < to_date:
                    current_to = min(current_from + timedelta(days=chunk_days), to_date)
                    
                    try:
                        candles_response = client.market_data.get_candles(
                            instrument_id=figi,
                            from_=current_from,
                            to=current_to,
                            interval=candle_interval
                        )
                        
                        if candles_response.candles:
                            all_candles.extend(candles_response.candles)
                    except Exception as e:
                        error_str = str(e)
                        # Обработка ошибки 30014 - превышен максимальный период для интервала
                        if '30014' in error_str or 'maximum request period' in error_str.lower():
                            # Определяем максимальный период для интервала
                            max_days_map = {
                                CandleInterval.CANDLE_INTERVAL_1_MIN: 1,
                                CandleInterval.CANDLE_INTERVAL_5_MIN: 7,
                                CandleInterval.CANDLE_INTERVAL_15_MIN: 30,
                                CandleInterval.CANDLE_INTERVAL_HOUR: 7,  # API ограничивает 7 дней на запрос
                                CandleInterval.CANDLE_INTERVAL_DAY: 365 * 5,
                            }
                            max_days = max_days_map.get(candle_interval, 365)
                            interval_name = interval_str
                            
                            logger.error(f"Ошибка 30014: превышен максимальный период для интервала {interval_name}")
                            return jsonify({
                                'success': False,
                                'error': f'Превышен максимальный период запроса для интервала "{interval_name}". Максимальный период: {max_days} дней. Уменьшите период запроса или используйте интервал "День" для больших периодов.',
                                'error_code': '30014',
                                'max_days': max_days,
                                'interval': interval_name,
                                'suggestion': f'Попробуйте уменьшить период до {max_days} дней или используйте интервал "День"'
                            }), 400
                        else:
                            # Другие ошибки
                            logger.error(f"Ошибка при загрузке свечей: {e}")
                            raise
                    
                    current_from = current_to
                    
                    if len(all_candles) > 0:
                        logger.info(f"Загружено {len(all_candles)} свечей...")
                
                if len(all_candles) < 100:
                    return jsonify({'success': False, 'error': f'Недостаточно данных: {len(all_candles)} свечей'}), 400
                
                # Конвертируем в формат для бэктестинга
                backtest_candles = []
                for candle in all_candles:
                    backtest_candles.append(BacktestCandle(
                        time=candle.time,
                        open=float(quotation_to_decimal(candle.open)),
                        high=float(quotation_to_decimal(candle.high)),
                        low=float(quotation_to_decimal(candle.low)),
                        close=float(quotation_to_decimal(candle.close)),
                        volume=candle.volume,
                    ))
                
                # Проверяем, что param_config_dict не None и является словарем
                if param_config_dict is None:
                    logger.warning("param_config_dict равен None, используем пустой словарь")
                    param_config_dict = {}
                elif not isinstance(param_config_dict, dict):
                    logger.warning(f"param_config_dict не является словарем: {type(param_config_dict)}, используем пустой словарь")
                    param_config_dict = {}
                
                # Создаем конфигурацию параметров
                # Если param_config_dict пустой, пытаемся определить параметры стратегии автоматически
                if not param_config_dict:
                    logger.info("param_config_dict пустой, пытаемся определить параметры стратегии автоматически")
                    
                    # Пытаемся определить параметры стратегии по её классу
                    if strategy_class:
                        try:
                            import inspect
                            sig = inspect.signature(strategy_class.__init__)
                            strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                            logger.info(f"Параметры стратегии {strategy_class.__name__}: {strategy_params}")
                            
                            # Создаем дефолтную конфигурацию на основе параметров стратегии
                            param_config_dict = {}
                            
                            # BreakoutStrategy параметры
                            if 'ema_fast_len' in strategy_params:
                                param_config_dict['ema_fast_len'] = {'min': 10, 'max': 40, 'step': 1, 'type': 'int'}
                            if 'ema_slow_len' in strategy_params:
                                param_config_dict['ema_slow_len'] = {'min': 30, 'max': 120, 'step': 1, 'type': 'int'}
                            if 'range_len' in strategy_params:
                                param_config_dict['range_len'] = {'min': 2, 'max': 10, 'step': 1, 'type': 'int'}
                            if 'sl_atr' in strategy_params:
                                param_config_dict['sl_atr'] = {'min': 0.6, 'max': 2.5, 'step': 0.1}
                            if 'tp_r' in strategy_params:
                                param_config_dict['tp_r'] = {'min': 1.0, 'max': 4.0, 'step': 0.1}
                            if 'atr_len' in strategy_params:
                                param_config_dict['atr_len'] = {'min': 10, 'max': 20, 'step': 1, 'type': 'int'}
                            
                            if param_config_dict:
                                logger.info(f"Автоматически определена конфигурация параметров: {list(param_config_dict.keys())}")
                            else:
                                logger.warning("Не удалось автоматически определить параметры стратегии, используем дефолтные")
                                # Дефолтная конфигурация для Breakout стратегии
                                param_config_dict = {
                                    'ema_fast_len': {'min': 10, 'max': 40, 'step': 1, 'type': 'int'},
                                    'ema_slow_len': {'min': 30, 'max': 120, 'step': 1, 'type': 'int'},
                                    'range_len': {'min': 2, 'max': 10, 'step': 1, 'type': 'int'},
                                    'sl_atr': {'min': 0.6, 'max': 2.5, 'step': 0.1},
                                    'tp_r': {'min': 1.0, 'max': 4.0, 'step': 0.1},
                                    'atr_len': {'min': 10, 'max': 20, 'step': 1, 'type': 'int'},
                                }
                        except Exception as e:
                            logger.warning(f"Ошибка при определении параметров стратегии: {e}, используем дефолтные")
                            # Дефолтная конфигурация для Breakout стратегии
                            param_config_dict = {
                                'ema_fast_len': {'min': 10, 'max': 40, 'step': 1, 'type': 'int'},
                                'ema_slow_len': {'min': 30, 'max': 120, 'step': 1, 'type': 'int'},
                                'range_len': {'min': 2, 'max': 10, 'step': 1, 'type': 'int'},
                                'sl_atr': {'min': 0.6, 'max': 2.5, 'step': 0.1},
                                'tp_r': {'min': 1.0, 'max': 4.0, 'step': 0.1},
                                'atr_len': {'min': 10, 'max': 20, 'step': 1, 'type': 'int'},
                            }
                    else:
                        # Если класс стратегии еще не определен, используем дефолтные
                        param_config_dict = {
                            'ema_fast_len': {'min': 10, 'max': 40, 'step': 1, 'type': 'int'},
                            'ema_slow_len': {'min': 30, 'max': 120, 'step': 1, 'type': 'int'},
                            'range_len': {'min': 2, 'max': 10, 'step': 1, 'type': 'int'},
                            'sl_atr': {'min': 0.6, 'max': 2.5, 'step': 0.1},
                            'tp_r': {'min': 1.0, 'max': 4.0, 'step': 0.1},
                            'atr_len': {'min': 10, 'max': 20, 'step': 1, 'type': 'int'},
                        }
                    
                    logger.info(f"Используется конфигурация параметров: {list(param_config_dict.keys())}")
                
                param_config = StrategyParameterConfig.from_dict(param_config_dict)
                logger.info(f"Создана конфигурация параметров: {type(param_config)}")
                
                # Настраиваем периоды обучения и валидации
                train_period_tuple = None
                val_period_tuple = None
                
                if train_period and val_period:
                    # Проверяем, что train_period и val_period являются словарями
                    if isinstance(train_period, dict) and isinstance(val_period, dict):
                        try:
                            train_start_str = train_period.get('start')
                            train_end_str = train_period.get('end')
                            val_start_str = val_period.get('start')
                            val_end_str = val_period.get('end')
                        except AttributeError as e:
                            logger.error(f"[LOCATION: web_app.py:2000-2003] Ошибка при получении дат из train_period/val_period: {e}")
                            logger.error(f"train_period type: {type(train_period)}, val_period type: {type(val_period)}")
                            raise
                        
                        if train_start_str and train_end_str and val_start_str and val_end_str:
                            train_start = datetime.fromisoformat(train_start_str)
                            train_end = datetime.fromisoformat(train_end_str)
                            val_start = datetime.fromisoformat(val_start_str)
                            val_end = datetime.fromisoformat(val_end_str)
                            train_period_tuple = (train_start, train_end)
                            val_period_tuple = (val_start, val_end)
                        else:
                            logger.warning("Не все даты указаны в train_period или val_period")
                            train_period_tuple = None
                            val_period_tuple = None
                    else:
                        logger.warning(f"train_period или val_period не являются словарями. train_period: {type(train_period)}, val_period: {type(val_period)}")
                        train_period_tuple = None
                        val_period_tuple = None
                
                # Создаем оптимизатор
                optimizer = AdvancedStrategyOptimizer(
                    candles=backtest_candles,
                    initial_balance=initial_balance,
                    commission=commission,
                    train_period=train_period_tuple,
                    val_period=val_period_tuple,
                )
                
                logger.info(f"Начало продвинутой оптимизации: популяция={population_size}, поколений={generations}")
                logger.info(f"Класс стратегии: {strategy_class.__name__}")
                
                # Запускаем оптимизацию
                # Используем валидацию в фитнесе для предотвращения переобучения
                use_val_in_fitness = safe_get('use_val_in_fitness', False)
                
                optimization_result = optimizer.optimize_genetic_advanced(
                    param_config=param_config,
                    strategy_class=strategy_class,
                    population_size=population_size,
                    generations=generations,
                    mutation_rate=mutation_rate,
                    min_trades_per_month=min_trades_per_month,
                    validate_on_val=validate_on_val,
                    log_generations=True,
                    use_val_in_fitness=use_val_in_fitness,
                )
                
                # Фильтрация переобученных результатов
                passed_filter = True
                auto_tune_filters = safe_get('auto_tune_filters', False)  # Автоматическая настройка фильтров
                
                # Проверяем критически малое количество сделок В МЕСЯЦ
                def calculate_trades_per_month(candles, total_trades):
                    """Рассчитать количество сделок в месяц"""
                    if not candles or total_trades == 0:
                        return 0.0
                    time_span_days = (candles[-1].time - candles[0].time).days
                    time_span_months = time_span_days / 30.0
                    if time_span_months <= 0:
                        return 0.0
                    return total_trades / time_span_months
                
                trades_per_month = 0.0
                if len(optimizer.train_candles) > 0:
                    trades_per_month = calculate_trades_per_month(
                        optimizer.train_candles, 
                        optimization_result.train_result.total_trades
                    )
                
                low_trades = trades_per_month < 20  # Меньше 20 сделок в месяц
                if low_trades:
                    logger.warning(f"⚠️ КРИТИЧЕСКИ МАЛО СДЕЛОК В МЕСЯЦ: {trades_per_month:.1f} (всего {optimization_result.train_result.total_trades}). Рекомендуется минимум 20-30 сделок в месяц.")
                    # Автоматически включаем настройку фильтров при малом количестве сделок
                    if not auto_tune_filters:
                        logger.info("Автоматически включаем настройку фильтров для увеличения количества сделок в месяц")
                        auto_tune_filters = True
                
                # Запускаем автоматическую настройку при малом количестве сделок (даже если filter_overfitted=False)
                if low_trades and auto_tune_filters and optimization_result.val_result:
                    logger.info("=" * 60)
                    logger.info("🔧 ЗАПУСК АВТОМАТИЧЕСКОЙ НАСТРОЙКИ ДЛЯ УВЕЛИЧЕНИЯ КОЛИЧЕСТВА СДЕЛОК")
                    logger.info("=" * 60)
                    train_trades_per_month = calculate_trades_per_month(optimizer.train_candles, optimization_result.train_result.total_trades)
                    val_trades_per_month = calculate_trades_per_month(optimizer.val_candles, optimization_result.val_result.total_trades) if optimizer.val_candles else 0.0
                    logger.info(f"Обучение: Прибыль={optimization_result.train_result.total_profit_pct:.2f}%, PF={optimization_result.train_result.profit_factor:.2f}, Сделок={optimization_result.train_result.total_trades} ({train_trades_per_month:.1f}/мес)")
                    logger.info(f"Валидация: Прибыль={optimization_result.val_result.total_profit_pct:.2f}%, PF={optimization_result.val_result.profit_factor:.2f}, Сделок={optimization_result.val_result.total_trades} ({val_trades_per_month:.1f}/мес)")
                    logger.info(f"⚠️ ЦЕЛЬ: УВЕЛИЧИТЬ КОЛИЧЕСТВО СДЕЛОК В МЕСЯЦ (сейчас {train_trades_per_month:.1f}, нужно минимум 20-30)")
                    try:
                        from auto_filter_tuner import AutoFilterTuner, FilterConfig
                        
                        try:
                            best_params = optimization_result.best_params
                            
                            if not isinstance(best_params, dict):
                                logger.warning(f"[LOCATION: web_app.py:2154] best_params не является словарем: {type(best_params)}, используем пустой словарь")
                                best_params = {}
                            
                            filter_keys = ['use_volatility_filter', 'use_trend_filter', 
                                          'use_candle_body_filter', 'use_adx_filter', 'adx_threshold']
                            base_params = {k: v for k, v in best_params.items() if k not in filter_keys}
                        except AttributeError as e:
                            logger.error(f"[LOCATION: web_app.py:2162] Ошибка при работе с best_params: {e}")
                            logger.error(f"optimization_result.best_params type: {type(optimization_result.best_params)}")
                            raise
                        
                        tuner = AutoFilterTuner(
                            train_candles=optimizer.train_candles,
                            val_candles=optimizer.val_candles,
                            initial_balance=optimizer.initial_balance,
                            commission=optimizer.commission,
                        )
                        
                        tuning_result = tuner.tune_filters(
                            strategy_class=strategy_class,
                            base_params=base_params,
                            base_train_result=optimization_result.train_result,
                            base_val_result=optimization_result.val_result,
                            max_combinations=30,  # Больше комбинаций при малом количестве сделок
                            tune_parameters=True,
                        )
                        
                        if tuning_result.improvement_score > 0:
                            new_train_trades_per_month = calculate_trades_per_month(optimizer.train_candles, tuning_result.train_result.total_trades)
                            new_val_trades_per_month = calculate_trades_per_month(optimizer.val_candles, tuning_result.val_result.total_trades) if optimizer.val_candles else 0.0
                            logger.info(f"✅ Настройка улучшила результаты! Улучшение: {tuning_result.improvement_score:.2f}")
                            logger.info(f"Новые результаты: Train Trades={tuning_result.train_result.total_trades} ({new_train_trades_per_month:.1f}/мес), Val Trades={tuning_result.val_result.total_trades} ({new_val_trades_per_month:.1f}/мес)")
                            
                            # Обновляем best_params с улучшенными параметрами
                            if tuning_result.best_params:
                                optimization_result.best_params = tuning_result.best_params
                            elif tuning_result.best_filter_config:
                                # Если настраивались только фильтры, обновляем best_params
                                filter_dict = tuning_result.best_filter_config.to_dict()
                                optimization_result.best_params.update(filter_dict)
                            
                            # Обновляем результаты
                            optimization_result.train_result = tuning_result.train_result
                            optimization_result.val_result = tuning_result.val_result
                            
                            auto_tuned = True
                        else:
                            logger.warning("⚠️ Настройка не улучшила результаты")
                            auto_tuned = False
                    except Exception as tuning_error:
                        logger.error(f"Ошибка при автоматической настройке: {tuning_error}", exc_info=True)
                        auto_tuned = False
                
                if filter_overfitted:
                    passed_filter = optimizer.filter_overfitted(optimization_result)
                    if not passed_filter:
                        logger.warning("Стратегия не прошла фильтрацию переобучения")
                        logger.info(f"auto_tune_filters={auto_tune_filters}, val_result exists={optimization_result.val_result is not None}")
                        
                        # Если включена автоматическая настройка фильтров и стратегия не прошла фильтрацию
                        if auto_tune_filters and optimization_result.val_result:
                            logger.info("=" * 60)
                            logger.info("🔧 ЗАПУСК АВТОМАТИЧЕСКОЙ НАСТРОЙКИ ФИЛЬТРОВ И ПАРАМЕТРОВ")
                            logger.info("=" * 60)
                            logger.info(f"Обучение: Прибыль={optimization_result.train_result.total_profit_pct:.2f}%, PF={optimization_result.train_result.profit_factor:.2f}, Сделок={optimization_result.train_result.total_trades}")
                            logger.info(f"Валидация: Прибыль={optimization_result.val_result.total_profit_pct:.2f}%, PF={optimization_result.val_result.profit_factor:.2f}, Сделок={optimization_result.val_result.total_trades}")
                            if low_trades:
                                logger.info("⚠️ ЦЕЛЬ: УВЕЛИЧИТЬ КОЛИЧЕСТВО СДЕЛОК (сейчас критически мало)")
                            else:
                                logger.info("Пробуем улучшить результаты на валидации...")
                            try:
                                from auto_filter_tuner import AutoFilterTuner, FilterConfig
                                
                                # Проверяем, есть ли фильтры в стратегии
                                try:
                                    best_params = optimization_result.best_params
                                    
                                    # Проверяем, что best_params является словарем
                                    if not isinstance(best_params, dict):
                                        logger.warning(f"[LOCATION: web_app.py:2079] best_params не является словарем: {type(best_params)}, используем пустой словарь")
                                        best_params = {}
                                    
                                    # Извлекаем базовые параметры (без фильтров)
                                    filter_keys = ['use_volatility_filter', 'use_trend_filter', 
                                                  'use_candle_body_filter', 'use_adx_filter', 'adx_threshold']
                                    base_params = {k: v for k, v in best_params.items() if k not in filter_keys}
                                except AttributeError as e:
                                    logger.error(f"[LOCATION: web_app.py:2076-2086] Ошибка при работе с best_params: {e}")
                                    logger.error(f"optimization_result.best_params type: {type(optimization_result.best_params)}")
                                    raise
                                
                                # Всегда пробуем настроить (и фильтры, и параметры)
                                tuner = AutoFilterTuner(
                                    train_candles=optimizer.train_candles,
                                    val_candles=optimizer.val_candles,
                                    initial_balance=optimizer.initial_balance,
                                    commission=optimizer.commission,
                                )
                                
                                tuning_result = tuner.tune_filters(
                                    strategy_class=strategy_class,
                                    base_params=base_params,
                                    base_train_result=optimization_result.train_result,
                                    base_val_result=optimization_result.val_result,
                                    max_combinations=20,
                                    tune_parameters=True,  # Настраивать параметры для всех стратегий
                                )
                                
                                # Если нашли лучшую конфигурацию
                                if tuning_result.improvement_score > 0:
                                    logger.info("=" * 60)
                                    logger.info(f"✅ НАЙДЕНА УЛУЧШЕННАЯ КОНФИГУРАЦИЯ!")
                                    logger.info(f"Улучшение оценки: {tuning_result.improvement_score:.2f}")
                                    logger.info(f"Новая валидация: Прибыль={tuning_result.val_result.total_profit_pct:.2f}%, PF={tuning_result.val_result.profit_factor:.2f}, Сделок={tuning_result.val_result.total_trades}")
                                    logger.info("=" * 60)
                                    
                                    # Обновляем результаты оптимизации с лучшими параметрами/фильтрами
                                    try:
                                        if tuning_result.best_params and isinstance(tuning_result.best_params, dict):
                                            # Если настраивались параметры, используем их
                                            optimization_result.best_params = tuning_result.best_params
                                        else:
                                            # Если настраивались только фильтры, обновляем фильтры
                                            if tuning_result.best_filter_config:
                                                filter_dict = tuning_result.best_filter_config.to_dict()
                                                if isinstance(best_params, dict) and isinstance(filter_dict, dict):
                                                    best_params.update(filter_dict)
                                                    optimization_result.best_params = best_params
                                                else:
                                                    logger.warning(f"[LOCATION: web_app.py:2126] Не удалось обновить best_params: best_params={type(best_params)}, filter_dict={type(filter_dict)}")
                                            else:
                                                logger.warning("[LOCATION: web_app.py:2132] tuning_result.best_filter_config равен None, не обновляем фильтры")
                                    except AttributeError as e:
                                        logger.error(f"[LOCATION: web_app.py:2118-2137] Ошибка при обновлении best_params: {e}")
                                        logger.error(f"tuning_result.best_params type: {type(tuning_result.best_params)}")
                                        logger.error(f"tuning_result.best_filter_config type: {type(tuning_result.best_filter_config)}")
                                        raise
                                    
                                    optimization_result.val_result = tuning_result.val_result
                                    optimization_result.train_result = tuning_result.train_result
                                    
                                    # Пересчитываем фитнес (используем уже созданный optimizer)
                                    fitness, _ = optimizer.calculate_composite_fitness(tuning_result.val_result)
                                    optimization_result.best_fitness = fitness
                                    
                                    # Проверяем снова фильтрацию
                                    passed_filter = optimizer.filter_overfitted(optimization_result)
                                    
                                    if passed_filter:
                                        logger.info("✅ Стратегия прошла фильтрацию после настройки фильтров!")
                                    else:
                                        logger.warning("Стратегия все еще не прошла фильтрацию после настройки фильтров")
                                else:
                                    logger.warning("=" * 60)
                                    logger.warning("⚠️ НЕ УДАЛОСЬ УЛУЧШИТЬ СТРАТЕГИЮ")
                                    logger.warning(f"Улучшение оценки: {tuning_result.improvement_score:.2f}")
                                    logger.warning("Попробуйте:")
                                    logger.warning("1. Упростить стратегию (меньше параметров)")
                                    logger.warning("2. Использовать больше данных для обучения")
                                    logger.warning("3. Ужесточить фильтры переобучения")
                                    logger.warning("=" * 60)
                            except ImportError as import_err:
                                logger.warning(f"Не удалось импортировать auto_filter_tuner: {import_err}. Пропускаем автоматическую настройку.")
                            except Exception as e:
                                logger.error(f"Ошибка при автоматической настройке фильтров: {e}", exc_info=True)
                
                # Сохраняем результат
                os.makedirs('optimization_results', exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                result_file = f"optimization_results/{figi}_advanced_{timestamp}.json"
                save_optimization_result(optimization_result, result_file, include_generations=True)
                
                # Подготавливаем данные для ответа
                # Проверяем, что best_params является словарем
                try:
                    best_params_for_response = optimization_result.best_params
                    if not isinstance(best_params_for_response, dict):
                        logger.warning(f"[LOCATION: web_app.py:2177] optimization_result.best_params не является словарем: {type(best_params_for_response)}, используем пустой словарь")
                        best_params_for_response = {}
                    
                    # Фильтруем параметры - оставляем только те, которые есть в сигнатуре стратегии
                    if strategy_class:
                        import inspect
                        sig = inspect.signature(strategy_class.__init__)
                        strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                        # Оставляем только параметры, которые есть в стратегии
                        filtered_best_params = {}
                        for param_name in strategy_params:
                            # Проверяем прямое совпадение
                            if param_name in best_params_for_response:
                                filtered_best_params[param_name] = best_params_for_response[param_name]
                            # Проверяем совпадение с суффиксом _len
                            elif f"{param_name}_len" in best_params_for_response:
                                filtered_best_params[param_name] = best_params_for_response[f"{param_name}_len"]
                            # Проверяем совпадение без суффикса
                            elif any(k.startswith(param_name) for k in best_params_for_response.keys()):
                                matching_key = next((k for k in best_params_for_response.keys() if k.startswith(param_name)), None)
                                if matching_key:
                                    filtered_best_params[param_name] = best_params_for_response[matching_key]
                        best_params_for_response = filtered_best_params
                except AttributeError as e:
                    logger.error(f"[LOCATION: web_app.py:2176] Ошибка при получении best_params для ответа: {e}")
                    logger.error(f"optimization_result.best_params type: {type(optimization_result.best_params) if hasattr(optimization_result, 'best_params') else 'N/A'}")
                    best_params_for_response = {}
                
                # Логируем для отладки
                logger.info(f"[LOCATION: web_app.py:2222] best_params_for_response после фильтрации: {best_params_for_response}")
                logger.info(f"[LOCATION: web_app.py:2222] Количество параметров: {len(best_params_for_response)}")
                
                response_data = {
                    'success': True,
                    'best_params': best_params_for_response,
                    'best_fitness': float(optimization_result.best_fitness),
                    'train_result': {
                        'total_trades': int(optimization_result.train_result.total_trades),
                        'winning_trades': int(optimization_result.train_result.winning_trades),
                        'total_profit_pct': float(optimization_result.train_result.total_profit_pct),
                        'sharpe_ratio': float(optimization_result.train_result.sharpe_ratio),
                        'max_drawdown_pct': float(optimization_result.train_result.max_drawdown_pct),
                        'profit_factor': float(optimization_result.train_result.profit_factor),
                        'win_rate': float(optimization_result.train_result.win_rate),
                    },
                    'optimization_time': float(optimization_result.optimization_time),
                    'total_generations': optimization_result.total_generations,
                    'total_population_size': optimization_result.total_population_size,
                    'passed_filter': passed_filter,
                    'result_file': result_file,
                    'auto_tuned': auto_tune_filters and not passed_filter and optimization_result.val_result is not None,
                }
                
                if optimization_result.val_result:
                    response_data['val_result'] = {
                        'total_trades': int(optimization_result.val_result.total_trades),
                        'winning_trades': int(optimization_result.val_result.winning_trades),
                        'total_profit_pct': float(optimization_result.val_result.total_profit_pct),
                        'sharpe_ratio': float(optimization_result.val_result.sharpe_ratio),
                        'max_drawdown_pct': float(optimization_result.val_result.max_drawdown_pct),
                        'profit_factor': float(optimization_result.val_result.profit_factor),
                        'win_rate': float(optimization_result.val_result.win_rate),
                    }
                
                # Данные для визуализации поколений
                generations_data = []
                # Проверяем, что generations является списком
                if not isinstance(optimization_result.generations, list):
                    logger.warning(f"optimization_result.generations не является списком: {type(optimization_result.generations)}, используем пустой список")
                    optimization_result.generations = []
                
                for gen in optimization_result.generations:
                    # Проверяем, что best_params является словарем
                    best_params_for_gen = gen.best_params
                    if not isinstance(best_params_for_gen, dict):
                        logger.warning(f"gen.best_params не является словарем для поколения {gen.generation}: {type(best_params_for_gen)}, используем пустой словарь")
                        best_params_for_gen = {}
                    
                    generations_data.append({
                        'generation': gen.generation,
                        'best_fitness': float(gen.best_fitness),
                        'avg_fitness': float(gen.avg_fitness),
                        'best_params': best_params_for_gen,
                        'timestamp': gen.timestamp.isoformat(),
                    })
                response_data['generations'] = generations_data
                
                # Данные для визуализации
                visualization_data = get_generation_visualization_data(optimization_result)
                response_data['visualization'] = convert_to_native_types(visualization_data)
                
                return jsonify(convert_to_native_types(response_data))
    
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        logger.error(f"Error in optimize_strategy_advanced_api: {e}")
        logger.error(f"Traceback:\n{error_traceback}")
        return jsonify({'success': False, 'error': f'{str(e)}. Проверьте логи сервера для деталей.'}), 500

@app.route('/api/strategy/optimization/export/<result_id>', methods=['GET'])
def export_optimization_result_api(result_id):
    """Экспорт результатов оптимизации в CSV/JSON"""
    try:
        # Ищем файл с результатами
        import glob
        result_files = glob.glob(f'optimization_results/{result_id}*.json')
        
        if not result_files:
            return jsonify({'success': False, 'error': 'Результат не найден'}), 404
        
        with open(result_files[0], 'r', encoding='utf-8') as f:
            result = json.load(f)
        
        format = request.args.get('format', 'json')  # 'json' или 'csv'
        
        if format == 'csv':
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Заголовки
            writer.writerow(['Generation', 'Best Fitness', 'Avg Fitness', 'Min Fitness', 'Max Fitness', 'Std Fitness'])
            
            # Данные
            if 'generations' in result:
                for gen in result['generations']:
                    stats = gen.get('population_stats', {})
                    writer.writerow([
                        gen.get('generation', ''),
                        gen.get('best_fitness', ''),
                        gen.get('avg_fitness', ''),
                        stats.get('min', ''),
                        stats.get('max', ''),
                        stats.get('std', ''),
                    ])
            
            response = make_response(output.getvalue())
            response.headers['Content-Type'] = 'text/csv; charset=utf-8'
            response.headers['Content-Disposition'] = f'attachment; filename=optimization_{result_id}.csv'
            return response
        else:
            return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error exporting optimization result: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/strategy/optimization_result/<result_id>')
def get_optimization_result_api(result_id):
    """Получить детальные результаты оптимизации"""
    try:
        result_file = f"optimization_results/{result_id}"
        if not os.path.exists(result_file):
            return jsonify({'success': False, 'error': 'Результат не найден'}), 404
        
        result_data = load_optimization_result(result_file)
        
        # Добавляем данные для визуализации если есть поколения
        if 'generations' in result_data and result_data['generations']:
            # Восстанавливаем структуру OptimizationResult для визуализации
            # (упрощенная версия, так как полное восстановление требует всех данных)
            pass
        
        return jsonify({
            'success': True,
            'result': convert_to_native_types(result_data),
        })
    
    except Exception as e:
        logger.error(f"Error in get_optimization_result_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/diagnose', methods=['POST'])
def diagnose_strategy_api():
    """Диагностика работы стратегии"""
    try:
        data = request.get_json() or {}
        strategy_file = data.get('strategy_file')
        figi = data.get('figi')
        
        if not strategy_file and not figi:
            return jsonify({'success': False, 'error': 'Не указан strategy_file или figi'}), 400
        
        # Загружаем стратегию
        strategy = None
        if strategy_file:
            try:
                from strategy_optimizer import load_optimized_strategy
                loaded_strategy = load_optimized_strategy(f"strategies/{strategy_file}")
                strategy = loaded_strategy.strategy
            except Exception as e:
                logger.error(f"Ошибка загрузки стратегии: {e}", exc_info=True)
                return jsonify({'success': False, 'error': f'Не удалось загрузить стратегию: {str(e)}'}), 400
        
        if not strategy:
            return jsonify({'success': False, 'error': 'Не удалось загрузить стратегию'}), 400
        
        # Загружаем данные
        if not figi:
            # Пытаемся получить FIGI из стратегии
            if hasattr(loaded_strategy, 'figi'):
                figi = loaded_strategy.figi
            else:
                return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
                years = float(data.get('years', 1))  # По умолчанию 1 год для диагностики (поддерживает дробные значения)
        interval_str = data.get('interval', 'day')
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_DAY)
        
        # Получаем свечи
        with get_client() as client:
            from datetime import datetime, timedelta
            from strategies_backtest import Candle as BacktestCandle
            end_date = now()
            start_date = end_date - timedelta(days=years * 365)
            
            logger.info(f"Загрузка данных для диагностики с {start_date} по {end_date} для {figi}")
            
            # Загружаем свечи порциями (API может ограничивать)
            # Лимиты API на один запрос: hour = 7 дней, day = 365 дней
            chunk_days = 7 if candle_interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
            all_candles = []
            current_from = start_date
            
            while current_from < end_date:
                current_to = min(current_from + timedelta(days=chunk_days), end_date)
                
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=current_from,
                        to=current_to,
                        interval=candle_interval
                    )
                    
                    if candles_response.candles:
                        all_candles.extend(candles_response.candles)
                except Exception as e:
                    error_str = str(e)
                    # Обработка ошибки 30014 - превышен максимальный период для интервала
                    if '30014' in error_str or 'maximum request period' in error_str.lower():
                        # Определяем максимальный период для интервала
                        max_days_map = {
                            CandleInterval.CANDLE_INTERVAL_1_MIN: 1,
                            CandleInterval.CANDLE_INTERVAL_5_MIN: 7,
                            CandleInterval.CANDLE_INTERVAL_15_MIN: 30,
                            CandleInterval.CANDLE_INTERVAL_HOUR: 7,  # API ограничивает 7 дней на запрос
                            CandleInterval.CANDLE_INTERVAL_DAY: 365 * 5,
                        }
                        max_days = max_days_map.get(candle_interval, 365)
                        interval_name = interval_str
                        
                        logger.error(f"Ошибка 30014: превышен максимальный период для интервала {interval_name}")
                        return jsonify({
                            'success': False,
                            'error': f'Превышен максимальный период запроса для интервала "{interval_name}". Максимальный период: {max_days} дней. Уменьшите период запроса или используйте интервал "День" для больших периодов.',
                            'error_code': '30014',
                            'max_days': max_days,
                            'interval': interval_name,
                            'suggestion': f'Попробуйте уменьшить период до {max_days} дней или используйте интервал "День"'
                        }), 400
                    else:
                        # Другие ошибки
                        logger.error(f"Ошибка при загрузке свечей для диагностики: {e}")
                        raise
                
                current_from = current_to
            
            # Конвертируем в формат для бэктестинга
            candles = []
            for candle in all_candles:
                candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
        
        if not candles or len(candles) < 50:
            return jsonify({'success': False, 'error': f'Недостаточно данных: {len(candles) if candles else 0} свечей'}), 400
        
        # Запускаем диагностику
        from strategy_diagnostics import diagnose_strategy
        import logging
        logging.basicConfig(level=logging.INFO)
        
        # Перенаправляем вывод в строку
        import io
        import sys
        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.INFO)
        logger_diag = logging.getLogger('strategy_diagnostics')
        logger_diag.addHandler(handler)
        logger_diag.setLevel(logging.INFO)
        
        diagnostics = diagnose_strategy(strategy, candles, verbose=False)
        
        # Получаем логи
        log_output = log_capture.getvalue()
        
        return jsonify({
            'success': True,
            'diagnostics': diagnostics,
            'log': log_output,
        })
    
    except Exception as e:
        logger.error(f"Error in diagnose_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/optimization_visualization/<result_id>')
def get_optimization_visualization_api(result_id):
    """Получить данные для визуализации результатов оптимизации"""
    try:
        result_file = f"optimization_results/{result_id}"
        if not os.path.exists(result_file):
            return jsonify({'success': False, 'error': 'Результат не найден'}), 404
        
        # Загружаем результат и создаем визуализацию
        # Для полной визуализации нужен полный OptimizationResult объект
        # Здесь возвращаем упрощенные данные из JSON
        result_data = load_optimization_result(result_file)
        
        # Проверяем, что result_data не None и является словарем
        if result_data is None:
            return jsonify({'success': False, 'error': 'Не удалось загрузить данные результата'}), 500
        
        if not isinstance(result_data, dict):
            logger.warning(f"result_data не является словарем: {type(result_data)}")
            return jsonify({'success': False, 'error': 'Неверный формат данных результата'}), 500
        
        if 'generations' not in result_data:
            return jsonify({'success': False, 'error': 'Нет данных о поколениях'}), 400
        
        # Формируем данные для визуализации из JSON
        generations = result_data.get('generations', [])
        if not isinstance(generations, list):
            return jsonify({'success': False, 'error': 'Неверный формат данных о поколениях'}), 500
        
        # Безопасно извлекаем данные из поколений
        gen_numbers = []
        best_fitness = []
        avg_fitness = []
        for g in generations:
            if isinstance(g, dict):
                gen_numbers.append(g.get('generation', 0))
                best_fitness.append(g.get('best_fitness', 0.0))
                avg_fitness.append(g.get('avg_fitness', 0.0))
        
        visualization = {
            'evolution': {
                'generations': gen_numbers,
                'best_fitness': best_fitness,
                'avg_fitness': avg_fitness,
            },
            'best_params': result_data.get('best_params', {}),
            'final_metrics': {
                'train': result_data.get('train_result', {}) if isinstance(result_data.get('train_result'), dict) else {},
                'val': result_data.get('val_result', {}) if isinstance(result_data.get('val_result'), dict) else {},
            },
        }
        
        return jsonify({
            'success': True,
            'visualization': convert_to_native_types(visualization),
        })
    
    except Exception as e:
        logger.error(f"Error in get_optimization_visualization_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/analyze', methods=['POST'])
def analyze_strategy_api():
    """Анализ стратегии и предложение улучшений"""
    try:
        if StrategyImprover is None:
            return jsonify({'success': False, 'error': 'Модуль улучшения стратегий не доступен'}), 500
        
        data = request.get_json() or {}
        figi = data.get('figi')
        days = int(data.get('days', 30))
        interval_str = data.get('interval', 'hour')
        
        # Параметры стратегии
        strategy_params = data.get('strategy_params', {})
        initial_balance = float(data.get('initial_balance', 100000.0))
        commission = float(data.get('commission', 0.05))
        
        if not figi:
            return jsonify({'success': False, 'error': 'Не указан FIGI'}), 400
        
        interval_map = {
            'minute': CandleInterval.CANDLE_INTERVAL_1_MIN,
            '5minute': CandleInterval.CANDLE_INTERVAL_5_MIN,
            '15minute': CandleInterval.CANDLE_INTERVAL_15_MIN,
            'hour': CandleInterval.CANDLE_INTERVAL_HOUR,
            'day': CandleInterval.CANDLE_INTERVAL_DAY,
        }
        candle_interval = interval_map.get(interval_str, CandleInterval.CANDLE_INTERVAL_HOUR)
        
        with get_client() as client:
            # Загружаем данные
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=from_date,
                to=to_date,
                interval=candle_interval
            )
            
            if not candles_response.candles:
                return jsonify({'success': False, 'error': 'Нет данных для анализа'}), 404
            
            backtest_candles = []
            for candle in candles_response.candles:
                backtest_candles.append(BacktestCandle(
                    time=candle.time,
                    open=float(quotation_to_decimal(candle.open)),
                    high=float(quotation_to_decimal(candle.high)),
                    low=float(quotation_to_decimal(candle.low)),
                    close=float(quotation_to_decimal(candle.close)),
                    volume=candle.volume,
                ))
            
            # Создаем стратегию
            # KAMAStrategy больше не поддерживается
            return jsonify({
                'success': False,
                'error': 'KAMAStrategy больше не поддерживается. Эта стратегия показала плохие результаты и приносит финансовые убытки. Используйте создание стратегии через код.'
            }), 400
            
            # Анализируем стратегию
            improver = StrategyImprover(
                candles=backtest_candles,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            analysis = improver.analyze_strategy(strategy)
            suggestions = improver.suggest_improvements(strategy, max_suggestions=5)
            best_improvement = improver.get_best_improvement(strategy)
            
            # Форматируем предложения
            suggestions_data = []
            for sug in suggestions:
                sug_data = {
                    'description': sug.description,
                    'changes': sug.changes,
                    'expected_improvement': sug.expected_improvement,
                    'confidence': float(sug.confidence),
                }
                if sug.test_result:
                    sug_data['test_result'] = {
                        'total_trades': int(sug.test_result.total_trades),
                        'total_profit_pct': float(sug.test_result.total_profit_pct),
                        'profit_factor': float(sug.test_result.profit_factor),
                        'sharpe_ratio': float(sug.test_result.sharpe_ratio),
                        'win_rate': float(sug.test_result.win_rate),
                        'max_drawdown_pct': float(sug.test_result.max_drawdown_pct),
                    }
                suggestions_data.append(sug_data)
            
            best_improvement_data = None
            if best_improvement:
                best_improvement_data = {
                    'description': best_improvement.description,
                    'changes': best_improvement.changes,
                    'expected_improvement': best_improvement.expected_improvement,
                    'confidence': float(best_improvement.confidence),
                }
                if best_improvement.test_result:
                    best_improvement_data['test_result'] = {
                        'total_trades': int(best_improvement.test_result.total_trades),
                        'total_profit_pct': float(best_improvement.test_result.total_profit_pct),
                        'profit_factor': float(best_improvement.test_result.profit_factor),
                        'sharpe_ratio': float(best_improvement.test_result.sharpe_ratio),
                        'win_rate': float(best_improvement.test_result.win_rate),
                        'max_drawdown_pct': float(best_improvement.test_result.max_drawdown_pct),
                    }
            
            return jsonify({
                'success': True,
                'analysis': {
                    'current_result': {
                        'total_trades': int(analysis['current_result'].total_trades),
                        'total_profit_pct': float(analysis['current_result'].total_profit_pct),
                        'profit_factor': float(analysis['current_result'].profit_factor),
                        'sharpe_ratio': float(analysis['current_result'].sharpe_ratio),
                        'win_rate': float(analysis['current_result'].win_rate),
                        'max_drawdown_pct': float(analysis['current_result'].max_drawdown_pct),
                    },
                    'problems': analysis['problems'],
                    'strengths': analysis['strengths'],
                },
                'suggestions': suggestions_data,
                'best_improvement': best_improvement_data,
            })
    
    except Exception as e:
        logger.error(f"Error in analyze_strategy_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/best', methods=['GET'])
def get_best_strategies_api():
    """Получить список лучших стратегий (эталонов)"""
    try:
        if BestStrategyFinder is None:
            return jsonify({'success': False, 'error': 'Модуль поиска лучших стратегий не доступен'}), 500
        
        finder = BestStrategyFinder()
        
        # Параметры фильтрации
        min_trades = int(request.args.get('min_trades', 20))
        min_sharpe = float(request.args.get('min_sharpe', 1.0))
        min_profit_pct = float(request.args.get('min_profit_pct', 0.0))
        max_drawdown_pct = float(request.args.get('max_drawdown_pct', -30.0))
        limit = int(request.args.get('limit', 10))
        sort_by = request.args.get('sort_by', 'fitness_score')
        
        best_strategies = finder.find_best_strategies(
            min_trades=min_trades,
            min_sharpe=min_sharpe,
            min_profit_pct=min_profit_pct,
            max_drawdown_pct=max_drawdown_pct,
            limit=limit,
            sort_by=sort_by,
        )
        
        return jsonify({
            'success': True,
            'strategies': convert_to_native_types(best_strategies),
            'count': len(best_strategies),
        })
    
    except Exception as e:
        logger.error(f"Error in get_best_strategies_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/best_benchmark/<figi>', methods=['GET'])
def get_best_strategy_for_figi_api(figi):
    """Получить лучшую стратегию для конкретного инструмента (как эталон) - используется BestStrategyFinder"""
    try:
        if BestStrategyFinder is None:
            return jsonify({'success': False, 'error': 'Модуль поиска лучших стратегий не доступен'}), 500
        
        finder = BestStrategyFinder()
        best_strategy = finder.get_best_strategy(figi=figi)
        
        if not best_strategy:
            return jsonify({
                'success': False,
                'error': f'Не найдена лучшая стратегия для {figi}'
            }), 404
        
        # Получаем метрики
        reference = finder.get_strategy_as_reference(
            f"strategies/{figi}_optimized.json"
        )
        
        if reference:
            return jsonify({
                'success': True,
                'strategy': {
                    'figi': reference['figi'],
                    'name': reference['name'],
                    'params': convert_to_native_types(asdict(reference['params'])),
                    'metrics': convert_to_native_types(reference['metrics']),
                }
            })
        else:
            return jsonify({
                'success': True,
                'strategy': {
                    'figi': best_strategy.figi,
                    'params': convert_to_native_types(asdict(best_strategy.optimized_params)),
                }
            })
    
    except Exception as e:
        logger.error(f"Error in get_best_strategy_for_figi_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/strategy/compare', methods=['POST'])
def compare_strategy_with_best_api():
    """Сравнить новую стратегию с лучшими эталонами"""
    try:
        if BestStrategyFinder is None:
            return jsonify({'success': False, 'error': 'Модуль поиска лучших стратегий не доступен'}), 500
        
        data = request.get_json() or {}
        new_metrics = {
            'fitness_score': float(data.get('fitness_score', 0.0)),
            'sharpe_ratio': float(data.get('sharpe_ratio', 0.0)),
            'total_profit_pct': float(data.get('total_profit_pct', 0.0)),
            'win_rate': float(data.get('win_rate', 0.0)),
        }
        
        finder = BestStrategyFinder()
        comparison = finder.compare_with_best(new_metrics)
        
        return jsonify({
            'success': True,
            'comparison': convert_to_native_types(comparison),
        })
    
    except Exception as e:
        logger.error(f"Error in compare_strategy_with_best_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/calendar/update', methods=['POST'])
def update_moex_calendar_api():
    """Обновить календарь MOEX"""
    try:
        from examples.strategies.breakout_strategy import update_moex_calendar
        result = update_moex_calendar()
        if result['success']:
            return jsonify({
                'success': True,
                'message': result['message'],
                'days_count': result['days_count']
            })
        else:
            return jsonify({
                'success': False,
                'error': result['error'] or result['message']
            }), 500
    except Exception as e:
        logger.error(f"Error in update_moex_calendar_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/calendar/info', methods=['GET'])
def get_moex_calendar_info_api():
    """Получить информацию о календаре MOEX"""
    try:
        from examples.strategies.breakout_strategy import get_moex_calendar_info
        info = get_moex_calendar_info()
        return jsonify({
            'success': True,
            'calendar_info': info
        })
    except Exception as e:
        logger.error(f"Error in get_moex_calendar_info_api: {e}", exc_info=True)
        # Возвращаем информацию о том, что календаря нет, но не как ошибку
        return jsonify({
            'success': True,
            'calendar_info': {
                'exists': False,
                'file_path': 'calendars/moex_trading_days.json',
                'days_count': 0,
                'updated_at': None,
                'age_days': None,
                'needs_update': True,
                'error': str(e)
            }
        })

@app.route('/api/strategy/detail/<figi>')
def strategy_detail_api(figi):
    """Получить детальную информацию о стратегии"""
    try:
        strategy_file = f"strategies/{figi}_optimized.json"
        
        if not os.path.exists(strategy_file):
            return jsonify({'success': False, 'error': 'Стратегия не найдена'}), 404
        
        strategy = load_optimized_strategy(strategy_file)
        
        # Читаем файл для получения полного JSON
        with open(strategy_file, 'r', encoding='utf-8') as f:
            strategy_json = json.load(f)
        
        result = {
            'success': True,
            'strategy': convert_to_native_types(strategy_json),
            'params': convert_to_native_types(asdict(strategy.optimized_params)),
            'figi': strategy.figi,
            'last_retrain_date': strategy.last_retrain_date.isoformat(),
            'should_retrain': strategy.should_retrain(),
        }
        
        # Добавляем PineScript код если есть
        if hasattr(strategy, 'pinescript_code') and strategy.pinescript_code:
            result['pinescript_code'] = strategy.pinescript_code
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in strategy_detail_api: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

def graceful_shutdown(signum=None, frame=None):
    """Корректное завершение работы приложения"""
    print("\n" + "=" * 60)
    print("🛑 Получен сигнал завершения...")
    print("⏳ Завершаем работу корректно...")
    
    # Логируем завершение
    logger.info("Приложение завершает работу...")
    
    # Здесь можно добавить закрытие активных соединений, сохранение данных и т.д.
    # Например, если есть активные подключения к БД или API клиенты
    
    print("✅ Приложение корректно завершено")
    print("=" * 60)
    sys.exit(0)

if __name__ == '__main__':
    import platform
    
    # Проверяем наличие токена
    if not os.environ.get("INVEST_TOKEN"):
        print("❌ Ошибка: переменная окружения INVEST_TOKEN не установлена")
        if platform.system() == 'Windows':
            print("Установите токен командой:")
            print("  set INVEST_TOKEN=ваш_sandbox_токен")
            print("\nИли через настройки системы:")
            print("  Панель управления → Система → Переменные среды")
        else:
            print("Установите токен командой:")
            print("  export INVEST_TOKEN='ваш_sandbox_токен'")
        sys.exit(1)
    
    # Регистрируем обработчики сигналов для корректного завершения
    # Windows поддерживает только SIGINT (Ctrl+C)
    if platform.system() == 'Windows':
        signal.signal(signal.SIGINT, graceful_shutdown)
    else:
        # Linux/Mac поддерживают SIGTERM и SIGINT
        signal.signal(signal.SIGINT, graceful_shutdown)
        signal.signal(signal.SIGTERM, graceful_shutdown)
    
    # Регистрируем функцию завершения при выходе
    atexit.register(graceful_shutdown)
    
    print("🚀 Запуск веб-сервера...")
    print("📊 Откройте в браузере: http://localhost:8080")
    print("Для остановки нажмите Ctrl+C")
    print()
    
    try:
        app.run(debug=True, host='0.0.0.0', port=8080)
    except KeyboardInterrupt:
        graceful_shutdown()
    except Exception as e:
        logger.error(f"Ошибка при запуске сервера: {e}", exc_info=True)
        print(f"❌ Ошибка: {e}")
        sys.exit(1)

