#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль для A/B тестирования фильтров стратегий
Позволяет отключать фильтры по одному и сравнивать результаты
"""
import json
import os
import copy
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from strategies_backtest import backtest_strategy, Candle, BacktestResult
from typing import List
from strategy_optimizer import load_optimized_strategy, AdaptiveStrategy
import logging

logger = logging.getLogger(__name__)

# Метрики, по которым сравниваем
KEY_METRICS = ["profit", "sharpe", "winrate", "max_drawdown", "trades"]

# Фильтры, которые будем тестировать
FILTERS = {
    "trend_filter": True,
    "body_atr_filter": True,
    "atr_phase_filter": True
}


@dataclass
class ABTestResult:
    """Результат A/B теста"""
    filter_name: str
    base_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    deltas: Dict[str, float]
    improvement: bool  # Улучшилась ли стратегия после отключения фильтра


def simulate_strategy(base_strategy: AdaptiveStrategy, filter_to_disable: str):
    """
    Отключает один фильтр и возвращает модифицированную стратегию
    
    Args:
        base_strategy: базовая стратегия
        filter_to_disable: название фильтра для отключения
    
    Returns:
        Модифицированная стратегия (объект стратегии, не AdaptiveStrategy)
    """
    # Получаем базовую стратегию
    base_strategy_obj = base_strategy.strategy
    
    # Создаем новую стратегию с теми же параметрами
    from examples.strategies.breakout_strategy import BreakoutStrategy
    
    # Копируем параметры из базовой стратегии
    params = {
        'ema_fast_len': base_strategy_obj.ema_fast_len,
        'ema_slow_len': base_strategy_obj.ema_slow_len,
        'range_len': base_strategy_obj.range_len,
        'atr_len': base_strategy_obj.atr_len,
        'sl_atr': base_strategy_obj.sl_atr,
        'tp_r': base_strategy_obj.tp_r,
        'body_atr_threshold': base_strategy_obj.body_atr_threshold,
        'atr_phase_len': base_strategy_obj.atr_phase_len,
        'atr_phase_mult': base_strategy_obj.atr_phase_mult,
        'bias': base_strategy_obj.bias,
    }
    
    # Создаем новую стратегию
    test_strategy = BreakoutStrategy(**params)
    
    # Устанавливаем флаги фильтров (если стратегия поддерживает их)
    # Для BreakoutStrategy фильтры встроены в логику, поэтому мы не можем их отключить напрямую
    # Вместо этого, мы можем модифицировать параметры, чтобы "обойти" фильтры
    # Например, для trend_filter можно установить bias=0.99 (очень мягкий фильтр)
    # Для body_atr_filter можно установить body_atr_threshold=0.0 (отключить)
    # Для atr_phase_filter можно установить atr_phase_mult=0.0 (отключить)
    
    if filter_to_disable == 'trend_filter':
        # Отключаем трендовый фильтр, устанавливая очень мягкий bias
        test_strategy.bias = 0.99  # Почти всегда проходит
    elif filter_to_disable == 'body_atr_filter':
        # Отключаем body_atr фильтр, устанавливая threshold=0
        test_strategy.body_atr_threshold = 0.0
    elif filter_to_disable == 'atr_phase_filter':
        # Отключаем atr_phase фильтр, устанавливая mult=0
        test_strategy.atr_phase_mult = 0.0
    
    return test_strategy


def extract_metrics(result: BacktestResult, prefix: str = "") -> Dict[str, float]:
    """
    Извлекает метрики из результата бэктеста
    
    Args:
        result: результат бэктеста
        prefix: префикс для ключей (не используется, для совместимости)
    
    Returns:
        Словарь с метриками
    """
    return {
        "profit": result.total_profit_pct,
        "sharpe": result.sharpe_ratio,
        "winrate": result.win_rate,
        "max_drawdown": result.max_drawdown_pct,
        "trades": result.total_trades,
    }


def compare_metrics(base: Dict[str, float], test: Dict[str, float]) -> Dict[str, float]:
    """
    Сравнивает две стратегии по ключевым метрикам
    
    Args:
        base: метрики базовой стратегии
        test: метрики тестовой стратегии
    
    Returns:
        Словарь с разностями (test - base)
    """
    result = {}
    for k in KEY_METRICS:
        base_val = base.get(k)
        test_val = test.get(k)
        if base_val is not None and test_val is not None:
            delta = test_val - base_val
            result[k] = delta
    return result


def run_ab_test_on_candles(
    base_strategy: AdaptiveStrategy,
    candles: List[Candle],
    filter_to_disable: str,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
) -> ABTestResult:
    """
    Запускает A/B тест на свечах
    
    Args:
        base_strategy: базовая стратегия
        candles: список свечей для тестирования
        filter_to_disable: название фильтра для отключения
        initial_balance: начальный баланс
        commission: комиссия
    
    Returns:
        Результат A/B теста
    """
    # Тестируем базовую стратегию
    base_result = backtest_strategy(
        candles=candles,
        strategy=base_strategy.strategy,
        initial_balance=initial_balance,
        commission=commission,
    )
    base_metrics = extract_metrics(base_result)
    
    # Создаем модифицированную стратегию с отключенным фильтром
    try:
        test_strategy_obj = simulate_strategy(base_strategy, filter_to_disable)
        
        # Тестируем модифицированную стратегию
        test_result = backtest_strategy(
            candles=candles,
            strategy=test_strategy_obj,
            initial_balance=initial_balance,
            commission=commission,
        )
        test_metrics = extract_metrics(test_result)
        
        # Сравниваем метрики
        deltas = compare_metrics(base_metrics, test_metrics)
        
        # Определяем, улучшилась ли стратегия
        # Улучшение = больше прибыли, больше сделок, лучше winrate
        improvement = (
            deltas.get("profit", 0) > 0 and
            deltas.get("trades", 0) >= 0 and
            deltas.get("winrate", 0) >= -5  # Допускаем небольшое снижение winrate
        )
        
        return ABTestResult(
            filter_name=filter_to_disable,
            base_metrics=base_metrics,
            test_metrics=test_metrics,
            deltas=deltas,
            improvement=improvement,
        )
    except Exception as e:
        logger.error(f"Ошибка при A/B тестировании фильтра {filter_to_disable}: {e}")
        return ABTestResult(
            filter_name=filter_to_disable,
            base_metrics=base_metrics,
            test_metrics={},
            deltas={},
            improvement=False,
        )


def run_ab_tests_from_file(
    strategy_path: str,
    candles: Optional[List[Candle]] = None,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
) -> List[ABTestResult]:
    """
    Запускает A/B тесты для стратегии из файла
    
    Args:
        strategy_path: путь к файлу стратегии
        candles: список свечей для тестирования (если None, используется валидационная выборка)
        initial_balance: начальный баланс
        commission: комиссия
    
    Returns:
        Список результатов A/B тестов
    """
    # Загружаем стратегию
    try:
        base_strategy = load_optimized_strategy(strategy_path)
    except Exception as e:
        logger.error(f"Ошибка при загрузке стратегии {strategy_path}: {e}")
        return []
    
    # Если свечи не предоставлены, используем валидационную выборку из стратегии
    if candles is None:
        # Для A/B тестов нужны свечи, но их нет в сохраненной стратегии
        # Возвращаем пустой список с предупреждением
        logger.warning("Свечи не предоставлены для A/B тестирования")
        return []
    
    results = []
    
    # Тестируем каждый фильтр
    for filter_name in FILTERS.keys():
        try:
            result = run_ab_test_on_candles(
                base_strategy=base_strategy,
                candles=candles,
                filter_to_disable=filter_name,
                initial_balance=initial_balance,
                commission=commission,
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Ошибка при тестировании фильтра {filter_name}: {e}")
            continue
    
    return results


def format_ab_test_results(results: List[ABTestResult]) -> str:
    """
    Форматирует результаты A/B тестов для вывода
    
    Args:
        results: список результатов A/B тестов
    
    Returns:
        Отформатированная строка
    """
    output = []
    
    if not results:
        return "Нет результатов A/B тестирования"
    
    # Базовая стратегия
    base_result = results[0]
    output.append(f"\n📊 Базовая стратегия:")
    output.append(f"Метрики: {base_result.base_metrics}")
    
    # Результаты тестов
    for result in results:
        output.append(f"\n🧪 A/B‑тест: отключён фильтр `{result.filter_name}`")
        output.append(f"Улучшение: {'✅ Да' if result.improvement else '❌ Нет'}")
        
        for k in KEY_METRICS:
            base_val = result.base_metrics.get(k, 0)
            test_val = result.test_metrics.get(k, 0)
            delta = result.deltas.get(k, 0)
            
            if k == "profit":
                output.append(f"  {k.capitalize():<15}: {test_val:.2f}% ({'+' if delta >= 0 else ''}{delta:.2f}%)")
            elif k == "sharpe":
                output.append(f"  {k.capitalize():<15}: {test_val:.2f} ({'+' if delta >= 0 else ''}{delta:.2f})")
            elif k == "winrate":
                output.append(f"  {k.capitalize():<15}: {test_val:.1f}% ({'+' if delta >= 0 else ''}{delta:.1f}%)")
            elif k == "max_drawdown":
                output.append(f"  {k.capitalize():<15}: {test_val:.2f}% ({'+' if delta >= 0 else ''}{delta:.2f}%)")
            elif k == "trades":
                output.append(f"  {k.capitalize():<15}: {int(test_val)} ({'+' if delta >= 0 else ''}{int(delta)})")
    
    return "\n".join(output)


if __name__ == "__main__":
    # Пример использования
    strategy_path = "strategies/BBG004730N88_optimized_20260105_173547.json"
    
    if os.path.exists(strategy_path):
        # Для примера нужны свечи, но их нет в файле
        # В реальном использовании свечи должны быть предоставлены
        print(f"Загружена стратегия: {strategy_path}")
        print("Для A/B тестирования нужны свечи. Используйте run_ab_tests_from_file с параметром candles.")
    else:
        print(f"Файл стратегии не найден: {strategy_path}")

