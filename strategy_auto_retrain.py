#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль для автоматического переобучения стратегии с ослабленными фильтрами
на основе результатов A/B тестирования
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from strategy_ab_tester import ABTestResult, run_ab_test_on_candles
from strategy_optimizer import StrategyOptimizer, AdaptiveStrategy, OptimizedParams
from strategies_backtest import Candle, backtest_strategy
import logging

logger = logging.getLogger(__name__)


@dataclass
class FilterRecommendation:
    """Рекомендация по фильтру на основе A/B теста"""
    filter_name: str
    should_disable: bool  # Полностью отключить
    should_weaken: bool  # Ослабить
    improvement_score: float  # Насколько лучше при отключении
    current_profit: float  # Текущая прибыль
    test_profit: float  # Прибыль при отключении фильтра


def analyze_ab_test_results(ab_results: List[ABTestResult], base_profit: float, min_profit_threshold: float = 1.0) -> List[FilterRecommendation]:
    """
    Анализирует результаты A/B тестирования и определяет, какие фильтры нужно ослабить
    
    Args:
        ab_results: результаты A/B тестов
        base_profit: базовая прибыль (со всеми фильтрами)
        min_profit_threshold: минимальный порог прибыли для положительного результата
    
    Returns:
        Список рекомендаций по фильтрам
    """
    recommendations = []
    
    for result in ab_results:
        base_profit_val = result.base_metrics.get("profit", 0.0)
        test_profit_val = result.test_metrics.get("profit", 0.0)
        profit_delta = result.deltas.get("profit", 0.0)
        
        # Определяем, нужно ли ослабить фильтр
        should_disable = False
        should_weaken = False
        improvement_score = 0.0
        
        # Если базовая прибыль отрицательная или очень низкая
        if base_profit_val < min_profit_threshold:
            # Если отключение фильтра улучшает результат
            if test_profit_val > base_profit_val:
                improvement_score = test_profit_val - base_profit_val
                
                # Если улучшение значительное (> 5%) - отключаем полностью
                if improvement_score > 5.0 and test_profit_val > min_profit_threshold:
                    should_disable = True
                # Если улучшение умеренное (2-5%) - ослабляем
                elif improvement_score > 2.0:
                    should_weaken = True
        
        recommendations.append(FilterRecommendation(
            filter_name=result.filter_name,
            should_disable=should_disable,
            should_weaken=should_weaken,
            improvement_score=improvement_score,
            current_profit=base_profit_val,
            test_profit=test_profit_val,
        ))
    
    return recommendations


def create_weakened_strategy_params(
    base_strategy: AdaptiveStrategy,
    recommendations: List[FilterRecommendation]
) -> Dict[str, Any]:
    """
    Создает параметры стратегии с ослабленными фильтрами
    Использует ТОЛЬКО параметры из загруженной стратегии, не добавляет параметры из встроенной BreakoutStrategy
    
    Args:
        base_strategy: базовая стратегия
        recommendations: рекомендации по фильтрам
    
    Returns:
        Словарь с модифицированными параметрами (только те, что есть в базовой стратегии)
    """
    # Получаем параметры из загруженной стратегии
    base_params = base_strategy.strategy
    
    # Проверяем, что стратегия имеет нужные параметры
    # Используем только те параметры, которые реально есть в загруженной стратегии
    params = {}
    
    # Копируем только те параметры, которые есть в базовой стратегии
    # Не используем дефолтные значения из встроенной BreakoutStrategy!
    if hasattr(base_params, 'ema_fast_len'):
        params['ema_fast_len'] = base_params.ema_fast_len
    if hasattr(base_params, 'ema_slow_len'):
        params['ema_slow_len'] = base_params.ema_slow_len
    if hasattr(base_params, 'range_len'):
        params['range_len'] = base_params.range_len
    if hasattr(base_params, 'atr_len'):
        params['atr_len'] = base_params.atr_len
    if hasattr(base_params, 'sl_atr'):
        params['sl_atr'] = base_params.sl_atr
    if hasattr(base_params, 'tp_r'):
        params['tp_r'] = base_params.tp_r
    if hasattr(base_params, 'body_atr_threshold'):
        params['body_atr_threshold'] = base_params.body_atr_threshold
    if hasattr(base_params, 'atr_phase_len'):
        params['atr_phase_len'] = base_params.atr_phase_len
    if hasattr(base_params, 'atr_phase_mult'):
        params['atr_phase_mult'] = base_params.atr_phase_mult
    if hasattr(base_params, 'bias'):
        params['bias'] = base_params.bias
    
    # Применяем рекомендации
    # ВАЖНО: изменяем только те параметры, которые реально есть в стратегии!
    for rec in recommendations:
        if rec.should_disable:
            # Полностью отключаем фильтр (только если параметр есть в стратегии)
            if rec.filter_name == 'trend_filter' and 'bias' in params:
                params['bias'] = 0.99  # Очень мягкий фильтр
            elif rec.filter_name == 'body_atr_filter' and 'body_atr_threshold' in params:
                params['body_atr_threshold'] = 0.0  # Отключаем
            elif rec.filter_name == 'atr_phase_filter' and 'atr_phase_mult' in params:
                params['atr_phase_mult'] = 0.0  # Отключаем
        
        elif rec.should_weaken:
            # Ослабляем фильтр (только если параметр есть в стратегии)
            if rec.filter_name == 'trend_filter' and 'bias' in params:
                # Ослабляем bias (делаем более мягким)
                params['bias'] = min(0.999, params['bias'] - 0.001)
            elif rec.filter_name == 'body_atr_filter' and 'body_atr_threshold' in params:
                # Снижаем порог body_atr
                params['body_atr_threshold'] = max(0.0, params['body_atr_threshold'] * 0.5)
            elif rec.filter_name == 'atr_phase_filter' and 'atr_phase_mult' in params:
                # Снижаем порог atr_phase
                params['atr_phase_mult'] = max(0.0, params['atr_phase_mult'] * 0.7)
    
    return params


def auto_retrain_with_weakened_filters(
    base_strategy: AdaptiveStrategy,
    candles: List[Candle],
    ab_results: List[ABTestResult],
    optimizer: StrategyOptimizer,
    min_profit_threshold: float = 1.0,
    max_iterations: int = 3,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
) -> Tuple[Optional[AdaptiveStrategy], List[str]]:
    """
    Автоматически переобучает стратегию с ослабленными фильтрами до получения положительного результата
    
    Args:
        base_strategy: базовая стратегия
        candles: свечи для тестирования
        ab_results: результаты A/B тестирования
        optimizer: оптимизатор стратегий
        min_profit_threshold: минимальный порог прибыли
        max_iterations: максимальное количество итераций переобучения
        initial_balance: начальный баланс
        commission: комиссия
    
    Returns:
        Tuple[оптимальная стратегия, список сообщений о процессе]
    """
    messages = []
    current_strategy = base_strategy
    base_profit = ab_results[0].base_metrics.get("profit", 0.0) if ab_results else 0.0
    
    messages.append(f"Начальная прибыль: {base_profit:.2f}%")
    
    # Если базовая прибыль уже положительная - возвращаем исходную стратегию
    if base_profit >= min_profit_threshold:
        messages.append("Базовая стратегия уже показывает положительный результат. Переобучение не требуется.")
        return current_strategy, messages
    
    # Анализируем результаты A/B тестов
    recommendations = analyze_ab_test_results(ab_results, base_profit, min_profit_threshold)
    
    # Определяем, какие фильтры нужно ослабить
    filters_to_weaken = [r for r in recommendations if r.should_disable or r.should_weaken]
    
    if not filters_to_weaken:
        messages.append("Нет фильтров для ослабления. Базовая стратегия остается без изменений.")
        return current_strategy, messages
    
    messages.append(f"Найдено фильтров для ослабления: {len(filters_to_weaken)}")
    for rec in filters_to_weaken:
        action = "отключить" if rec.should_disable else "ослабить"
        messages.append(f"  - {rec.filter_name}: {action} (улучшение: +{rec.improvement_score:.2f}%)")
    
    # Создаем параметры с ослабленными фильтрами
    # ВАЖНО: используем только те параметры, которые есть в загруженной стратегии!
    weakened_params = create_weakened_strategy_params(current_strategy, recommendations)
    
    # Проверяем, что есть хотя бы минимальный набор параметров
    if not weakened_params:
        messages.append("⚠️ В загруженной стратегии нет параметров для переобучения. Переобучение невозможно.")
        return None, messages
    
    messages.append("Созданы параметры с ослабленными фильтрами (только из загруженной стратегии):")
    for key, value in weakened_params.items():
        if key in ['bias', 'body_atr_threshold', 'atr_phase_mult']:
            messages.append(f"  - {key}: {value}")
    
    # Тестируем стратегию с ослабленными фильтрами
    # Используем тот же класс стратегии, что и в базовой стратегии
    # НЕ используем встроенную BreakoutStrategy, если базовая стратегия другого типа!
    strategy_class = current_strategy.strategy_class if hasattr(current_strategy, 'strategy_class') and current_strategy.strategy_class else None
    
    if strategy_class is None:
        # Если класс стратегии не определен, пытаемся определить по типу объекта
        from examples.strategies.breakout_strategy import BreakoutStrategy
        if current_strategy.strategy and isinstance(current_strategy.strategy, BreakoutStrategy):
            strategy_class = BreakoutStrategy
        else:
            messages.append("⚠️ Не удалось определить класс стратегии. Переобучение невозможно.")
            return None, messages
    
    # Создаем стратегию только с теми параметрами, которые есть в weakened_params
    # НЕ добавляем дефолтные значения из BreakoutStrategy!
    try:
        test_strategy = strategy_class(**weakened_params)
    except (TypeError, ValueError) as e:
        # Если не все обязательные параметры присутствуют, это означает, что стратегия не поддерживает эти параметры
        messages.append(f"⚠️ Ошибка создания стратегии: {e}")
        messages.append("⚠️ Загруженная стратегия не поддерживает все необходимые параметры для переобучения.")
        messages.append(f"⚠️ Доступные параметры: {list(weakened_params.keys())}")
        return None, messages
    
    test_result = backtest_strategy(
        candles=candles,
        strategy=test_strategy,
        initial_balance=initial_balance,
        commission=commission,
    )
    
    test_profit = test_result.total_profit_pct
    messages.append(f"Прибыль с ослабленными фильтрами: {test_profit:.2f}%")
    
    # Если результат положительный - создаем новую стратегию
    if test_profit >= min_profit_threshold:
        messages.append(f"✅ Получен положительный результат! Прибыль: {test_profit:.2f}%")
        
        # Создаем новую стратегию с ослабленными фильтрами
        # ВАЖНО: используем только те параметры, которые есть в weakened_params (из загруженной стратегии)!
        # Не добавляем дефолтные значения из встроенной BreakoutStrategy!
        
        # OptimizedParams требует определенные поля, но мы используем только те, что есть в стратегии
        # Для обратной совместимости с OptimizedParams используем маппинг, но только для существующих параметров
        new_params = OptimizedParams(
            # Используем только те параметры, которые есть в weakened_params
            kama_len=weakened_params.get('ema_fast_len', 21),  # Только если есть в стратегии
            kama_fast=2,  # Дефолтное значение (не используется в BreakoutStrategy, но требуется для OptimizedParams)
            kama_slow=weakened_params.get('ema_slow_len', 20),  # Только если есть в стратегии
            entry_mult=weakened_params.get('sl_atr', 1.6),  # Только если есть в стратегии
            exit_mult=weakened_params.get('tp_r', 1.8),  # Только если есть в стратегии
            atr_len=weakened_params.get('atr_len', 14),  # Только если есть в стратегии
            atr_sl_mult=weakened_params.get('sl_atr', 1.0),  # Только если есть в стратегии
            atr_phase_len=weakened_params.get('atr_phase_len', 10),  # Только если есть в стратегии
            atr_phase_mult=weakened_params.get('atr_phase_mult', 1.0),  # Только если есть в стратегии
            body_atr_mult=weakened_params.get('body_atr_threshold', 0.5),  # Только если есть в стратегии
            fitness_score=test_result.sharpe_ratio * 10,  # Приблизительный fitness
            total_profit_pct=test_profit,
            sharpe_ratio=test_result.sharpe_ratio,
            max_drawdown_pct=test_result.max_drawdown_pct,
            win_rate=test_result.win_rate,
            total_trades=test_result.total_trades,
        )
        
        new_strategy = AdaptiveStrategy(
            figi=current_strategy.figi,
            optimized_params=new_params,
            retrain_period_days=current_strategy.retrain_period_days,
            strategy_class=BreakoutStrategy,
        )
        
        messages.append("Создана новая стратегия с ослабленными фильтрами.")
        return new_strategy, messages
    else:
        messages.append(f"⚠️ Результат все еще отрицательный ({test_profit:.2f}%). Рекомендуется ручная настройка параметров.")
        return None, messages

