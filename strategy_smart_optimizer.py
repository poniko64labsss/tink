#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Умный оптимизатор стратегии с анализом фильтров
Сначала анализирует, какие фильтры блокируют сделки, затем оптимизирует только проблемные фильтры
"""
from typing import List, Dict, Any, Optional, Tuple
from strategy_optimizer import StrategyOptimizer, OptimizedParams, GenerationData
from strategies_backtest import Candle, backtest_strategy, BacktestResult
from examples.strategies.breakout_strategy import BreakoutStrategy
import logging
import time

logger = logging.getLogger(__name__)


def analyze_filter_blocking(
    candles: List[Candle],
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    strategy_params: Optional[Dict[str, Any]] = None,  # Параметры стратегии для анализа
    filter_settings: Optional[Dict[str, bool]] = None,  # НОВЫЙ ПАРАМЕТР: настройки фильтров из UI (use_trend_filter, use_atr_phase_filter и т.д.)
) -> Dict[str, Any]:
    """
    Анализирует, какие фильтры блокируют сделки
    
    Args:
        candles: список свечей для анализа
        initial_balance: начальный баланс
        commission: комиссия
        strategy_params: параметры стратегии для анализа (если None, используются базовые)
    
    Returns:
        Словарь с анализом фильтров:
        {
            'total_signals': количество потенциальных сигналов (пробоев)
            'accepted': количество принятых сигналов
            'blocked_by_trend': количество заблокированных трендовым фильтром
            'blocked_by_body_atr': количество заблокированных BodyATR фильтром
            'blocked_by_atr_phase': количество заблокированных ATR Phase фильтром
            'blocking_ratio': {
                'trend': процент блокировок трендовым фильтром
                'body_atr': процент блокировок BodyATR фильтром
                'atr_phase': процент блокировок ATR Phase фильтром
            }
            'recommendations': рекомендации по ослаблению фильтров
        }
    """
    # Если переданы параметры стратегии, используем их, иначе базовые
    # НО важно: переопределяем настройки фильтров из filter_settings (они имеют приоритет)
    if strategy_params:
        # Копируем параметры и обновляем настройки фильтров из UI
        analysis_params = strategy_params.copy()
        if filter_settings:
            # Обновляем настройки фильтров из UI (они имеют приоритет)
            analysis_params.update({
                'use_trend_filter': filter_settings.get('use_trend_filter', True),
                'use_body_atr_filter': filter_settings.get('use_body_atr_filter', True),
                'use_atr_phase_filter': filter_settings.get('use_atr_phase_filter', True),
                'use_volume_filter': filter_settings.get('use_volume_filter', True),
                'use_adx_filter': filter_settings.get('use_adx_filter', True),
                'use_fakeout_protection': filter_settings.get('use_fakeout_protection', True),
            })
            logger.info(f"[ANALYZE] Настройки фильтров из UI: trend={analysis_params.get('use_trend_filter')}, body_atr={analysis_params.get('use_body_atr_filter')}, atr_phase={analysis_params.get('use_atr_phase_filter')}, volume={analysis_params.get('use_volume_filter')}, adx={analysis_params.get('use_adx_filter')}, fakeout={analysis_params.get('use_fakeout_protection')}")
        try:
            base_strategy = BreakoutStrategy(**analysis_params)
            logger.info(f"[ANALYZE] Используются параметры стратегии для анализа фильтров: {list(analysis_params.keys())[:5]}...")
        except Exception as e:
            logger.warning(f"[ANALYZE] Ошибка при создании стратегии с переданными параметрами: {e}, используем базовые")
            strategy_params = None
    
    if not strategy_params:
        # Используем СРЕДНИЕ параметры для анализа (не слишком жёсткие)
        # НО настройки фильтров берем из filter_settings
        base_params = {
            'ema_fast_len': 20,
            'ema_slow_len': 50,
            'range_len': 3,
            'atr_len': 14,
            'sl_atr': 1.5,
            'tp_r': 2.0,
            'body_atr_threshold': 0.3,  # Средний порог (не 0.5!)
            'atr_phase_len': 10,
            'atr_phase_mult': 0.5,  # Средний множитель (не 1.0!)
            'bias': 1.0,
        }
        # Добавляем настройки фильтров из UI
        if filter_settings:
            base_params.update({
                'use_trend_filter': filter_settings.get('use_trend_filter', True),
                'use_body_atr_filter': filter_settings.get('use_body_atr_filter', True),
                'use_atr_phase_filter': filter_settings.get('use_atr_phase_filter', True),
                'use_volume_filter': filter_settings.get('use_volume_filter', True),
                'use_adx_filter': filter_settings.get('use_adx_filter', True),
                'use_fakeout_protection': filter_settings.get('use_fakeout_protection', True),
            })
            logger.info(f"[ANALYZE] Настройки фильтров из UI (базовые): trend={base_params.get('use_trend_filter')}, atr_phase={base_params.get('use_atr_phase_filter')}")
        base_strategy = BreakoutStrategy(**base_params)
        logger.info(f"[ANALYZE] Используются базовые параметры для анализа фильтров")
    
    # Запускаем бэктест с сбором статистики фильтров
    result = backtest_strategy(
        candles=candles,
        strategy=base_strategy,
        initial_balance=initial_balance,
        commission=commission,
    )
    
    if not result.filter_blocked_stats:
        logger.warning("Статистика фильтров недоступна")
        return {
            'total_signals': 0,
            'accepted': 0,
            'blocked_by_trend': 0,
            'blocked_by_body_atr': 0,
            'blocked_by_atr_phase': 0,
            'blocking_ratio': {},
            'recommendations': [],
        }
    
    stats = result.filter_blocked_stats
    total_signals = stats.get('total_signals', 0)
    
    if total_signals == 0:
        logger.warning("Нет сигналов для анализа")
        return {
            'total_signals': 0,
            'accepted': 0,
            'blocked_by_trend': 0,
            'blocked_by_body_atr': 0,
            'blocked_by_atr_phase': 0,
            'blocking_ratio': {},
            'recommendations': [],
        }
    
    accepted = stats.get('accepted', 0)
    blocked_by_trend = stats.get('blocked_by_trend', 0)
    blocked_by_body_atr = stats.get('blocked_by_body_atr', 0)
    blocked_by_atr_phase = stats.get('blocked_by_atr_phase', 0)
    
    # Проверяем, какие фильтры включены (из filter_settings или из стратегии)
    use_trend_filter = filter_settings.get('use_trend_filter', True) if filter_settings else True
    use_body_atr_filter = filter_settings.get('use_body_atr_filter', True) if filter_settings else True
    use_atr_phase_filter = filter_settings.get('use_atr_phase_filter', True) if filter_settings else True
    
    # Если фильтры выключены, не показываем их блокировки в статистике
    if not use_trend_filter:
        blocked_by_trend = 0
        logger.info("[ANALYZE] Трендовый фильтр выключен - блокировки не учитываются")
    if not use_body_atr_filter:
        blocked_by_body_atr = 0
        logger.info("[ANALYZE] BodyATR фильтр выключен - блокировки не учитываются")
    if not use_atr_phase_filter:
        blocked_by_atr_phase = 0
        logger.info("[ANALYZE] ATR Phase фильтр выключен - блокировки не учитываются")
    
    # Вычисляем процент блокировок для каждого фильтра
    blocking_ratio = {
        'trend': (blocked_by_trend / total_signals * 100) if total_signals > 0 and use_trend_filter else 0,
        'body_atr': (blocked_by_body_atr / total_signals * 100) if total_signals > 0 and use_body_atr_filter else 0,
        'atr_phase': (blocked_by_atr_phase / total_signals * 100) if total_signals > 0 and use_atr_phase_filter else 0,
    }
    
    # Формируем рекомендации
    recommendations = []
    acceptance_rate = (accepted / total_signals * 100) if total_signals > 0 else 0
    
    # Если общий процент принятия слишком низкий (< 10%), нужно ослабить включенные фильтры
    if acceptance_rate < 10:
        param_adjustments = {}
        # При критическом проценте (< 10%) делаем максимально агрессивное ослабление
        if acceptance_rate < 7:
            # Очень критическая ситуация - максимально ослабляем все включенные фильтры
            if use_trend_filter:
                param_adjustments['bias'] = (0.80, 1.20)  # Очень широкий диапазон - почти полностью отключает тренд-фильтр
                param_adjustments['ema_fast_len'] = (3, 150)  # Очень широкий диапазон
                param_adjustments['ema_slow_len'] = (5, 250)  # Очень широкий диапазон
            if use_body_atr_filter:
                param_adjustments['body_atr_threshold'] = (0.01, 1.0)  # От почти отключенного до максимального
            if use_atr_phase_filter:
                param_adjustments['atr_phase_mult'] = (0.05, 2.0)  # От почти отключенного до максимального
        else:
            # Критическая, но не очень - умеренное агрессивное ослабление
            if use_trend_filter:
                param_adjustments['bias'] = (0.85, 1.15)  # Широкий диапазон
                param_adjustments['ema_fast_len'] = (5, 120)  # Широкий диапазон
                param_adjustments['ema_slow_len'] = (10, 200)  # Широкий диапазон
            if use_body_atr_filter:
                param_adjustments['body_atr_threshold'] = (0.01, 0.9)  # От почти отключенного до строгого
            if use_atr_phase_filter:
                param_adjustments['atr_phase_mult'] = (0.1, 1.8)  # От почти отключенного до строгого
        
        if param_adjustments:
            recommendations.append({
                'type': 'critical',
                'message': f'Критически низкий процент принятия сигналов: {acceptance_rate:.1f}%',
                'action': 'Ослабить все включенные фильтры',
                'param_adjustments': param_adjustments
            })
    
    # Анализируем каждый включенный фильтр
    if use_trend_filter and blocking_ratio['trend'] > 30:  # Снижаем порог с 50% до 30%
        # Чем больше блокировка тренда, тем агрессивнее ослабление
        if blocking_ratio['trend'] > 45:
            trend_bias_range = (0.85, 1.15)  # Очень агрессивное ослабление
            trend_ema_fast = (5, 120)
            trend_ema_slow = (10, 200)
        elif blocking_ratio['trend'] > 40:
            trend_bias_range = (0.90, 1.10)  # Агрессивное ослабление
            trend_ema_fast = (5, 100)
            trend_ema_slow = (15, 180)
        else:
            trend_bias_range = (0.93, 1.07)  # Умеренное ослабление
            trend_ema_fast = (5, 80)
            trend_ema_slow = (20, 150)
        
        recommendations.append({
            'type': 'trend',
            'message': f'Трендовый фильтр блокирует {blocking_ratio["trend"]:.1f}% сигналов',
            'action': 'Ослабить трендовый фильтр (расширить bias)',
            'param_adjustments': {
                'bias': trend_bias_range,  # Широкий диапазон - позволяет торговать против тренда
                'ema_fast_len': trend_ema_fast,  # Широкий диапазон
                'ema_slow_len': trend_ema_slow,  # Широкий диапазон
            }
        })
    
    if use_body_atr_filter and blocking_ratio['body_atr'] > 30:  # Снижаем порог с 50% до 30%
        # Чем больше блокировка, тем агрессивнее ослабление
        if blocking_ratio['body_atr'] > 40:
            body_atr_range = (0.01, 1.0)  # От почти отключенного до максимального
        elif blocking_ratio['body_atr'] > 30:
            body_atr_range = (0.01, 0.9)  # От почти отключенного до строгого
        else:
            body_atr_range = (0.01, 0.8)  # От почти отключенного до жёсткого
        
        recommendations.append({
            'type': 'body_atr',
            'message': f'BodyATR фильтр блокирует {blocking_ratio["body_atr"]:.1f}% сигналов',
            'action': 'Ослабить BodyATR фильтр (уменьшить body_atr_threshold)',
            'param_adjustments': {
                'body_atr_threshold': body_atr_range,  # 0.01 = почти отключен, 1.0 = максимальный
            }
        })
    
    if use_atr_phase_filter and blocking_ratio['atr_phase'] > 30:  # Снижаем порог с 50% до 30%
        recommendations.append({
            'type': 'atr_phase',
            'message': f'ATR Phase фильтр блокирует {blocking_ratio["atr_phase"]:.1f}% сигналов',
            'action': 'Ослабить ATR Phase фильтр (уменьшить atr_phase_mult)',
            'param_adjustments': {
                'atr_phase_mult': (0.1, 1.5),  # 0.1 = почти отключен, 1.5 = очень жёсткий
            }
        })
    
    # Если трендовый фильтр блокирует много (даже если другие нет) - только если включен
    if use_trend_filter and blocking_ratio['trend'] > 40:
        # Чем больше блокировка, тем шире диапазон bias
        if blocking_ratio['trend'] > 46:
            # При блокировке > 46% делаем очень агрессивное ослабление
            bias_range = (0.80, 1.20)  # Максимально агрессивное ослабление - почти полностью отключает тренд-фильтр
            ema_fast_range = (3, 150)
            ema_slow_range = (5, 250)
        elif blocking_ratio['trend'] > 45:
            bias_range = (0.85, 1.15)  # Очень агрессивное ослабление
            ema_fast_range = (5, 120)
            ema_slow_range = (10, 200)
        else:
            bias_range = (0.90, 1.10)  # Агрессивное ослабление
            ema_fast_range = (5, 100)
            ema_slow_range = (15, 180)
        
        recommendations.append({
            'type': 'general',
            'message': f'Трендовый фильтр блокирует {blocking_ratio["trend"]:.1f}% сигналов',
            'action': 'Значительно ослабить трендовый фильтр',
            'param_adjustments': {
                'bias': bias_range,  # Очень широкий диапазон - почти отключает тренд-фильтр
                'ema_fast_len': ema_fast_range,  # Расширяем диапазон EMA
                'ema_slow_len': ema_slow_range,  # Расширяем диапазон EMA
            }
        })
    
    return {
        'total_signals': total_signals,
        'accepted': accepted,
        'blocked_by_trend': blocked_by_trend,
        'blocked_by_body_atr': blocked_by_body_atr,
        'blocked_by_atr_phase': blocked_by_atr_phase,
        'blocking_ratio': blocking_ratio,
        'acceptance_rate': acceptance_rate,
        'recommendations': recommendations,
    }


def get_adaptive_param_bounds(
    filter_analysis: Dict[str, Any],
    base_param_bounds: Dict[str, Tuple[float, float]],
) -> Dict[str, Tuple[float, float]]:
    """
    Адаптирует диапазоны параметров на основе анализа фильтров
    
    Args:
        filter_analysis: результат анализа фильтров
        base_param_bounds: базовые диапазоны параметров
    
    Returns:
        Адаптированные диапазоны параметров
    """
    # Начинаем с базовых диапазонов
    adapted_bounds = base_param_bounds.copy()
    
    # Проверяем, является ли ситуация критической (acceptance_rate < 10%)
    acceptance_rate = filter_analysis.get('acceptance_rate', 100)
    blocking_ratio = filter_analysis.get('blocking_ratio', {})
    if not isinstance(blocking_ratio, dict):
        blocking_ratio = {}
    is_critical = acceptance_rate < 10
    
    # Применяем рекомендации из анализа
    for recommendation in filter_analysis.get('recommendations', []):
        rec_type = recommendation.get('type', '')
        param_adjustments = recommendation.get('param_adjustments', {})
        
        for param_name, (new_min, new_max) in param_adjustments.items():
            # Если параметр есть в базовых диапазонах, применяем адаптацию
            if param_name in adapted_bounds:
                old_min, old_max = adapted_bounds[param_name]
                
                # Для критических случаев или critical/general рекомендаций полностью заменяем диапазон
                # Это гарантирует, что фильтры действительно ослабляются
                if is_critical or rec_type in ['critical', 'general'] or blocking_ratio.get('trend', 0) > 45:
                    # Полностью заменяем диапазон на новый (более слабый)
                    adapted_bounds[param_name] = (new_min, new_max)
                    logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{new_min}, {new_max}] (полная замена из-за критической ситуации)")
                elif param_name in ['body_atr_threshold', 'atr_phase_mult']:
                    # Для этих параметров всегда полностью заменяем
                    adapted_bounds[param_name] = (new_min, new_max)
                    logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{new_min}, {new_max}] (полная замена)")
                elif param_name == 'bias':
                    # Для bias в критических случаях заменяем, иначе расширяем
                    if blocking_ratio.get('trend', 0) > 40:
                        adapted_bounds[param_name] = (new_min, new_max)
                        logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{new_min}, {new_max}] (полная замена - тренд блокирует >40%)")
                    else:
                        # Расширяем диапазон bias
                        adapted_bounds[param_name] = (min(old_min, new_min), max(old_max, new_max))
                        logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{min(old_min, new_min)}, {max(old_max, new_max)}] (расширение)")
                elif param_name in ['ema_fast_len', 'ema_slow_len']:
                    # Расширяем диапазон для EMA
                    adapted_bounds[param_name] = (min(old_min, new_min), max(old_max, new_max))
                    logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{min(old_min, new_min)}, {max(old_max, new_max)}] (расширение)")
                else:
                    # Для остальных параметров расширяем диапазон
                    adapted_bounds[param_name] = (min(old_min, new_min), max(old_max, new_max))
                    logger.info(f"  {param_name}: [{old_min}, {old_max}] → [{min(old_min, new_min)}, {max(old_max, new_max)}] (расширение)")
            else:
                # Если параметра нет в базовых диапазонах, добавляем его
                adapted_bounds[param_name] = (new_min, new_max)
                logger.info(f"  {param_name}: добавлен новый диапазон [{new_min}, {new_max}]")
    
    return adapted_bounds


def optimize_with_filter_analysis(
    candles: List[Candle],
    strategy_class,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    population_size: int = 50,
    generations: int = 20,
    validation_split: float = 0.2,
    initial_params: Optional[Dict[str, Any]] = None,  # Начальные параметры из выбранной стратегии
    custom_base_bounds: Optional[Dict[str, Tuple[float, float]]] = None,  # Кастомные базовые диапазоны для адаптации
    strategy_params_for_analysis: Optional[Dict[str, Any]] = None,  # Параметры стратегии для анализа фильтров (из предыдущей итерации)
    filter_settings: Optional[Dict[str, bool]] = None,  # НОВЫЙ: настройки фильтров из UI (use_trend_filter, use_atr_phase_filter и т.д.)
) -> Tuple[OptimizedParams, Optional[List[GenerationData]], Dict[str, Any]]:
    """
    Умная оптимизация с предварительным анализом фильтров
    
    Процесс:
    1. Анализирует, какие фильтры блокируют сделки
    2. Адаптирует диапазоны параметров для проблемных фильтров
    3. Запускает оптимизацию с адаптированными диапазонами
    
    Args:
        candles: список свечей для оптимизации
        strategy_class: класс стратегии
        initial_balance: начальный баланс
        commission: комиссия
        population_size: размер популяции GA
        generations: количество поколений GA
        validation_split: доля данных для валидации
    
    Returns:
        Tuple[оптимальные параметры, данные поколений, анализ фильтров]
    """
    logger.info("=" * 60)
    logger.info("[SMART-OPT] 🚀 НАЧАЛО optimize_with_filter_analysis")
    logger.info("=" * 60)
    logger.info(f"[SMART-OPT] Параметры функции:")
    logger.info(f"[SMART-OPT]   candles: {len(candles) if candles else 0} шт")
    logger.info(f"[SMART-OPT]   strategy_class: {strategy_class} (type: {type(strategy_class)})")
    logger.info(f"[SMART-OPT]   initial_balance: {initial_balance}")
    logger.info(f"[SMART-OPT]   commission: {commission}")
    logger.info(f"[SMART-OPT]   population_size: {population_size}")
    logger.info(f"[SMART-OPT]   generations: {generations}")
    logger.info(f"[SMART-OPT]   validation_split: {validation_split}")
    logger.info(f"[SMART-OPT]   initial_params: {initial_params is not None}")
    
    # Проверка strategy_class
    if strategy_class is None:
        logger.error("[SMART-OPT] ❌ strategy_class is None")
        raise ValueError("[ERR-SMART-OPT-000] strategy_class is None - класс стратегии не передан")
    
    if not hasattr(strategy_class, '__init__'):
        logger.error(f"[SMART-OPT] ❌ strategy_class {strategy_class} не имеет метода __init__")
        raise ValueError(f"[ERR-SMART-OPT-000] strategy_class {strategy_class} не имеет метода __init__")
    
    logger.info("=" * 60)
    logger.info("ШАГ 1: Анализ фильтров")
    logger.info("=" * 60)
    
    # Шаг 1: Анализируем фильтры
    try:
        logger.info("[SMART-OPT] Вызов analyze_filter_blocking...")
        if strategy_params_for_analysis:
            logger.info(f"[SMART-OPT] Используются параметры из предыдущей итерации для анализа: {list(strategy_params_for_analysis.keys())[:5]}...")
        # Извлекаем настройки фильтров из initial_params, если они не переданы явно
        if filter_settings is None:
            if initial_params:
                filter_settings = {
                    'use_trend_filter': initial_params.get('use_trend_filter', True),
                    'use_body_atr_filter': initial_params.get('use_body_atr_filter', True),
                    'use_atr_phase_filter': initial_params.get('use_atr_phase_filter', True),
                    'use_volume_filter': initial_params.get('use_volume_filter', True),
                    'use_adx_filter': initial_params.get('use_adx_filter', True),
                    'use_fakeout_protection': initial_params.get('use_fakeout_protection', True),
                }
            else:
                # Используем значения по умолчанию (все фильтры включены)
                filter_settings = {
                    'use_trend_filter': True,
                    'use_body_atr_filter': True,
                    'use_atr_phase_filter': True,
                    'use_volume_filter': True,
                    'use_adx_filter': True,
                    'use_fakeout_protection': True,
                }
        
        filter_analysis = analyze_filter_blocking(
            candles=candles,
            initial_balance=initial_balance,
            commission=commission,
            strategy_params=strategy_params_for_analysis,  # Передаем параметры стратегии для анализа
            filter_settings=filter_settings,  # Передаем настройки фильтров из UI
        )
        logger.info("[SMART-OPT] ✅ analyze_filter_blocking завершилась успешно")
    except Exception as e:
        import traceback
        logger.error(f"[SMART-OPT] ❌ ОШИБКА в analyze_filter_blocking:")
        logger.error(f"[SMART-OPT]   Тип: {type(e).__name__}")
        logger.error(f"[SMART-OPT]   Сообщение: {str(e)}")
        logger.error(f"[SMART-OPT]   Traceback:\n{traceback.format_exc()}")
        raise
    
    logger.info(f"Всего потенциальных сигналов: {filter_analysis['total_signals']}")
    logger.info(f"Принято сигналов: {filter_analysis['accepted']} ({filter_analysis['acceptance_rate']:.1f}%)")
    logger.info(f"Заблокировано трендовым фильтром: {filter_analysis['blocked_by_trend']} ({filter_analysis['blocking_ratio']['trend']:.1f}%)")
    logger.info(f"Заблокировано BodyATR фильтром: {filter_analysis['blocked_by_body_atr']} ({filter_analysis['blocking_ratio']['body_atr']:.1f}%)")
    logger.info(f"Заблокировано ATR Phase фильтром: {filter_analysis['blocked_by_atr_phase']} ({filter_analysis['blocking_ratio']['atr_phase']:.1f}%)")
    
    if filter_analysis['recommendations']:
        logger.info("\nРекомендации:")
        for rec in filter_analysis['recommendations']:
            logger.info(f"  - {rec['message']}")
            logger.info(f"    Действие: {rec['action']}")
    
    # Шаг 2: Определяем базовые диапазоны параметров
    # Если передан custom_base_bounds, используем его, иначе определяем стандартные
    if custom_base_bounds:
        base_param_bounds = custom_base_bounds.copy()
        logger.info(f"[SMART-OPT] Используются кастомные базовые диапазоны: {list(base_param_bounds.keys())}")
    else:
        import inspect
        sig = inspect.signature(strategy_class.__init__)
        strategy_params = [p for p in sig.parameters.keys() if p != 'self']
        
        base_param_bounds = {}
        for param_name in strategy_params:
            if 'ema_fast' in param_name.lower() or 'fast' in param_name.lower():
                base_param_bounds[param_name] = (10, 50)
            elif 'ema_slow' in param_name.lower() or 'slow' in param_name.lower():
                base_param_bounds[param_name] = (30, 120)
            elif 'range' in param_name.lower() and 'len' in param_name.lower():
                base_param_bounds[param_name] = (2, 10)
            elif 'sl' in param_name.lower() and 'atr' in param_name.lower():
                base_param_bounds[param_name] = (0.8, 3.0)
            elif ('tp' in param_name.lower() and 'r' in param_name.lower()) or (param_name.lower() == 'tp_r'):
                base_param_bounds[param_name] = (1.2, 4.0)
            elif 'atr' in param_name.lower() and 'len' in param_name.lower() and 'phase' not in param_name.lower():
                base_param_bounds[param_name] = (5, 30)
            elif 'body_atr' in param_name.lower() and 'threshold' in param_name.lower():
                base_param_bounds[param_name] = (0.1, 0.8)  # Расширен базовый диапазон для лучшей адаптации
            elif 'atr_phase_len' in param_name.lower():
                base_param_bounds[param_name] = (3, 15)
            elif 'atr_phase_mult' in param_name.lower():
                base_param_bounds[param_name] = (0.3, 1.2)  # Расширен базовый диапазон для лучшей адаптации
            elif 'bias' in param_name.lower():
                base_param_bounds[param_name] = (0.93, 1.07)  # Широкий диапазон для трендового фильтра
            else:
                param_obj = sig.parameters[param_name]
                if param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                    base_param_bounds[param_name] = (1, 100)
                else:
                    base_param_bounds[param_name] = (0.1, 10.0)
    
    # Шаг 3: Адаптируем диапазоны на основе анализа
    logger.info("\n" + "=" * 60)
    logger.info("ШАГ 2: Адаптация диапазонов параметров")
    logger.info("=" * 60)
    
    # Убеждаемся, что filter_analysis содержит все нужные ключи
    if not isinstance(filter_analysis, dict):
        logger.warning("[SMART-OPT] filter_analysis не является словарем, создаем пустой")
        filter_analysis = {}
    
    # Убеждаемся, что есть все нужные ключи
    if 'recommendations' not in filter_analysis:
        filter_analysis['recommendations'] = []
    if 'blocking_ratio' not in filter_analysis:
        filter_analysis['blocking_ratio'] = {}
    if 'acceptance_rate' not in filter_analysis:
        filter_analysis['acceptance_rate'] = 100
    
    adapted_bounds = get_adaptive_param_bounds(filter_analysis, base_param_bounds)
    
    # Логируем изменения
    logger.info("\nИзменения диапазонов параметров:")
    changes_found = False
    for param_name in adapted_bounds:
        if param_name in base_param_bounds:
            old_min, old_max = base_param_bounds[param_name]
            new_min, new_max = adapted_bounds[param_name]
            if old_min != new_min or old_max != new_max:
                logger.info(f"  ✅ {param_name}: [{old_min}, {old_max}] → [{new_min}, {new_max}]")
                changes_found = True
        else:
            # Параметр добавлен из рекомендаций
            new_min, new_max = adapted_bounds[param_name]
            logger.info(f"  ➕ {param_name}: новый диапазон [{new_min}, {new_max}]")
            changes_found = True
    
    if not changes_found:
        logger.warning("  ⚠️ Диапазоны не изменились - возможно, рекомендации не применились")
    
    logger.info(f"\nИтоговые диапазоны для оптимизации:")
    for param_name in sorted(adapted_bounds.keys()):
        min_val, max_val = adapted_bounds[param_name]
        logger.info(f"  {param_name}: [{min_val}, {max_val}]")
    
    # Шаг 4: Запускаем оптимизацию с адаптированными диапазонами
    logger.info("\n" + "=" * 60)
    logger.info("ШАГ 3: Оптимизация с адаптированными диапазонами")
    logger.info("=" * 60)
    
    # Финальная проверка strategy_class перед оптимизацией
    logger.info(f"strategy_class перед оптимизацией: {strategy_class}")
    if strategy_class is None:
        raise ValueError("[ERR-SMART-OPT-001] strategy_class стал None перед вызовом optimize_genetic")
    
    optimizer = StrategyOptimizer(
        candles=candles,
        initial_balance=initial_balance,
        commission=commission,
        validation_split=validation_split,
    )
    
    # Запускаем оптимизацию с адаптированными диапазонами
    logger.info(f"[SMART-OPT] Вызов optimize_genetic с strategy_class={strategy_class.__name__}")
    if initial_params:
        logger.info(f"[SMART-OPT] Используются начальные параметры из выбранной стратегии: {list(initial_params.keys())}")
    
    try:
        logger.info("[SMART-OPT] Запуск optimize_genetic...")
        optimal_params, generations_data = optimizer.optimize_genetic(
            strategy_class=strategy_class,
            population_size=population_size,
            generations=generations,
            return_generations_data=True,
            custom_param_bounds=adapted_bounds,  # Передаем адаптированные диапазоны
            initial_params=initial_params,  # Передаем начальные параметры
        )
        logger.info("[SMART-OPT] ✅ optimize_genetic завершилась успешно")
        logger.info(f"[SMART-OPT]   optimal_params: {optimal_params}")
        logger.info(f"[SMART-OPT]   generations_data: {len(generations_data) if generations_data else 0} поколений")
    except Exception as e:
        import traceback
        logger.error(f"[SMART-OPT] ❌ ОШИБКА в optimize_genetic:")
        logger.error(f"[SMART-OPT]   Тип: {type(e).__name__}")
        logger.error(f"[SMART-OPT]   Сообщение: {str(e)}")
        logger.error(f"[SMART-OPT]   Traceback:\n{traceback.format_exc()}")
        raise
    
    logger.info("\n" + "=" * 60)
    logger.info("ШАГ 4: Оптимизация завершена")
    logger.info("=" * 60)
    logger.info(f"Лучшая прибыль: {optimal_params.total_profit_pct:.2f}%")
    logger.info(f"Sharpe Ratio: {optimal_params.sharpe_ratio:.2f}")
    logger.info(f"Win Rate: {optimal_params.win_rate:.2f}%")
    logger.info(f"Сделок: {optimal_params.total_trades}")
    
    return optimal_params, generations_data, filter_analysis


def adaptive_optimize_with_auto_filter_adjustment(
    candles: List[Candle],
    strategy_class,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    population_size: int = 50,
    generations: int = 20,
    validation_split: float = 0.2,
    initial_params: Optional[Dict[str, Any]] = None,
    min_trades_per_month: float = 20.0,
    max_drawdown_pct: float = 20.0,  # ИСПРАВЛЕНО: было 30.0
    min_profit_pct: float = 0.0,
    min_winrate_pct: float = 50.0,  # НОВЫЙ ПАРАМЕТР: минимальный винрейт (%)
    max_iterations: int = 3,  # Максимум 3 итерации адаптации
    filter_settings: Optional[Dict[str, bool]] = None,  # НОВЫЙ: настройки фильтров из UI
) -> Tuple[OptimizedParams, Optional[List[GenerationData]], Dict[str, Any]]:
    """
    Адаптивная оптимизация с автоматической настройкой фильтров
    
    Система сама решает, ослаблять или усиливать фильтры на основе целевых показателей:
    - Минимум сделок в месяц (min_trades_per_month)
    - Максимальная просадка (max_drawdown_pct)
    - Минимальный винрейт (min_winrate_pct)
    - Минимальная прибыль (min_profit_pct)
    
    Args:
        candles: список свечей для оптимизации
        strategy_class: класс стратегии
        initial_balance: начальный баланс
        commission: комиссия
        population_size: размер популяции GA
        generations: количество поколений GA
        validation_split: доля данных для валидации
        initial_params: начальные параметры из выбранной стратегии
        min_trades_per_month: минимум сделок в месяц
        max_drawdown_pct: максимальная просадка (%)
        min_winrate_pct: минимальный винрейт (%)
        min_profit_pct: минимальная прибыль (%)
        max_iterations: максимум итераций адаптации фильтров
    
    Returns:
        Tuple[оптимальные параметры, данные поколений, анализ фильтров]
    """
    # Проверка входных данных
    if not candles or len(candles) == 0:
        raise ValueError("[ADAPTIVE-OPT] Список свечей пуст")
    
    if strategy_class is None:
        raise ValueError("[ADAPTIVE-OPT] strategy_class is None")
    
    logger.info("=" * 60)
    logger.info("[ADAPTIVE-OPT] 🎯 АДАПТИВНАЯ ОПТИМИЗАЦИЯ С АВТОНАСТРОЙКОЙ ФИЛЬТРОВ")
    logger.info("=" * 60)
    logger.info(f"[ADAPTIVE-OPT] Целевые показатели:")
    logger.info(f"[ADAPTIVE-OPT]   Минимум сделок в месяц: {min_trades_per_month}")
    logger.info(f"[ADAPTIVE-OPT]   Максимальная просадка: {max_drawdown_pct}%")
    logger.info(f"[ADAPTIVE-OPT]   Минимальный винрейт: {min_winrate_pct}%")
    logger.info(f"[ADAPTIVE-OPT]   Минимальная прибыль: {min_profit_pct}%")
    
    # Начинаем с умной оптимизации
    current_params = None
    current_generations_data = None
    current_filter_analysis = None
    custom_base_bounds = None  # Модифицированные базовые диапазоны для адаптации
    strategy_params_for_analysis = None  # Параметры стратегии для анализа фильтров (из предыдущей итерации)
    adaptive_start_time = time.time()  # Время начала адаптивной оптимизации для расчета времени
    
    # Инициализируем filter_settings, если не передан
    if filter_settings is None:
        if initial_params:
            filter_settings = {
                'use_trend_filter': initial_params.get('use_trend_filter', True),
                'use_body_atr_filter': initial_params.get('use_body_atr_filter', True),
                'use_atr_phase_filter': initial_params.get('use_atr_phase_filter', True),
                'use_volume_filter': initial_params.get('use_volume_filter', True),
                'use_adx_filter': initial_params.get('use_adx_filter', True),
                'use_fakeout_protection': initial_params.get('use_fakeout_protection', True),
            }
        else:
            # Используем значения по умолчанию (все фильтры включены)
            filter_settings = {
                'use_trend_filter': True,
                'use_body_atr_filter': True,
                'use_atr_phase_filter': True,
                'use_volume_filter': True,
                'use_adx_filter': True,
                'use_fakeout_protection': True,
            }
    
    for iteration in range(1, max_iterations + 1):
        logger.info("\n" + "=" * 60)
        iteration_start_time = time.time()
        logger.info(f"[ADAPTIVE-OPT] Итерация {iteration}/{max_iterations}")
        logger.info("=" * 60)
        if iteration > 1:
            total_elapsed = time.time() - adaptive_start_time
            avg_time_per_iteration = total_elapsed / (iteration - 1)
            estimated_remaining = avg_time_per_iteration * (max_iterations - iteration + 1)
            logger.info(f"[ADAPTIVE-OPT] ⏱️  Прошло времени: {total_elapsed:.1f}с ({total_elapsed/60:.1f} мин), среднее на итерацию: {avg_time_per_iteration:.1f}с")
            logger.info(f"[ADAPTIVE-OPT] ⏱️  Ориентировочное оставшееся время: ~{estimated_remaining:.1f}с (~{estimated_remaining/60:.1f} мин)")
        
        # Запускаем умную оптимизацию
        try:
            result = optimize_with_filter_analysis(
                candles=candles,
                strategy_class=strategy_class,
                initial_balance=initial_balance,
                commission=commission,
                population_size=population_size,
                generations=generations,
                validation_split=validation_split,
                initial_params=initial_params if iteration == 1 else None,  # Используем начальные параметры только на первой итерации
                custom_base_bounds=custom_base_bounds,  # Передаем модифицированные диапазоны
                strategy_params_for_analysis=strategy_params_for_analysis,  # Передаем параметры из предыдущей итерации для анализа
                filter_settings=filter_settings,  # Передаем настройки фильтров из UI
            )
            
            # Проверяем результат
            if not isinstance(result, tuple) or len(result) != 3:
                raise ValueError(f"optimize_with_filter_analysis вернул неожиданный результат: {type(result)}, len={len(result) if isinstance(result, tuple) else 'N/A'}")
            
            optimal_params, generations_data, filter_analysis = result
            
            # Проверяем, что optimal_params не None
            if optimal_params is None:
                raise ValueError("optimize_with_filter_analysis вернул optimal_params = None")
            
            # Сохраняем текущие результаты
            current_params = optimal_params
            current_generations_data = generations_data
            current_filter_analysis = filter_analysis
            
            # Преобразуем optimal_params в словарь параметров для анализа фильтров на следующей итерации
            if iteration < max_iterations:
                from dataclasses import asdict
                try:
                    # Преобразуем OptimizedParams в словарь
                    optimal_params_dict = asdict(optimal_params)
                    
                    # Удаляем служебные поля, которые не являются параметрами стратегии
                    service_fields = ['fitness_score', 'total_profit_pct', 'sharpe_ratio', 
                                     'max_drawdown_pct', 'win_rate', 'total_trades']
                    for field in service_fields:
                        optimal_params_dict.pop(field, None)
                    
                    # Маппинг старых имен OptimizedParams на имена параметров BreakoutStrategy
                    param_mapping = {
                        'atr_sl_mult': 'sl_atr',
                        'body_atr_mult': 'body_atr_threshold',
                        'kama_len': 'range_len',  # kama_len соответствует range_len
                    }
                    for old_name, new_name in param_mapping.items():
                        if old_name in optimal_params_dict:
                            optimal_params_dict[new_name] = optimal_params_dict.pop(old_name)
                    
                    # Удаляем поля, которые не используются в BreakoutStrategy
                    unused_fields = ['kama_fast', 'kama_slow', 'entry_mult', 'exit_mult']
                    for field in unused_fields:
                        optimal_params_dict.pop(field, None)
                    
                    # Добавляем параметры по умолчанию, если их нет (для полной совместимости с BreakoutStrategy)
                    # Но только если это действительно BreakoutStrategy
                    if strategy_class and strategy_class.__name__ == 'BreakoutStrategy':
                        default_params = {
                            'ema_fast_len': 20,
                            'ema_slow_len': 50,
                            'range_len': 3,
                            'atr_len': 14,
                            'sl_atr': 1.5,
                            'tp_r': 2.0,
                            'body_atr_threshold': 0.3,
                            'atr_phase_len': 10,
                            'atr_phase_mult': 0.5,
                            'bias': 1.0,
                            'volume_ma_len': 20,
                            'volume_mult': 1.5,
                            'use_volume_filter': True,
                            'use_fakeout_protection': True,
                            'adx_len': 14,
                            'adx_threshold': 25.0,
                            'use_adx_filter': True,
                            'trailing_stop_activation': 1.0,
                            'trailing_stop_distance': 0.5,
                            'use_trailing_stop': True,
                            'use_trend_filter': True,
                            'use_body_atr_filter': True,
                        }
                        # Используем значения по умолчанию только для отсутствующих параметров
                        for key, default_value in default_params.items():
                            if key not in optimal_params_dict:
                                optimal_params_dict[key] = default_value
                    
                    # Сохраняем для следующей итерации
                    strategy_params_for_analysis = optimal_params_dict
                    logger.info(f"[ADAPTIVE-OPT] Параметры стратегии подготовлены для анализа фильтров на следующей итерации: {list(strategy_params_for_analysis.keys())[:8]}...")
                except Exception as e:
                    import traceback
                    logger.warning(f"[ADAPTIVE-OPT] Не удалось преобразовать параметры для следующей итерации: {e}")
                    logger.warning(f"[ADAPTIVE-OPT] Traceback: {traceback.format_exc()}")
                    # В случае ошибки используем None - будут использованы базовые параметры
                    strategy_params_for_analysis = None
        except Exception as e:
            import traceback
            logger.error(f"[ADAPTIVE-OPT] ❌ ОШИБКА на итерации {iteration}:")
            logger.error(f"[ADAPTIVE-OPT]   Тип: {type(e).__name__}")
            logger.error(f"[ADAPTIVE-OPT]   Сообщение: {str(e)}")
            logger.error(f"[ADAPTIVE-OPT]   Traceback:\n{traceback.format_exc()}")
            
            # Если это первая итерация и нет результатов, пробрасываем ошибку дальше
            if iteration == 1 and current_params is None:
                raise
            
            # Если есть предыдущие результаты, используем их
            if current_params is not None:
                logger.warning(f"[ADAPTIVE-OPT] Используем результаты предыдущей итерации")
                break
            else:
                # Если нет результатов вообще, пробрасываем ошибку
                raise
        
        # Проверяем результаты на целевые показатели
        try:
            if len(candles) > 0:
                from datetime import datetime
                if isinstance(candles[-1].time, datetime) and isinstance(candles[0].time, datetime):
                    time_span_days = (candles[-1].time - candles[0].time).days
                else:
                    # Если time - это timestamp или другой формат
                    time_span_days = max(1, len(candles) // 24)  # Примерная оценка для часовых свечей
            else:
                time_span_days = 1
        except Exception as e:
            logger.warning(f"[ADAPTIVE-OPT] Ошибка при вычислении time_span_days: {e}, используем оценку")
            time_span_days = max(1, len(candles) // 24)  # Примерная оценка
        
        time_span_months = max(time_span_days / 30.0, 0.1)
        trades_per_month = optimal_params.total_trades / time_span_months if optimal_params.total_trades > 0 else 0.0
        actual_drawdown = abs(optimal_params.max_drawdown_pct) if optimal_params.max_drawdown_pct else 0.0
        actual_profit = optimal_params.total_profit_pct if optimal_params.total_profit_pct else 0.0
        actual_winrate = optimal_params.win_rate if optimal_params.win_rate else 0.0
        
        iteration_elapsed = time.time() - iteration_start_time
        logger.info(f"[ADAPTIVE-OPT] Результаты итерации {iteration} (выполнено за {iteration_elapsed:.1f}с):")
        logger.info(f"[ADAPTIVE-OPT]   Сделок в месяц: {trades_per_month:.1f} (цель: ≥{min_trades_per_month})")
        logger.info(f"[ADAPTIVE-OPT]   Просадка: {actual_drawdown:.2f}% (цель: ≤{max_drawdown_pct}%)")
        logger.info(f"[ADAPTIVE-OPT]   Винрейт: {actual_winrate:.2f}% (цель: ≥{min_winrate_pct}%)")
        logger.info(f"[ADAPTIVE-OPT]   Прибыль: {actual_profit:.2f}% (цель: ≥{min_profit_pct}%)")
        
        # Проверяем, достигнуты ли все целевые показатели
        trades_ok = trades_per_month >= min_trades_per_month
        drawdown_ok = actual_drawdown <= max_drawdown_pct
        winrate_ok = actual_winrate >= min_winrate_pct
        profit_ok = actual_profit >= min_profit_pct
        
        if trades_ok and drawdown_ok and winrate_ok and profit_ok:
            logger.info(f"[ADAPTIVE-OPT] ✅ Все целевые показатели достигнуты! Оптимизация завершена.")
            return current_params, current_generations_data, current_filter_analysis
        
        # Определяем, что нужно улучшить
        needs_more_trades = not trades_ok
        needs_less_drawdown = not drawdown_ok
        needs_more_winrate = not winrate_ok
        needs_more_profit = not profit_ok
        
        logger.info(f"[ADAPTIVE-OPT] Целевые показатели не достигнуты:")
        if needs_more_trades:
            logger.info(f"[ADAPTIVE-OPT]   ❌ Сделок в месяц недостаточно ({trades_per_month:.1f} < {min_trades_per_month})")
        if needs_less_drawdown:
            logger.info(f"[ADAPTIVE-OPT]   ❌ Просадка слишком большая ({actual_drawdown:.2f}% > {max_drawdown_pct}%)")
        if needs_more_winrate:
            logger.info(f"[ADAPTIVE-OPT]   ❌ Винрейт недостаточен ({actual_winrate:.2f}% < {min_winrate_pct}%)")
        if needs_more_profit:
            logger.info(f"[ADAPTIVE-OPT]   ❌ Прибыль недостаточна ({actual_profit:.2f}% < {min_profit_pct}%)")
        
        # Адаптируем фильтры для следующей итерации
        # Если нужно больше сделок - ослабляем фильтры
        # Если нужно меньше просадки - усиливаем фильтры (но это сложнее, поэтому фокус на ослаблении)
        
        if iteration < max_iterations:
            # Для следующей итерации ослабляем фильтры, если нужно больше сделок
            if needs_more_trades:
                logger.info(f"[ADAPTIVE-OPT]   🔧 Ослабляем фильтры для увеличения количества сделок (следующая итерация)")
                
                # Получаем адаптированные диапазоны из текущей итерации
                # Затем модифицируем их для более агрессивного ослабления
                import inspect
                sig = inspect.signature(strategy_class.__init__)
                strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                
                # Сначала создаем стандартные базовые диапазоны
                standard_bounds = {}
                for param_name in strategy_params:
                    if 'ema_fast' in param_name.lower() or 'fast' in param_name.lower():
                        standard_bounds[param_name] = (10, 50)
                    elif 'ema_slow' in param_name.lower() or 'slow' in param_name.lower():
                        standard_bounds[param_name] = (30, 120)
                    elif 'range' in param_name.lower() and 'len' in param_name.lower():
                        standard_bounds[param_name] = (2, 10)
                    elif 'sl' in param_name.lower() and 'atr' in param_name.lower():
                        standard_bounds[param_name] = (0.8, 3.0)
                    elif ('tp' in param_name.lower() and 'r' in param_name.lower()) or (param_name.lower() == 'tp_r'):
                        standard_bounds[param_name] = (1.2, 4.0)
                    elif 'atr' in param_name.lower() and 'len' in param_name.lower() and 'phase' not in param_name.lower():
                        standard_bounds[param_name] = (5, 30)
                    elif 'body_atr' in param_name.lower() and 'threshold' in param_name.lower():
                        standard_bounds[param_name] = (0.1, 0.8)
                    elif 'atr_phase_len' in param_name.lower():
                        standard_bounds[param_name] = (3, 15)
                    elif 'atr_phase_mult' in param_name.lower():
                        standard_bounds[param_name] = (0.3, 1.2)
                    elif 'bias' in param_name.lower():
                        standard_bounds[param_name] = (0.93, 1.07)
                
                # Затем модифицируем только те, которые нужно ослабить
                # Используем более агрессивные диапазоны для увеличения количества сделок
                custom_base_bounds = standard_bounds.copy()
                
                # Ослабляем в зависимости от того, насколько мало сделок
                if trades_per_month < min_trades_per_month * 0.5:
                    # Очень критическая ситуация - максимально агрессивное ослабление
                    custom_base_bounds['bias'] = (0.80, 1.20)  # Максимально агрессивное ослабление
                    if 'body_atr_threshold' in custom_base_bounds:
                        custom_base_bounds['body_atr_threshold'] = (0.01, 1.0)  # От почти отключенного до максимального
                    if 'atr_phase_mult' in custom_base_bounds:
                        custom_base_bounds['atr_phase_mult'] = (0.05, 2.0)  # Очень широкий диапазон
                    if 'ema_fast_len' in custom_base_bounds:
                        custom_base_bounds['ema_fast_len'] = (3, 150)  # Очень широкий диапазон
                    if 'ema_slow_len' in custom_base_bounds:
                        custom_base_bounds['ema_slow_len'] = (5, 250)  # Очень широкий диапазон
                elif trades_per_month < min_trades_per_month * 0.7:
                    # Критическая ситуация - агрессивное ослабление
                    custom_base_bounds['bias'] = (0.85, 1.15)  # Агрессивное ослабление
                    if 'body_atr_threshold' in custom_base_bounds:
                        custom_base_bounds['body_atr_threshold'] = (0.01, 0.9)  # От почти отключенного
                    if 'atr_phase_mult' in custom_base_bounds:
                        custom_base_bounds['atr_phase_mult'] = (0.1, 1.8)  # Широкий диапазон
                    if 'ema_fast_len' in custom_base_bounds:
                        custom_base_bounds['ema_fast_len'] = (5, 120)  # Широкий диапазон
                    if 'ema_slow_len' in custom_base_bounds:
                        custom_base_bounds['ema_slow_len'] = (10, 200)  # Широкий диапазон
                else:
                    # Умеренное ослабление
                    custom_base_bounds['bias'] = (0.90, 1.10)  # Умеренное агрессивное ослабление
                    if 'body_atr_threshold' in custom_base_bounds:
                        custom_base_bounds['body_atr_threshold'] = (0.01, 0.8)  # От почти отключенного
                    if 'atr_phase_mult' in custom_base_bounds:
                        custom_base_bounds['atr_phase_mult'] = (0.1, 1.5)  # Широкий диапазон
                    if 'ema_fast_len' in custom_base_bounds:
                        custom_base_bounds['ema_fast_len'] = (5, 100)  # Широкий диапазон
                    if 'ema_slow_len' in custom_base_bounds:
                        custom_base_bounds['ema_slow_len'] = (15, 180)  # Широкий диапазон
                
                logger.info(f"[ADAPTIVE-OPT]   📝 Созданы модифицированные базовые диапазоны для итерации {iteration + 1}")
                logger.info(f"[ADAPTIVE-OPT]     bias: {custom_base_bounds.get('bias', 'N/A')}")
                logger.info(f"[ADAPTIVE-OPT]     body_atr_threshold: {custom_base_bounds.get('body_atr_threshold', 'N/A')}")
                logger.info(f"[ADAPTIVE-OPT]     atr_phase_mult: {custom_base_bounds.get('atr_phase_mult', 'N/A')}")
                
                logger.info(f"[ADAPTIVE-OPT]   ⏭️  Переход к итерации {iteration + 1} с ослабленными фильтрами")
                continue
            else:
                logger.info(f"[ADAPTIVE-OPT]   ⚠️  Целевые показатели частично достигнуты. Завершаем оптимизацию.")
                break
        else:
            logger.info(f"[ADAPTIVE-OPT]   ⚠️  Достигнут максимум итераций ({max_iterations}). Завершаем оптимизацию.")
            break
    
    # Проверяем, что у нас есть результаты
    if current_params is None:
        logger.error("[ADAPTIVE-OPT] ❌ КРИТИЧЕСКАЯ ОШИБКА: current_params is None!")
        raise ValueError("[ADAPTIVE-OPT] Не удалось получить результаты оптимизации")
    
    if current_filter_analysis is None:
        logger.warning("[ADAPTIVE-OPT] ⚠️ current_filter_analysis is None, создаем пустой анализ")
        current_filter_analysis = {
            'total_signals': 0,
            'accepted': 0,
            'acceptance_rate': 0,
            'blocked_by_trend': 0,
            'blocked_by_body_atr': 0,
            'blocked_by_atr_phase': 0,
            'blocking_ratio': {},
            'recommendations': [],
        }
    
    # Вычисляем time_span_months для финального лога
    try:
        if len(candles) > 0:
            from datetime import datetime
            if isinstance(candles[-1].time, datetime) and isinstance(candles[0].time, datetime):
                time_span_days = (candles[-1].time - candles[0].time).days
            else:
                time_span_days = max(1, len(candles) // 24)
        else:
            time_span_days = 1
    except Exception:
        time_span_days = max(1, len(candles) // 24)
    
    time_span_months = max(time_span_days / 30.0, 0.1)
    
    logger.info("\n" + "=" * 60)
    logger.info("[ADAPTIVE-OPT] 📊 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ")
    logger.info("=" * 60)
    logger.info(f"[ADAPTIVE-OPT] Использовано итераций: {iteration if 'iteration' in locals() else 0}")
    logger.info(f"[ADAPTIVE-OPT] Финальная прибыль: {current_params.total_profit_pct:.2f}%")
    logger.info(f"[ADAPTIVE-OPT] Финальная просадка: {abs(current_params.max_drawdown_pct):.2f}%")
    logger.info(f"[ADAPTIVE-OPT] Финальное количество сделок в месяц: {current_params.total_trades / time_span_months:.1f}")
    
    return current_params, current_generations_data, current_filter_analysis

