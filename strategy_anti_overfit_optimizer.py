#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль для автоматической оптимизации стратегии с защитой от переобучения
Автоматически перебирает параметры до получения прибыльной стратегии на валидации
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from strategy_optimizer import StrategyOptimizer, AdaptiveStrategy, OptimizedParams
from strategies_backtest import Candle, BacktestResult, backtest_strategy
from examples.strategies.breakout_strategy import BreakoutStrategy
import logging
import random

logger = logging.getLogger(__name__)


@dataclass
class OptimizationAttempt:
    """Попытка оптимизации"""
    attempt_number: int
    params: Dict[str, Any]
    train_profit: float
    val_profit: float
    overfitting_score: float  # Разница между train и val
    success: bool  # val_profit > 0 и overfitting_score < threshold


def create_anti_overfit_params(base_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Создает параметры оптимизации с защитой от переобучения
    
    Args:
        base_params: базовые параметры (если есть)
    
    Returns:
        Параметры оптимизации
    """
    params = {
        'population_size': 30,  # Меньше популяция для более быстрой сходимости
        'generations': 15,  # Меньше поколений
        'validation_split': 0.3,  # Больше данных для валидации (30%)
        'min_trades_per_month': 15,  # Меньше требований к количеству сделок
        'overfitting_penalty_weight': 0.7,  # Больший штраф за переобучение
    }
    
    if base_params:
        params.update(base_params)
    
    return params


def narrow_parameter_ranges(attempt: int) -> Dict[str, Tuple[float, float]]:
    """
    Сужает диапазоны параметров на основе попытки
    
    Args:
        attempt: номер попытки
    
    Returns:
        Словарь с суженными диапазонами
    """
    # Базовые диапазоны
    ranges = {
        'ema_fast_len': (10, 50),
        'ema_slow_len': (30, 120),
        'range_len': (2, 10),
        'atr_len': (5, 30),
        'sl_atr': (0.8, 3.0),
        'tp_r': (1.2, 4.0),
        'body_atr_threshold': (0.1, 1.0),
        'atr_phase_len': (3, 15),
        'atr_phase_mult': (0.7, 1.5),
        'bias': (0.93, 1.07),  # Широкий диапазон для трендового фильтра
        'volume_ma_len': (10, 30),
        'volume_mult': (1.0, 2.5),
        'use_volume_filter': True,
        'use_fakeout_protection': True,
        'adx_len': (10, 20),
        'adx_threshold': (15.0, 35.0),
        'use_adx_filter': True,
        'trailing_stop_activation': (1.0, 3.0),
        'trailing_stop_distance': (0.3, 0.7),
        'use_trailing_stop': True,
    }
    
    # С каждой попыткой сужаем диапазоны к более консервативным значениям
    if attempt >= 2:
        # Более консервативные диапазоны
        ranges['sl_atr'] = (1.0, 2.5)  # Меньше риск
        ranges['tp_r'] = (1.5, 3.5)  # Более реалистичные цели
        ranges['body_atr_threshold'] = (0.01, 0.8)  # От почти отключенного до строгого
        ranges['atr_phase_mult'] = (0.1, 1.5)  # Широкий диапазон
    
    if attempt >= 3:
        # Еще более консервативные
        ranges['ema_fast_len'] = (15, 40)
        ranges['ema_slow_len'] = (50, 100)
        ranges['sl_atr'] = (1.2, 2.0)
        ranges['tp_r'] = (1.8, 2.5)
    
    return ranges


def auto_optimize_until_profitable(
    figi: str,
    candles: List[Candle],
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    max_attempts: int = 5,
    min_val_profit: float = 1.0,
    max_overfitting_ratio: float = 0.5,  # val должна быть >= 50% от train
) -> Tuple[Optional[AdaptiveStrategy], List[OptimizationAttempt]]:
    """
    Автоматически оптимизирует стратегию до получения прибыльного результата на валидации
    
    Args:
        figi: FIGI инструмента
        candles: свечи для оптимизации
        initial_balance: начальный баланс
        commission: комиссия
        max_attempts: максимальное количество попыток
        min_val_profit: минимальная прибыль на валидации
        max_overfitting_ratio: максимальное соотношение val/train (0.5 = val >= 50% от train)
    
    Returns:
        Tuple[оптимальная стратегия, список попыток]
    """
    attempts = []
    
    # Разделяем данные на train и validation
    total_len = len(candles)
    val_split = 0.3  # 30% для валидации
    split_idx = int(total_len * (1 - val_split))
    
    train_candles = candles[:split_idx]
    val_candles = candles[split_idx:]
    
    logger.info(f"Автоматическая оптимизация: train={len(train_candles)}, val={len(val_candles)}")
    
    for attempt in range(1, max_attempts + 1):
        logger.info(f"Попытка {attempt}/{max_attempts}")
        
        # Создаем оптимизатор с защитой от переобучения
        opt_params = create_anti_overfit_params({
            'validation_split': val_split,
            'overfitting_penalty_weight': 0.7 + (attempt - 1) * 0.1,  # Увеличиваем штраф с каждой попыткой
        })
        
        optimizer = StrategyOptimizer(
            candles=train_candles,
            initial_balance=initial_balance,
            commission=commission,
            validation_split=0.0,  # Не используем встроенную валидацию, делаем вручную
        )
        
        # Оптимизируем стратегию
        try:
            logger.info(f"[ANTI-OVERFIT] Вызов optimize_genetic (попытка {attempt})")
            logger.info(f"[ANTI-OVERFIT]   optimizer type: {type(optimizer)}")
            logger.info(f"[ANTI-OVERFIT]   optimizer.optimize_genetic type: {type(optimizer.optimize_genetic)}")
            
            # Проверяем, что optimize_genetic - это метод
            if not hasattr(optimizer, 'optimize_genetic'):
                logger.error(f"[ANTI-OVERFIT] ❌ optimizer не имеет метода optimize_genetic!")
                raise AttributeError("optimizer не имеет метода optimize_genetic")
            
            result = optimizer.optimize_genetic(
                strategy_class=BreakoutStrategy,
                population_size=opt_params['population_size'],
                generations=opt_params['generations'],
                mutation_rate=0.1,
            )
            
            logger.info(f"[ANTI-OVERFIT] optimize_genetic вернул: type={type(result)}, isinstance(tuple)={isinstance(result, tuple)}")
            
            # КРИТИЧЕСКАЯ ПРОВЕРКА: если результат - это bool, это ошибка!
            if isinstance(result, bool):
                logger.error(f"[ANTI-OVERFIT] ❌ КРИТИЧЕСКАЯ ОШИБКА: optimize_genetic вернул bool вместо кортежа!")
                logger.error(f"[ANTI-OVERFIT]   result = {result} (type: {type(result)})")
                logger.error(f"[ANTI-OVERFIT]   Это может означать, что optimize_genetic не вернул результат правильно")
                raise ValueError(f"optimize_genetic вернул bool ({result}) вместо кортежа (OptimizedParams, Optional[List[GenerationData]])")
            
            # Проверяем, что результат - это кортеж
            if not isinstance(result, tuple):
                logger.error(f"[ANTI-OVERFIT] ❌ КРИТИЧЕСКАЯ ОШИБКА: optimize_genetic вернул не кортеж!")
                logger.error(f"[ANTI-OVERFIT]   type(result) = {type(result)}")
                logger.error(f"[ANTI-OVERFIT]   result = {result}")
                logger.error(f"[ANTI-OVERFIT]   result.__class__ = {result.__class__}")
                logger.error(f"[ANTI-OVERFIT]   result.__class__.__mro__ = {result.__class__.__mro__ if hasattr(result, '__class__') else 'N/A'}")
                raise ValueError(f"optimize_genetic вернул неожиданный результат: {type(result)} = {result}")
            
            if len(result) < 2:
                logger.error(f"[ANTI-OVERFIT] ❌ КРИТИЧЕСКАЯ ОШИБКА: optimize_genetic вернул кортеж с недостаточным количеством элементов!")
                logger.error(f"[ANTI-OVERFIT]   len(result) = {len(result)}")
                logger.error(f"[ANTI-OVERFIT]   result = {result}")
                raise ValueError(f"optimize_genetic вернул кортеж с недостаточным количеством элементов: {len(result)}")
            
            # Дополнительная проверка перед распаковкой
            try:
                optimized_params, _ = result
            except (ValueError, TypeError) as unpack_error:
                logger.error(f"[ANTI-OVERFIT] ❌ ОШИБКА при распаковке результата!")
                logger.error(f"[ANTI-OVERFIT]   type(result) = {type(result)}")
                logger.error(f"[ANTI-OVERFIT]   result = {result}")
                logger.error(f"[ANTI-OVERFIT]   isinstance(result, tuple) = {isinstance(result, tuple)}")
                logger.error(f"[ANTI-OVERFIT]   isinstance(result, bool) = {isinstance(result, bool)}")
                logger.error(f"[ANTI-OVERFIT]   len(result) = {len(result) if hasattr(result, '__len__') else 'N/A'}")
                logger.error(f"[ANTI-OVERFIT]   unpack_error: {unpack_error}")
                raise ValueError(f"Ошибка распаковки результата optimize_genetic: {unpack_error}. result={result}, type={type(result)}")
            logger.info(f"[ANTI-OVERFIT] ✅ Успешно распакован результат: optimized_params={type(optimized_params)}")
            
            # Создаем стратегию с оптимизированными параметрами
            strategy_params = {
                'ema_fast_len': int(getattr(optimized_params, 'ema_fast_len', getattr(optimized_params, 'kama_len', 20))),
                'ema_slow_len': int(getattr(optimized_params, 'ema_slow_len', getattr(optimized_params, 'kama_slow', 50))),
                'range_len': int(getattr(optimized_params, 'range_len', 3)),
                'atr_len': optimized_params.atr_len,
                'sl_atr': float(getattr(optimized_params, 'sl_atr', getattr(optimized_params, 'atr_sl_mult', getattr(optimized_params, 'entry_mult', 1.0)))),
                'tp_r': float(getattr(optimized_params, 'tp_r', getattr(optimized_params, 'exit_mult', 1.8))),
                'body_atr_threshold': float(getattr(optimized_params, 'body_atr_threshold', getattr(optimized_params, 'body_atr_mult', 0.5))),
                'atr_phase_len': optimized_params.atr_phase_len,
                'atr_phase_mult': optimized_params.atr_phase_mult,
                'bias': float(getattr(optimized_params, 'bias', 1.0)),
            }
            
            logger.info(f"[ANTI-OVERFIT] Попытка {attempt}: Создание стратегии с параметрами:")
            logger.info(f"[ANTI-OVERFIT]   ema_fast_len={strategy_params['ema_fast_len']}, ema_slow_len={strategy_params['ema_slow_len']}")
            logger.info(f"[ANTI-OVERFIT]   sl_atr={strategy_params['sl_atr']}, tp_r={strategy_params['tp_r']}")
            logger.info(f"[ANTI-OVERFIT]   body_atr_threshold={strategy_params['body_atr_threshold']}, atr_phase_mult={strategy_params['atr_phase_mult']}")
            logger.info(f"[ANTI-OVERFIT]   bias={strategy_params['bias']}")
            
            try:
                strategy = BreakoutStrategy(**strategy_params)
                logger.info(f"[ANTI-OVERFIT] ✅ Стратегия успешно создана")
            except Exception as e:
                logger.error(f"[ANTI-OVERFIT] ❌ Ошибка создания стратегии: {e}")
                raise
            
            # Проверяем генерацию сигналов перед бэктестом
            try:
                signals, filter_stats = strategy.get_signals(train_candles)
                logger.info(f"[ANTI-OVERFIT] Попытка {attempt}: Сгенерировано {len(signals)} сигналов на train данных")
                if len(signals) == 0:
                    logger.warning(f"[ANTI-OVERFIT] ⚠️ На попытке {attempt} стратегия не сгенерировала ни одного сигнала!")
                    if filter_stats:
                        logger.warning(f"[ANTI-OVERFIT] Статистика фильтров: {filter_stats}")
            except Exception as e:
                logger.error(f"[ANTI-OVERFIT] Ошибка при генерации сигналов: {e}")
            
            # Тестируем на train
            train_result = backtest_strategy(
                candles=train_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            # Тестируем на validation
            val_result = backtest_strategy(
                candles=val_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            train_profit = train_result.total_profit_pct
            val_profit = val_result.total_profit_pct
            train_trades = train_result.total_trades
            val_trades = val_result.total_trades
            
            # Вычисляем score переобучения
            if train_profit > 0:
                overfitting_ratio = val_profit / train_profit if train_profit > 0 else 0.0
            else:
                overfitting_ratio = 1.0 if val_profit > 0 else 0.0
            
            overfitting_score = abs(train_profit - val_profit)
            
            # Проверяем успех
            success = (
                val_profit >= min_val_profit and
                overfitting_ratio >= max_overfitting_ratio and
                train_profit > 0  # Train тоже должен быть прибыльным
            )
            
            attempt_data = OptimizationAttempt(
                attempt_number=attempt,
                params=strategy_params,
                train_profit=train_profit,
                val_profit=val_profit,
                overfitting_score=overfitting_score,
                success=success,
            )
            attempts.append(attempt_data)
            
            logger.info(f"[ANTI-OVERFIT] Попытка {attempt}: train={train_profit:.2f}% (сделок: {train_trades}), val={val_profit:.2f}% (сделок: {val_trades}), ratio={overfitting_ratio:.2f}, success={success}")
            
            # Если сделок нет, логируем параметры стратегии
            if train_trades == 0 and val_trades == 0:
                logger.warning(f"[ANTI-OVERFIT] ⚠️ ВНИМАНИЕ: На попытке {attempt} стратегия не сгенерировала ни одной сделки!")
                logger.warning(f"[ANTI-OVERFIT] Параметры стратегии: {strategy_params}")
                logger.warning(f"[ANTI-OVERFIT] Количество свечей: train={len(train_candles)}, val={len(val_candles)}")
            
            # Если успешно - создаем и возвращаем стратегию
            if success:
                logger.info(f"✅ Успех на попытке {attempt}!")
                
                # Создаем AdaptiveStrategy
                new_params = OptimizedParams(
                    kama_len=strategy_params['ema_fast_len'],
                    kama_fast=2,
                    kama_slow=strategy_params['ema_slow_len'],
                    entry_mult=strategy_params['sl_atr'],
                    exit_mult=strategy_params['tp_r'],
                    atr_len=strategy_params['atr_len'],
                    atr_sl_mult=strategy_params['sl_atr'],
                    atr_phase_len=strategy_params['atr_phase_len'],
                    atr_phase_mult=strategy_params['atr_phase_mult'],
                    body_atr_mult=strategy_params['body_atr_threshold'],
                    fitness_score=val_result.sharpe_ratio * 10,
                    total_profit_pct=val_profit,  # Используем val_profit как основной показатель
                    sharpe_ratio=val_result.sharpe_ratio,
                    max_drawdown_pct=val_result.max_drawdown_pct,
                    win_rate=val_result.win_rate,
                    total_trades=val_result.total_trades,
                )
                
                adaptive_strategy = AdaptiveStrategy(
                    figi=figi,
                    optimized_params=new_params,
                    retrain_period_days=30,
                    strategy_class=BreakoutStrategy,
                )
                
                return adaptive_strategy, attempts
            
        except Exception as e:
            logger.error(f"Ошибка на попытке {attempt}: {e}")
            attempts.append(OptimizationAttempt(
                attempt_number=attempt,
                params={},
                train_profit=0.0,
                val_profit=0.0,
                overfitting_score=0.0,
                success=False,
            ))
            continue
    
    # Если все попытки неудачны
    logger.warning(f"Не удалось получить прибыльную стратегию за {max_attempts} попыток")
    return None, attempts

