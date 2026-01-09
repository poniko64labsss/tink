#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль для оптимизации стратегии на нескольких таймфреймах (H1 и H4)
Автоматически выбирает лучший таймфрейм и дает рекомендации
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from strategy_optimizer import StrategyOptimizer, AdaptiveStrategy, OptimizedParams, save_optimized_strategy
from strategies_backtest import Candle, BacktestResult, backtest_strategy
from examples.strategies.breakout_strategy import BreakoutStrategy
from tinkoff.invest import CandleInterval
from tinkoff.invest.utils import quotation_to_decimal, now
from datetime import timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class TimeframeResult:
    """Результат оптимизации на одном таймфрейме"""
    timeframe: str  # 'H1' или 'H4'
    interval: CandleInterval
    strategy: Optional[AdaptiveStrategy]
    train_profit: float
    val_profit: float
    train_sharpe: float
    val_sharpe: float
    train_trades: int
    val_trades: int
    overfitting_score: float  # Разница между train и val
    fitness_score: float  # Комплексная оценка
    success: bool  # val_profit > 0 и overfitting_score < threshold


def optimize_on_timeframe(
    figi: str,
    client,
    timeframe: str,
    interval: CandleInterval,
    years: float,
    initial_balance: float,
    commission: float,
    population_size: int = 30,
    generations: int = 15,
) -> TimeframeResult:
    """
    Оптимизирует стратегию на одном таймфрейме
    
    Args:
        figi: FIGI инструмента
        client: клиент Tinkoff API
        timeframe: название таймфрейма ('H1' или 'H4')
        interval: интервал свечей
        years: количество лет истории
        initial_balance: начальный баланс
        commission: комиссия
        population_size: размер популяции GA
        generations: количество поколений GA
    
    Returns:
        Результат оптимизации на таймфрейме
    """
    logger.info(f"Оптимизация на таймфрейме {timeframe}")
    
    # Загружаем свечи
    to_date = now()
    from_date = to_date - timedelta(days=years * 365)
    
    all_candles = []
    current_from = from_date
    
    # Лимиты API на один запрос: hour = 7 дней, day = 365 дней
    max_chunk_days = 7 if interval == CandleInterval.CANDLE_INTERVAL_HOUR else 365
    
    while current_from < to_date:
        current_to = min(current_from + timedelta(days=max_chunk_days), to_date)
        
        try:
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=current_from,
                to=current_to,
                interval=interval
            )
            
            if candles_response.candles:
                all_candles.extend(candles_response.candles)
        except Exception as e:
            logger.error(f"Ошибка при загрузке свечей для {timeframe}: {e}")
            break
        
        current_from = current_to
    
    if len(all_candles) < 100:
        logger.warning(f"Недостаточно данных для {timeframe}: {len(all_candles)} свечей")
        return TimeframeResult(
            timeframe=timeframe,
            interval=interval,
            strategy=None,
            train_profit=0.0,
            val_profit=0.0,
            train_sharpe=0.0,
            val_sharpe=0.0,
            train_trades=0,
            val_trades=0,
            overfitting_score=0.0,
            fitness_score=0.0,
            success=False,
        )
    
    # Конвертируем в формат для бэктестинга
    from strategies_backtest import Candle as BacktestCandle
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
    
    # Разделяем на train и validation
    validation_split = 0.3
    split_idx = int(len(backtest_candles) * (1 - validation_split))
    train_candles = backtest_candles[:split_idx]
    val_candles = backtest_candles[split_idx:]
    
    # Создаем оптимизатор
    optimizer = StrategyOptimizer(
        candles=train_candles,
        initial_balance=initial_balance,
        commission=commission,
        validation_split=0.0,  # Валидацию делаем вручную
    )
    
    try:
        # Оптимизируем
        optimized_params, _ = optimizer.optimize_genetic(
            strategy_class=BreakoutStrategy,
            population_size=population_size,
            generations=generations,
            mutation_rate=0.1,
        )
        
        # Создаем стратегию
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
        
        strategy = BreakoutStrategy(**strategy_params)
        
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
        train_sharpe = train_result.sharpe_ratio
        val_sharpe = val_result.sharpe_ratio
        
        # Вычисляем score переобучения
        overfitting_score = abs(train_profit - val_profit)
        if train_profit > 0:
            overfitting_ratio = val_profit / train_profit if train_profit > 0 else 0.0
        else:
            overfitting_ratio = 1.0 if val_profit > 0 else 0.0
        
        # Комплексная оценка (учитывает прибыль, sharpe, переобучение)
        fitness_score = (
            val_profit * 0.5 +  # 50% - прибыль на валидации
            val_sharpe * 10 * 0.3 +  # 30% - sharpe на валидации
            (1.0 - overfitting_score / max(abs(train_profit), 1.0)) * 20 * 0.2  # 20% - отсутствие переобучения
        )
        
        # Успех: val прибыльна и переобучение не критично
        success = (
            val_profit >= 1.0 and
            overfitting_ratio >= 0.5 and
            train_profit > 0
        )
        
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
            fitness_score=fitness_score,
            total_profit_pct=val_profit,  # Используем val_profit как основной показатель
            sharpe_ratio=val_sharpe,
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
        
        # Сохраняем информацию о таймфрейме в стратегии
        # Добавляем в name или создаем отдельное поле
        if not hasattr(adaptive_strategy, 'timeframe'):
            adaptive_strategy.timeframe = timeframe
        
        return TimeframeResult(
            timeframe=timeframe,
            interval=interval,
            strategy=adaptive_strategy,
            train_profit=train_profit,
            val_profit=val_profit,
            train_sharpe=train_sharpe,
            val_sharpe=val_sharpe,
            train_trades=train_result.total_trades,
            val_trades=val_result.total_trades,
            overfitting_score=overfitting_score,
            fitness_score=fitness_score,
            success=success,
        )
        
    except Exception as e:
        logger.error(f"Ошибка оптимизации на {timeframe}: {e}")
        return TimeframeResult(
            timeframe=timeframe,
            interval=interval,
            strategy=None,
            train_profit=0.0,
            val_profit=0.0,
            train_sharpe=0.0,
            val_sharpe=0.0,
            train_trades=0,
            val_trades=0,
            overfitting_score=0.0,
            fitness_score=0.0,
            success=False,
        )


def optimize_multi_timeframe(
    figi: str,
    client,
    years: float = 1.0,
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    population_size: int = 30,
    generations: int = 15,
) -> Tuple[Optional[AdaptiveStrategy], List[TimeframeResult], str]:
    """
    Оптимизирует стратегию на H1 и H4, выбирает лучший таймфрейм
    
    Args:
        figi: FIGI инструмента
        client: клиент Tinkoff API
        years: количество лет истории
        initial_balance: начальный баланс
        commission: комиссия
        population_size: размер популяции GA
        generations: количество поколений GA
    
    Returns:
        Tuple[лучшая стратегия, результаты по таймфреймам, рекомендация]
    """
    from tinkoff.invest import CandleInterval
    
    results = []
    
    # Оптимизируем на H1
    logger.info("Начинаем оптимизацию на H1")
    h1_result = optimize_on_timeframe(
        figi=figi,
        client=client,
        timeframe='H1',
        interval=CandleInterval.CANDLE_INTERVAL_HOUR,
        years=years,
        initial_balance=initial_balance,
        commission=commission,
        population_size=population_size,
        generations=generations,
    )
    results.append(h1_result)
    
    # Оптимизируем на H4 (агрегируем часовые свечи в 4-часовые)
    logger.info("Начинаем оптимизацию на H4 (агрегация часовых свечей)")
    # Загружаем часовые свечи и агрегируем в 4-часовые
    h4_from_date = now() - timedelta(days=years * 365)
    h4_to_date = now()
    h4_candles = []
    
    # Загружаем часовые свечи для агрегации
    # Для интервала HOUR максимальный период = 364 дня (API может не принимать 365)
    max_chunk_days_h1 = 364
    h1_candles_raw = []
    current_from = h4_from_date
    while current_from < h4_to_date:
        current_to = min(current_from + timedelta(days=max_chunk_days_h1), h4_to_date)
        try:
            candles_response = client.market_data.get_candles(
                instrument_id=figi,
                from_=current_from,
                to=current_to,
                interval=CandleInterval.CANDLE_INTERVAL_HOUR
            )
            if candles_response.candles:
                h1_candles_raw.extend(candles_response.candles)
        except Exception as e:
            logger.error(f"Ошибка при загрузке свечей для H4: {e}")
            break
        current_from = current_to
    
    # Агрегируем часовые свечи в 4-часовые
    if len(h1_candles_raw) >= 4:
        h1_candles = []
        for candle in h1_candles_raw:
            h1_candles.append(BacktestCandle(
                time=candle.time,
                open=float(quotation_to_decimal(candle.open)),
                high=float(quotation_to_decimal(candle.high)),
                low=float(quotation_to_decimal(candle.low)),
                close=float(quotation_to_decimal(candle.close)),
                volume=candle.volume,
            ))
        
        # Агрегируем каждые 4 свечи в одну 4-часовую
        for i in range(0, len(h1_candles), 4):
            if i + 4 <= len(h1_candles):
                group = h1_candles[i:i+4]
                h4_candle = BacktestCandle(
                    time=group[0].time,
                    open=group[0].open,
                    high=max(c.high for c in group),
                    low=min(c.low for c in group),
                    close=group[-1].close,
                    volume=sum(c.volume for c in group),
                )
                h4_candles.append(h4_candle)
    
    if len(h4_candles) >= 100:
        # Разделяем на train и validation
        validation_split = 0.3
        split_idx = int(len(h4_candles) * (1 - validation_split))
        train_candles = h4_candles[:split_idx]
        val_candles = h4_candles[split_idx:]
        
        # Создаем оптимизатор
        optimizer = StrategyOptimizer(
            candles=train_candles,
            initial_balance=initial_balance,
            commission=commission,
            validation_split=0.0,
        )
        
        try:
            # Оптимизируем
            optimized_params, _ = optimizer.optimize_genetic(
                strategy_class=BreakoutStrategy,
                population_size=population_size,
                generations=generations,
                mutation_rate=0.1,
            )
            
            # Создаем стратегию и тестируем (аналогично H1)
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
            
            strategy = BreakoutStrategy(**strategy_params)
            
            train_result = backtest_strategy(
                candles=train_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            val_result = backtest_strategy(
                candles=val_candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            train_profit = train_result.total_profit_pct
            val_profit = val_result.total_profit_pct
            train_sharpe = train_result.sharpe_ratio
            val_sharpe = val_result.sharpe_ratio
            
            overfitting_score = abs(train_profit - val_profit)
            if train_profit > 0:
                overfitting_ratio = val_profit / train_profit if train_profit > 0 else 0.0
            else:
                overfitting_ratio = 1.0 if val_profit > 0 else 0.0
            
            fitness_score = (
                val_profit * 0.5 +
                val_sharpe * 10 * 0.3 +
                (1.0 - overfitting_score / max(abs(train_profit), 1.0)) * 20 * 0.2
            )
            
            success = (
                val_profit >= 1.0 and
                overfitting_ratio >= 0.5 and
                train_profit > 0
            )
            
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
                fitness_score=fitness_score,
                total_profit_pct=val_profit,
                sharpe_ratio=val_sharpe,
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
            adaptive_strategy.timeframe = 'H4'
            
            h4_result = TimeframeResult(
                timeframe='H4',
                interval=CandleInterval.CANDLE_INTERVAL_HOUR,  # Используем HOUR, но свечи агрегированы
                strategy=adaptive_strategy,
                train_profit=train_profit,
                val_profit=val_profit,
                train_sharpe=train_sharpe,
                val_sharpe=val_sharpe,
                train_trades=train_result.total_trades,
                val_trades=val_result.total_trades,
                overfitting_score=overfitting_score,
                fitness_score=fitness_score,
                success=success,
            )
        except Exception as e:
            logger.error(f"Ошибка оптимизации на H4: {e}")
            h4_result = TimeframeResult(
                timeframe='H4',
                interval=CandleInterval.CANDLE_INTERVAL_HOUR,
                strategy=None,
                train_profit=0.0,
                val_profit=0.0,
                train_sharpe=0.0,
                val_sharpe=0.0,
                train_trades=0,
                val_trades=0,
                overfitting_score=0.0,
                fitness_score=0.0,
                success=False,
            )
    else:
        logger.warning(f"Недостаточно данных для H4: {len(h4_candles)} свечей")
        h4_result = TimeframeResult(
            timeframe='H4',
            interval=CandleInterval.CANDLE_INTERVAL_HOUR,
            strategy=None,
            train_profit=0.0,
            val_profit=0.0,
            train_sharpe=0.0,
            val_sharpe=0.0,
            train_trades=0,
            val_trades=0,
            overfitting_score=0.0,
            fitness_score=0.0,
            success=False,
        )
    
    results.append(h4_result)
    
    # Выбираем лучший результат
    best_result = None
    best_fitness = float('-inf')
    
    for result in results:
        if result.success and result.fitness_score > best_fitness:
            best_fitness = result.fitness_score
            best_result = result
    
    # Если нет успешных результатов, выбираем по fitness_score
    if not best_result:
        for result in results:
            if result.strategy and result.fitness_score > best_fitness:
                best_fitness = result.fitness_score
                best_result = result
    
    # Формируем рекомендацию
    recommendation = ""
    if best_result:
        recommendation = f"Рекомендуется тестировать на таймфрейме {best_result.timeframe}.\n"
        recommendation += f"Результаты на {best_result.timeframe}: прибыль {best_result.val_profit:.2f}%, Sharpe {best_result.val_sharpe:.2f}, сделок {best_result.val_trades}.\n"
        
        # Сравниваем с другим таймфреймом
        other_result = h4_result if best_result.timeframe == 'H1' else h1_result
        if other_result.strategy:
            recommendation += f"Сравнение: на {other_result.timeframe} прибыль {other_result.val_profit:.2f}%, Sharpe {other_result.val_sharpe:.2f}, сделок {other_result.val_trades}.\n"
            
            if best_result.val_profit > other_result.val_profit * 1.2:
                recommendation += f"{best_result.timeframe} показывает значительно лучшие результаты (+{(best_result.val_profit - other_result.val_profit):.2f}%)."
            elif best_result.val_profit > other_result.val_profit:
                recommendation += f"{best_result.timeframe} показывает немного лучшие результаты (+{(best_result.val_profit - other_result.val_profit):.2f}%)."
            else:
                recommendation += f"Оба таймфрейма показывают схожие результаты. {best_result.timeframe} выбран по комплексной оценке."
    else:
        recommendation = "Не удалось получить прибыльные результаты ни на одном таймфрейме. Рекомендуется проверить параметры оптимизации."
    
    return best_result.strategy if best_result else None, results, recommendation

