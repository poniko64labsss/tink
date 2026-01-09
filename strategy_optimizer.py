#!/usr/bin/env python3
"""
Модуль для оптимизации и обучения торговых стратегий
"""
import numpy as np
from decimal import Decimal
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import json
import logging
from strategies_backtest import backtest_strategy, Candle, BacktestResult
from typing import Type, Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class GenerationData:
    """Данные одного поколения GA"""
    generation: int
    best_fitness: float
    avg_fitness: float
    best_params: Dict[str, Any]
    best_equity_curve: List[float]
    population_stats: Dict[str, float]  # min, max, std fitness


@dataclass
class OptimizedParams:
    """Оптимизированные параметры стратегии BreakoutStrategy"""
    # Основные параметры BreakoutStrategy
    ema_fast_len: int  # Быстрая EMA (было kama_len)
    ema_slow_len: int  # Медленная EMA (было kama_slow)
    range_len: int  # Длина диапазона для пробоя
    atr_len: int  # Длина ATR
    sl_atr: float  # Стоп-лосс в ATR (было atr_sl_mult)
    tp_r: float  # Тейк-профит в R (было exit_mult)
    body_atr_threshold: float  # Порог Body/ATR (было body_atr_mult)
    atr_phase_len: int  # Длина фазы ATR
    atr_phase_mult: float  # Множитель фазы ATR
    bias: float  # Смещение для трендового фильтра
    # Метрики
    fitness_score: float  # Оценка качества (например, Sharpe Ratio * profit_pct)
    total_profit_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    total_trades: int


class StrategyOptimizer:
    """
    Оптимизатор параметров стратегии на исторических данных
    """
    
    def __init__(
        self,
        candles: List[Candle],
        initial_balance: float = 100000.0,
        commission: float = 0.05,
        validation_split: float = 0.2,
    ):
        """
        Args:
            candles: список свечей для обучения
            initial_balance: начальный баланс
            commission: комиссия в процентах
            validation_split: доля данных для валидации (0.0 - 1.0). 
                             0.0 = нет валидации, вся история для обучения
        """
        self.candles = candles
        self.initial_balance = initial_balance
        self.commission = commission
        self.validation_split = validation_split
        
        # Разбиваем данные на обучающую и валидационную выборки
        if validation_split > 0.0:
            split_index = int(len(candles) * (1 - validation_split))
            self.train_candles = candles[:split_index]
            self.val_candles = candles[split_index:]
            
            # Логируем размеры выборок для диагностики
            logger.info(f"[ERR-OPT-001] Разделение данных: всего {len(candles)} свечей, train={len(self.train_candles)}, val={len(self.val_candles)}")
            
            # Проверяем минимальный размер валидационной выборки
            min_val_size = 100  # Минимум для расчета индикаторов
            if len(self.val_candles) < min_val_size:
                logger.warning(f"[ERR-OPT-001] Валидационная выборка слишком мала: {len(self.val_candles)} свечей. Рекомендуется минимум {min_val_size} свечей.")
        else:
            # Нет валидации - вся история для обучения
            self.train_candles = candles
            self.val_candles = []
            logger.info(f"[ERR-OPT-001] Валидация отключена, все {len(candles)} свечей для обучения")
    
    def fitness(self, metrics: Dict[str, Any]) -> float:
        """
        Простая фитнес-функция с явными штрафами
        
        Целевые показатели:
        - Сделок ≥20/мес
        - Просадка ≤20%
        - Винрейт ≥50%
        
        Args:
            metrics: словарь с метриками {
                "profit": float - прибыль в процентах,
                "trades": int - количество сделок,
                "winrate": float - процент выигрышных сделок,
                "max_drawdown": float - максимальная просадка в процентах (отрицательное значение)
            }
        
        Returns:
            фитнес-функция = profit - penalty
        """
        penalty = 0.0
        
        # Штраф за недостаточное количество сделок (< 20)
        if metrics.get("trades", 0) < 20:
            penalty += 100
        
        # Штраф за низкий винрейт (< 50%)
        if metrics.get("winrate", 0) < 50:
            penalty += 50
        
        # Штраф за просадку > 20% (max_drawdown отрицательное значение, поэтому сравниваем с -20)
        if metrics.get("max_drawdown", 0) < -20:
            penalty += 100
        
        profit = metrics.get("profit", 0.0)
        return profit - penalty
    
    def calculate_fitness(
        self,
        result: BacktestResult,
        min_trades_per_month: int = 20,
        max_trades_per_month: int = 60,
        penalty_low_trades: float = 0.8,
        penalty_high_trades: float = 0.5,
        val_result: Optional[BacktestResult] = None,
        overfitting_penalty_weight: float = 0.5,
        use_simple_fitness: bool = True,  # НОВЫЙ ПАРАМЕТР: использовать простую фитнес-функцию (True по умолчанию)
    ) -> float:
        """
        Рассчитать составную целевую функцию для оценки качества стратегии
        
        Если use_simple_fitness=True, используется простая функция:
        fitness = profit - penalty
        penalty = 100 (если trades < 20) + 50 (если winrate < 50) + 100 (если max_drawdown > 20)
        
        Иначе используется сложная функция:
        Формула: PF × (1 − DD%) × sqrt(TradeCount)
        
        Args:
            result: результат бэктеста
            min_trades_per_month: минимальное количество сделок в месяц (по умолчанию 20)
            max_trades_per_month: максимальное количество сделок в месяц (по умолчанию 60)
            penalty_low_trades: штраф за малое количество сделок (0.0 - 1.0)
            penalty_high_trades: штраф за большое количество сделок (0.0 - 1.0)
            use_simple_fitness: использовать простую фитнес-функцию (по умолчанию False)
        
        Returns:
            оценка фитнеса
        """
        # Если включена простая фитнес-функция, используем её
        if use_simple_fitness:
            # Подготавливаем метрики для простой функции
            metrics = {
                "profit": result.total_profit_pct,
                "trades": result.total_trades,
                "winrate": result.win_rate,  # WinRate уже в процентах (например, 50.0 = 50%)
                "max_drawdown": result.max_drawdown_pct,  # Уже отрицательное значение (например, -15.0)
            }
            fitness_score = self.fitness(metrics)
            logger.debug(f"[FITNESS] Простая функция: profit={metrics['profit']:.2f}%, trades={metrics['trades']}, "
                        f"winrate={metrics['winrate']:.2f}%, drawdown={metrics['max_drawdown']:.2f}%, "
                        f"fitness={fitness_score:.2f}")
            return fitness_score
        
        # Получаем базовые метрики для составной целевой функции
        profit_factor = result.profit_factor if result.profit_factor > 0 else 0.01
        drawdown_pct = abs(result.max_drawdown_pct) / 100.0  # 0.0 - 1.0
        trade_count = result.total_trades
        win_rate = result.win_rate
        
        # МЯГКИЕ ОГРАНИЧЕНИЯ - штрафуем вместо полного отсева
        # Это позволяет GA найти решение даже если начальные параметры плохие
        
        penalty_multiplier = 1.0
        
        # 1. PF < 1.0 - убыточная стратегия (сильный штраф)
        if profit_factor < 1.0:
            penalty_multiplier *= 0.3  # -70% штраф
        elif profit_factor < 1.1:
            penalty_multiplier *= 0.7  # -30% штраф
        
        # 2. DD > 40% - слишком большая просадка (сильный штраф)
        if result.max_drawdown_pct < -40.0:
            penalty_multiplier *= 0.5  # -50% штраф
        elif result.max_drawdown_pct < -30.0:
            penalty_multiplier *= 0.8  # -20% штраф
        
        # 3. Сделок < 5/мес - слишком мало (мягкий штраф)
        if len(self.train_candles) > 0:
            time_span_days = (self.train_candles[-1].time - self.train_candles[0].time).days
            time_span_months = max(time_span_days / 30.0, 0.1)
            trades_per_month = trade_count / time_span_months
            if trades_per_month < 5:
                penalty_multiplier *= 0.5  # -50% штраф за очень мало сделок
            elif trades_per_month < min_trades_per_month:
                # Линейный штраф от 5 до min_trades_per_month
                ratio = trades_per_month / min_trades_per_month
                penalty_multiplier *= (0.5 + 0.5 * ratio)  # от -50% до 0%
        
        # 4. WinRate < 30% - очень низкий (мягкий штраф)
        if win_rate < 30.0:
            penalty_multiplier *= 0.6  # -40% штраф
        elif win_rate < 35.0:
            penalty_multiplier *= 0.85  # -15% штраф
        
        # Если стратегия совсем плохая (все штрафы), возвращаем минимальный fitness
        if penalty_multiplier < 0.1:
            return 0.01  # Минимальный ненулевой fitness чтобы GA мог сравнивать
        
        # Составная целевая функция: PF × (1 − DD%) × sqrt(TradeCount)
        base_score = profit_factor * (1.0 - drawdown_pct) * np.sqrt(max(trade_count, 1))
        
        # Штраф за слишком много сделок (> max_trades_per_month)
        if len(self.train_candles) > 0:
            time_span_days = (self.train_candles[-1].time - self.train_candles[0].time).days
            time_span_months = max(time_span_days / 30.0, 0.1)
            trades_per_month = trade_count / time_span_months
            
            # Штраф за слишком много сделок (> max_trades_per_month)
            if trades_per_month > max_trades_per_month:
                if trades_per_month > max_trades_per_month * 2:
                    # Более чем в 2 раза превышен максимум
                    penalty = penalty_high_trades * 0.9
                else:
                    # Линейный штраф пропорционально превышению
                    excess_ratio = (trades_per_month - max_trades_per_month) / max_trades_per_month
                    penalty = penalty_high_trades * min(excess_ratio, 0.9)
                base_score *= (1.0 - penalty)
            
            # Бонус за оптимальное количество сделок (20-60 в месяц)
            if min_trades_per_month <= trades_per_month <= max_trades_per_month:
                # Небольшой бонус (+10%) за попадание в диапазон
                base_score *= 1.1
        
        # Штраф за слишком высокую прибыль (может указывать на переобучение)
        if result.total_profit_pct > 200:
            overfit_penalty = 0.5 * min((result.total_profit_pct - 200) / 200, 0.7)
            base_score *= (1.0 - overfit_penalty)
        
        # Штраф за нестабильную кривую капитала
        if result.equity_curve and len(result.equity_curve) > 10:
            equity_array = np.array(result.equity_curve)
            initial_equity = equity_array[0] if equity_array[0] > 0 else self.initial_balance
            
            # 1. Штраф за стандартное отклонение доходности (returns volatility)
            returns = np.diff(equity_array) / equity_array[:-1]  # Процентные изменения
            returns_std = np.std(returns)
            # Высокая волатильность доходности = нестабильность
            if returns_std > 0.05:  # Если std доходности > 5%
                volatility_penalty = min(0.4, (returns_std - 0.05) / 0.15)  # Штраф до 40%
                base_score *= (1.0 - volatility_penalty)
            
            # 2. Штраф за "пилу" - резкие изменения направления (drawdown spikes)
            # Считаем количество резких падений (> 3% за одну свечу)
            drawdowns = np.diff(equity_array)
            sharp_falls = np.sum(drawdowns < -initial_equity * 0.03)  # Падение > 3% от начального капитала
            if sharp_falls > len(equity_array) * 0.1:  # Если более 10% свечей - резкие падения
                sawtooth_penalty = min(0.3, (sharp_falls / len(equity_array) - 0.1) / 0.2)
                base_score *= (1.0 - sawtooth_penalty)
            
            # 3. Коэффициент стабильности (стабильность роста)
            # Считаем количество смен направления (up -> down или down -> up)
            direction_changes = 0
            for i in range(1, len(equity_array) - 1):
                prev_dir = 1 if equity_array[i] > equity_array[i-1] else -1
                curr_dir = 1 if equity_array[i+1] > equity_array[i] else -1
                if prev_dir != curr_dir:
                    direction_changes += 1
            
            # Если слишком много смен направления - нестабильная кривая
            change_ratio = direction_changes / len(equity_array)
            if change_ratio > 0.4:  # Если более 40% точек - смена направления
                instability_penalty = min(0.3, (change_ratio - 0.4) / 0.4)
                base_score *= (1.0 - instability_penalty)
            
            # 4. Коэффициент вариации (дополнительный штраф для очень нестабильных кривых)
            if np.mean(equity_array) > 0:
                cv = np.std(equity_array) / np.mean(equity_array)
                if cv > 0.4:  # Если вариация больше 40%
                    cv_penalty = min(0.2, (cv - 0.4) / 0.6)
                    base_score *= (1.0 - cv_penalty)
        
        # Штраф за переобучение (если есть результаты валидации)
        if val_result is not None:
            # Сравниваем результаты train и validation
            train_profit = result.total_profit_pct
            val_profit = val_result.total_profit_pct
            
            train_winrate = result.win_rate
            val_winrate = val_result.win_rate
            
            # Вычисляем различия
            profit_diff = abs(train_profit - val_profit)
            winrate_diff = abs(train_winrate - val_winrate)
            
            # Нормализуем различия
            # Если различия > 50% - сильный штраф
            profit_diff_ratio = min(profit_diff / max(abs(train_profit), 1.0), 1.0)
            winrate_diff_ratio = min(winrate_diff / 100.0, 1.0)
            
            # Комбинированный штраф за переобучение
            overfitting_penalty = (profit_diff_ratio * 0.7 + winrate_diff_ratio * 0.3) * overfitting_penalty_weight
            
            # Если validation показывает убыток, а train прибыль - большой штраф
            if train_profit > 0 and val_profit < 0:
                overfitting_penalty = max(overfitting_penalty, 0.8)  # Минимум 80% штраф
            
            # Если validation показывает прибыль, но значительно меньше train - штраф
            if train_profit > 0 and val_profit > 0:
                if val_profit < train_profit * 0.3:  # Validation < 30% от train
                    overfitting_penalty = max(overfitting_penalty, 0.6)  # Минимум 60% штраф
                elif val_profit < train_profit * 0.5:  # Validation < 50% от train
                    overfitting_penalty = max(overfitting_penalty, 0.4)  # Минимум 40% штраф
            
            # Применяем штраф
            base_score *= (1.0 - overfitting_penalty)
            
            # Бонус за схожесть результатов (если различия < 20%)
            if profit_diff_ratio < 0.2 and winrate_diff_ratio < 0.2:
                similarity_bonus = (1.0 - profit_diff_ratio) * (1.0 - winrate_diff_ratio) * 0.2
                base_score *= (1.0 + similarity_bonus)
        
        # Применяем штраф за мягкие ограничения
        base_score *= penalty_multiplier
        
        return max(base_score, 0.01)  # Минимум 0.01 чтобы GA мог сравнивать
    
    def optimize_grid_search(
        self,
        strategy_class: Type[Any],
        param_ranges: Optional[Dict[str, List[Any]]] = None,
        max_iterations: int = 1000,
    ) -> OptimizedParams:
        """
        Оптимизация параметров методом сетки (grid search)
        
        Args:
            strategy_class: класс стратегии для оптимизации
            param_ranges: диапазоны параметров для перебора
            max_iterations: максимальное количество итераций
        
        Returns:
            оптимальные параметры
        """
        import inspect
        sig = inspect.signature(strategy_class.__init__)
        strategy_params = [p for p in sig.parameters.keys() if p != 'self']
        
        if param_ranges is None:
            # Автоматически определяем диапазоны на основе параметров стратегии
            param_ranges = {}
            for param_name in strategy_params:
                if 'ema_fast' in param_name.lower() or 'fast' in param_name.lower():
                    param_ranges[param_name] = [10, 15, 20, 25, 30, 35, 40]
                elif 'ema_slow' in param_name.lower() or 'slow' in param_name.lower():
                    param_ranges[param_name] = [30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
                elif 'range' in param_name.lower():
                    param_ranges[param_name] = [2, 3, 4, 5, 6, 7, 8, 9, 10]
                elif 'sl' in param_name.lower() and 'atr' in param_name.lower():
                    param_ranges[param_name] = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5]
                elif 'tp' in param_name.lower() or 'r' in param_name.lower():
                    param_ranges[param_name] = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0]
                elif 'atr' in param_name.lower() and 'len' in param_name.lower():
                    param_ranges[param_name] = [10, 12, 14, 16, 18, 20]
                else:
                    # Дефолтные диапазоны для неизвестных параметров
                    param_obj = sig.parameters.get(param_name)
                    if param_obj:
                        if param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                            param_ranges[param_name] = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
                        else:
                            param_ranges[param_name] = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
                    else:
                        param_ranges[param_name] = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        
        best_params = None
        best_fitness = float('-inf')
        best_result = None
        iteration = 0
        
        # Генерируем комбинации параметров
        from itertools import product
        
        # Ограничиваем количество комбинаций
        keys = list(param_ranges.keys())
        values = [param_ranges[k] for k in keys]
        
        total_combinations = np.prod([len(v) for v in values])
        if total_combinations > max_iterations:
            # Случайная выборка
            combinations = []
            for _ in range(max_iterations):
                combo = {}
                for k in keys:
                    combo[k] = np.random.choice(param_ranges[k])
                combinations.append(combo)
        else:
            combinations = [dict(zip(keys, combo)) for combo in product(*values)]
        
        print(f"Оптимизация: {len(combinations)} комбинаций параметров")
        
        for i, params in enumerate(combinations):
            if i >= max_iterations:
                break
            
            try:
                # Фильтруем параметры, оставляя только те, что есть в сигнатуре стратегии
                filtered_params = {}
                for param_name in strategy_params:
                    if param_name in params:
                        param_value = params[param_name]
                        param_obj = sig.parameters.get(param_name)
                        # Преобразуем тип, если нужно
                        if param_obj:
                            if param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                                filtered_params[param_name] = int(param_value)
                            else:
                                filtered_params[param_name] = float(param_value)
                        elif any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            filtered_params[param_name] = int(param_value)
                        else:
                            filtered_params[param_name] = float(param_value)
                    else:
                        # Параметр отсутствует - используем дефолтное значение
                        param_obj = sig.parameters.get(param_name)
                        if param_obj and param_obj.default != inspect.Parameter.empty:
                            filtered_params[param_name] = param_obj.default
                
                strategy = strategy_class(**filtered_params)
                result = backtest_strategy(
                    candles=self.train_candles,
                    strategy=strategy,
                    initial_balance=self.initial_balance,
                    commission=self.commission,
                )
                
                fitness = self.calculate_fitness(
                    result,
                    min_trades_per_month=20,
                    max_trades_per_month=60,
                    penalty_low_trades=0.8,
                    penalty_high_trades=0.5,
                )
                
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_params = filtered_params.copy()  # Сохраняем отфильтрованные параметры
                    best_result = result
                    
                    if (i + 1) % 10 == 0:
                        print(f"Итерация {i+1}/{len(combinations)}: фитнес={fitness:.4f}, прибыль={result.total_profit_pct:.2f}%")
            
            except Exception as e:
                # [ERR-OPT-009] Ошибка в grid search
                if i < 3:  # Логируем первые несколько ошибок
                    logger.warning(f"[ERR-OPT-009] Ошибка в grid search (итерация {i}): {type(e).__name__}: {e}")
                continue
        
        if best_params is None:
            raise ValueError("[ERR-OPT-010] Не удалось найти оптимальные параметры в grid search. Все комбинации параметров завершились ошибкой.")
        
        # Проверяем на валидационной выборке
        # best_params уже содержит отфильтрованные параметры
        strategy = strategy_class(**best_params)
        val_result = backtest_strategy(
            candles=self.val_candles,
            strategy=strategy,
            initial_balance=self.initial_balance,
            commission=self.commission,
        )
        
        winrate = (best_result.winning_trades / best_result.total_trades * 100) if best_result.total_trades > 0 else 0
        
        # Преобразуем найденные параметры в OptimizedParams
        # Используем найденные значения или дефолтные для отсутствующих
        # Поддержка обратной совместимости со старыми названиями (kama_len, kama_slow, entry_mult, exit_mult, atr_sl_mult, body_atr_mult)
        return OptimizedParams(
            ema_fast_len=int(best_params.get('ema_fast_len', best_params.get('kama_len', 20))),
            ema_slow_len=int(best_params.get('ema_slow_len', best_params.get('kama_slow', 50))),
            range_len=int(best_params.get('range_len', 3)),
            atr_len=int(best_params.get('atr_len', 14)),
            sl_atr=float(best_params.get('sl_atr', best_params.get('atr_sl_mult', best_params.get('entry_mult', 1.0)))),
            tp_r=float(best_params.get('tp_r', best_params.get('exit_mult', 1.8))),
            body_atr_threshold=float(best_params.get('body_atr_threshold', best_params.get('body_atr_mult', 0.5))),
            atr_phase_len=int(best_params.get('atr_phase_len', 10)),
            atr_phase_mult=float(best_params.get('atr_phase_mult', 1.0)),
            bias=float(best_params.get('bias', 1.0)),
            fitness_score=best_fitness,
            total_profit_pct=best_result.total_profit_pct,
            sharpe_ratio=best_result.sharpe_ratio,
            max_drawdown_pct=best_result.max_drawdown_pct,
            win_rate=winrate,
            total_trades=best_result.total_trades,
        )
        
        if return_generations_data:
            return optimized_params, generations_data
        return optimized_params, None
    
    def validate_top_individuals(
        self,
        strategy_class: Type[Any],
        top_individuals: List[Dict[str, Any]],
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Валидирует топ-N особей на validation set
        
        Args:
            strategy_class: класс стратегии
            top_individuals: список особей с fitness, отсортированных по убыванию
            top_n: количество лучших особей для валидации
        
        Returns:
            List[Dict] с результатами валидации
        """
        if not self.val_candles:
            return []
        
        import inspect
        sig = inspect.signature(strategy_class.__init__)
        strategy_params = [p for p in sig.parameters.keys() if p != 'self']
        
        validation_results = []
        for i, individual_data in enumerate(top_individuals[:top_n]):
            individual = individual_data['params'] if isinstance(individual_data, dict) and 'params' in individual_data else individual_data
            
            try:
                # Преобразуем параметры в правильные типы
                strategy_params_dict = {}
                for param_name in strategy_params:
                    if param_name not in individual:
                        param_obj = sig.parameters.get(param_name)
                        if param_obj and param_obj.default != inspect.Parameter.empty:
                            strategy_params_dict[param_name] = param_obj.default
                        else:
                            continue
                    else:
                        param_value = individual[param_name]
                        param_obj = sig.parameters.get(param_name)
                        is_int_param = False
                        
                        if param_obj:
                            if param_obj.annotation == int:
                                is_int_param = True
                            elif not is_int_param and param_obj.default != inspect.Parameter.empty:
                                if isinstance(param_obj.default, int):
                                    is_int_param = True
                        
                        if not is_int_param and any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            is_int_param = True
                        
                        # Булевые параметры (0/1 -> True/False)
                        if 'use_' in param_name.lower() and param_name.lower() in ['use_trend_filter', 'use_body_atr_filter', 'use_atr_phase_filter', 'use_volume_filter', 'use_adx_filter', 'use_fakeout_protection', 'use_trailing_stop']:
                            strategy_params_dict[param_name] = bool(int(round(param_value)))
                        elif is_int_param:
                            strategy_params_dict[param_name] = int(param_value)
                        else:
                            strategy_params_dict[param_name] = float(param_value)
                
                # Создаем стратегию
                strategy = strategy_class(**strategy_params_dict)
                
                # Тестируем на validation set
                val_result = backtest_strategy(
                    candles=self.val_candles,
                    strategy=strategy,
                    initial_balance=self.initial_balance,
                    commission=self.commission,
                )
                
                # Вычисляем fitness на validation
                val_fitness = self.calculate_fitness(val_result)
                
                # Вычисляем score переобучения
                train_fitness = individual_data.get('fitness', 0.0) if isinstance(individual_data, dict) else 0.0
                if train_fitness <= 0:
                    overfitting_score = 0.0
                else:
                    fitness_ratio = val_fitness / train_fitness
                    overfitting_score = min(1.0, fitness_ratio / 0.5)  # Нормализуем
                    overfitting_score = max(0.0, overfitting_score)
                
                validation_results.append({
                    'rank': i + 1,
                    'params': individual,
                    'train_fitness': train_fitness,
                    'val_fitness': val_fitness,
                    'val_result': asdict(val_result),
                    'overfitting_score': overfitting_score,
                })
            except Exception as e:
                logger.error(f"Error validating individual {i+1}: {e}")
                validation_results.append({
                    'rank': i + 1,
                    'params': individual,
                    'error': str(e),
                    'overfitting_score': 0.0,
                })
        
        return validation_results
    
    def optimize_genetic(
        self,
        strategy_class: Type[Any],
        population_size: int = 50,
        generations: int = 20,
        mutation_rate: float = 0.1,
        return_generations_data: bool = False,
        custom_param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        initial_params: Optional[Dict[str, Any]] = None,  # Начальные параметры из выбранной стратегии
    ) -> Tuple[OptimizedParams, Optional[List[GenerationData]]]:
        """
        Оптимизация параметров генетическим алгоритмом
        
        Args:
            strategy_class: класс стратегии для оптимизации
            population_size: размер популяции
            generations: количество поколений
            mutation_rate: вероятность мутации (0.0 - 1.0)
            return_generations_data: возвращать данные по поколениям
        
        Returns:
            Tuple[OptimizedParams, Optional[List[GenerationData]]]: оптимальные параметры и данные поколений
        """
        # Проверка на None
        logger.info(f"[DEBUG] optimize_genetic получил strategy_class: {strategy_class}, type: {type(strategy_class)}")
        
        if strategy_class is None:
            raise ValueError("[ERR-OPT-000] strategy_class is None - класс стратегии не передан")
        
        if strategy_class is type(None):
            raise ValueError("[ERR-OPT-000] strategy_class is type(None) - передан тип NoneType вместо класса стратегии")
        
        # Автоматически определяем параметры стратегии
        import inspect
        try:
            sig = inspect.signature(strategy_class.__init__)
            logger.info(f"[DEBUG] Сигнатура __init__: {sig}")
        except (TypeError, AttributeError) as e:
            raise ValueError(f"[ERR-OPT-000] Не удалось получить сигнатуру стратегии: {e}. strategy_class={strategy_class}, type={type(strategy_class)}")
        
        strategy_params = [p for p in sig.parameters.keys() if p != 'self' and p != 'args' and p != 'kwargs']
        logger.info(f"[DEBUG] strategy_params: {strategy_params}")
        
        if not strategy_params:
            raise ValueError(f"[ERR-OPT-000] Не найдено параметров в стратегии {strategy_class.__name__ if hasattr(strategy_class, '__name__') else strategy_class}")
        
        logger.info(f"Определены параметры стратегии {strategy_class.__name__}: {strategy_params}")
        
        # Базовые диапазоны для разных типов параметров
        # Сначала создаем базовые диапазоны для ВСЕХ параметров
        base_param_bounds = {}
        
        # Определяем базовые диапазоны на основе параметров стратегии
        for param_name in strategy_params:
            if 'ema_fast' in param_name.lower() or 'fast' in param_name.lower():
                base_param_bounds[param_name] = (10, 50)  # Fast MA Length: 10-50
            elif 'ema_slow' in param_name.lower() or 'slow' in param_name.lower():
                base_param_bounds[param_name] = (30, 120)  # Slow MA Length: 30-120
            elif 'range' in param_name.lower() and 'len' in param_name.lower():
                base_param_bounds[param_name] = (2, 10)  # Range Length: 2-10
            elif 'sl' in param_name.lower() and 'atr' in param_name.lower():
                base_param_bounds[param_name] = (0.8, 3.0)  # SL ATR Mult: 0.8-3.0
            elif ('tp' in param_name.lower() and 'r' in param_name.lower()) or (param_name.lower() == 'tp_r'):
                base_param_bounds[param_name] = (1.2, 4.0)  # TP R-Multiple: 1.2-4.0
            elif 'atr' in param_name.lower() and 'len' in param_name.lower() and 'phase' not in param_name.lower():
                base_param_bounds[param_name] = (5, 30)  # ATR Length: 5-30
            elif 'body_atr' in param_name.lower() and 'threshold' in param_name.lower():
                base_param_bounds[param_name] = (0.4, 0.6)  # Body ATR Threshold: 0.4-0.6
            elif 'atr_phase_len' in param_name.lower():
                base_param_bounds[param_name] = (3, 15)  # ATR Phase Length: 3-15
            elif 'atr_phase_mult' in param_name.lower():
                base_param_bounds[param_name] = (0.1, 1.5)  # ATR Phase Mult: 0.1-1.5
            elif 'bias' in param_name.lower():
                base_param_bounds[param_name] = (0.93, 1.07)  # Bias для трендового фильтра
            elif 'volume_ma_len' in param_name.lower():
                base_param_bounds[param_name] = (10, 30)  # Volume MA Length: 10-30
            elif 'volume_mult' in param_name.lower():
                base_param_bounds[param_name] = (1.0, 2.5)  # Volume Multiplier: 1.0-2.5
            elif 'use_volume_filter' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'use_fakeout_protection' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'adx_len' in param_name.lower():
                base_param_bounds[param_name] = (10, 20)  # ADX Length: 10-20
            elif 'adx_threshold' in param_name.lower():
                base_param_bounds[param_name] = (15.0, 35.0)  # ADX Threshold: 15-35
            elif 'use_adx_filter' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'use_trend_filter' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'use_body_atr_filter' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'use_atr_phase_filter' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            elif 'trailing_stop_activation' in param_name.lower():
                base_param_bounds[param_name] = (1.0, 3.0)  # Trailing Stop Activation: 1.0-3.0 R
            elif 'trailing_stop_distance' in param_name.lower():
                base_param_bounds[param_name] = (0.3, 0.7)  # Trailing Stop Distance: 0.3-0.7
            elif 'use_trailing_stop' in param_name.lower():
                base_param_bounds[param_name] = (0, 1)  # Bool: 0 = False, 1 = True
            # Новые параметры для улучшений
            elif 'trend_tf_multiplier' in param_name.lower():
                base_param_bounds[param_name] = (1, 24)  # Множитель ТФ: 1 = отключено, 4 = 4H, 24 = 1D
            elif 'breakout_buffer_atr' in param_name.lower():
                base_param_bounds[param_name] = (0.0, 0.3)  # Буфер пробоя: 0.0 = отключено, 0.1-0.3 рекомендовано
            elif 'max_bars_in_trade' in param_name.lower():
                base_param_bounds[param_name] = (50, 150)  # Макс. баров в позиции: 80-100 для 1H рекомендовано
            elif 'no_trend_threshold' in param_name.lower():
                base_param_bounds[param_name] = (0.0005, 0.005)  # Порог "нет тренда": 0.001 = 0.1% рекомендовано
            # KAMA параметры (для обратной совместимости)
            elif 'kama_len' in param_name:
                base_param_bounds[param_name] = (10, 50)
            elif 'kama_fast' in param_name:
                base_param_bounds[param_name] = (2, 10)
            elif 'kama_slow' in param_name:
                base_param_bounds[param_name] = (10, 40)
            elif 'entry_mult' in param_name:
                base_param_bounds[param_name] = (0.5, 3.0)
            elif 'exit_mult' in param_name:
                base_param_bounds[param_name] = (0.3, 2.0)
            elif 'atr_sl_mult' in param_name:
                base_param_bounds[param_name] = (1.0, 4.0)
            elif 'body_atr_mult' in param_name:
                base_param_bounds[param_name] = (0.1, 1.0)
            else:
                # Дефолтные диапазоны для неизвестных параметров
                param_obj = sig.parameters[param_name]
                if param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                    base_param_bounds[param_name] = (1, 100)
                else:
                    base_param_bounds[param_name] = (0.1, 10.0)
        
        # Если переданы кастомные диапазоны, используем их, но дополняем базовыми для недостающих параметров
        if custom_param_bounds:
            param_bounds = custom_param_bounds.copy()
            # Дополняем кастомные диапазоны базовыми для параметров, которых нет в кастомных
            for param_name in strategy_params:
                if param_name not in param_bounds and param_name in base_param_bounds:
                    param_bounds[param_name] = base_param_bounds[param_name]
            logger.info(f"Используются кастомные диапазоны параметров: {list(custom_param_bounds.keys())}")
            logger.info(f"Дополнено базовыми диапазонами для {len(param_bounds) - len(custom_param_bounds)} параметров")
        else:
            param_bounds = base_param_bounds
        
        # Если параметры не найдены, используем KAMA по умолчанию (для обратной совместимости)
        if not param_bounds:
            param_bounds = {
                'kama_len': (10, 50),
                'kama_fast': (2, 10),
                'kama_slow': (10, 40),
                'entry_mult': (0.5, 3.0),
                'exit_mult': (0.3, 2.0),
                'atr_len': (5, 30),
                'atr_sl_mult': (1.0, 4.0),
                'atr_phase_len': (20, 100),
                'atr_phase_mult': (0.5, 2.0),
                'body_atr_mult': (0.1, 1.0),
            }
        
        # Инициализация популяции
        # Генерируем только параметры, которые есть в сигнатуре стратегии
        # Получаем дефолтные параметры стратегии для умной инициализации
        # Если фильтры заданы в initial_params, они будут использованы для всех индивидов
        fixed_filters = {}
        if initial_params:
            # Извлекаем фиксированные фильтры из initial_params
            filter_params = ['use_trend_filter', 'use_body_atr_filter', 'use_atr_phase_filter', 
                           'use_volume_filter', 'use_adx_filter', 'use_fakeout_protection', 'use_trailing_stop']
            for filter_param in filter_params:
                if filter_param in initial_params:
                    fixed_filters[filter_param] = initial_params[filter_param]
                    logger.debug(f"[INIT] Фиксированный фильтр {filter_param} = {initial_params[filter_param]}")
        
        default_params = {}
        for param_name in strategy_params:
            param_obj = sig.parameters.get(param_name)
            if param_obj and param_obj.default != inspect.Parameter.empty:
                default_params[param_name] = param_obj.default
            else:
                # Используем известные разумные значения для BreakoutStrategy
                if param_name == 'ema_fast_len':
                    default_params[param_name] = 20
                elif param_name == 'ema_slow_len':
                    default_params[param_name] = 50
                elif param_name == 'range_len':
                    default_params[param_name] = 3
                elif param_name == 'atr_len':
                    default_params[param_name] = 14
                elif param_name == 'sl_atr':
                    default_params[param_name] = 1.0
                elif param_name == 'tp_r':
                    default_params[param_name] = 1.8
                elif param_name == 'body_atr_threshold':
                    default_params[param_name] = 0.3
                elif param_name == 'atr_phase_len':
                    default_params[param_name] = 10
                elif param_name == 'atr_phase_mult':
                    default_params[param_name] = 0.5
                elif param_name == 'bias':
                    default_params[param_name] = 1.0
                elif 'filter' in param_name.lower() or ('use' in param_name.lower()):
                    default_params[param_name] = True  # Фильтры включены по умолчанию
                else:
                    default_params[param_name] = None  # Будет сгенерировано случайно
        
        population = []
        
        # УЛУЧШЕНИЕ: Умная инициализация популяции
        # 1. Дефолтные параметры (20% популяции)
        default_individuals_count = max(int(population_size * 0.2), 1)
        for i in range(default_individuals_count):
            individual = {}
            for param_name in strategy_params:
                # Если фильтр зафиксирован, используем фиксированное значение
                if param_name in fixed_filters:
                    individual[param_name] = fixed_filters[param_name]
                elif param_name in default_params and default_params[param_name] is not None:
                    individual[param_name] = default_params[param_name]
                elif param_name in param_bounds:
                    min_val, max_val = param_bounds[param_name]
                    param_obj = sig.parameters.get(param_name)
                    if param_obj and param_obj.annotation == bool:
                        individual[param_name] = default_params.get(param_name, np.random.choice([True, False]))
                    elif param_obj and param_obj.annotation == int:
                        individual[param_name] = int(np.random.uniform(min_val, max_val + 1))
                    else:
                        individual[param_name] = np.random.uniform(min_val, max_val)
                else:
                    param_obj = sig.parameters.get(param_name)
                    if param_obj and param_obj.annotation == bool:
                        individual[param_name] = default_params.get(param_name, np.random.choice([True, False]))
                    elif param_obj and param_obj.annotation == int:
                        individual[param_name] = int(np.random.uniform(1, 100))
                    else:
                        individual[param_name] = np.random.uniform(0.1, 10.0)
            population.append(individual)
        
        # 2. Дефолтные параметры с небольшими вариациями (20% популяции)
        varied_default_count = max(int(population_size * 0.2), 1)
        for i in range(varied_default_count):
            individual = {}
            for param_name in strategy_params:
                # Если фильтр зафиксирован, используем фиксированное значение (не варьируем)
                if param_name in fixed_filters:
                    individual[param_name] = fixed_filters[param_name]
                elif param_name in default_params and default_params[param_name] is not None:
                    default_val = default_params[param_name]
                    if isinstance(default_val, bool):
                        # Для bool - иногда инвертируем (20% вероятность), но только если не фиксирован
                        individual[param_name] = not default_val if np.random.random() < 0.2 else default_val
                    elif isinstance(default_val, int):
                        # Для int - вариация ±20%
                        variation = max(1, int(default_val * 0.2))
                        new_val = default_val + np.random.randint(-variation, variation + 1)
                        if param_name in param_bounds:
                            min_val, max_val = param_bounds[param_name]
                            new_val = int(np.clip(new_val, min_val, max_val))
                        individual[param_name] = max(1, new_val)  # Минимум 1
                    elif isinstance(default_val, (float, np.floating)):
                        # Для float - вариация ±20%
                        variation = default_val * 0.2
                        new_val = default_val + np.random.uniform(-variation, variation)
                        if param_name in param_bounds:
                            min_val, max_val = param_bounds[param_name]
                            new_val = float(np.clip(new_val, min_val, max_val))
                        individual[param_name] = max(0.01, new_val)  # Минимум 0.01
                    else:
                        individual[param_name] = default_val
                elif param_name in param_bounds:
                    min_val, max_val = param_bounds[param_name]
                    param_obj = sig.parameters.get(param_name)
                    if param_obj and param_obj.annotation == bool:
                        individual[param_name] = np.random.choice([True, False])
                    elif param_obj and param_obj.annotation == int:
                        individual[param_name] = int(np.random.uniform(min_val, max_val + 1))
                    else:
                        individual[param_name] = np.random.uniform(min_val, max_val)
                else:
                    param_obj = sig.parameters.get(param_name)
                    if param_obj and param_obj.annotation == bool:
                        individual[param_name] = np.random.choice([True, False])
                    elif param_obj and param_obj.annotation == int:
                        individual[param_name] = int(np.random.uniform(1, 100))
                    else:
                        individual[param_name] = np.random.uniform(0.1, 10.0)
            population.append(individual)
        
        # 3. Если есть initial_params, используем их
        if initial_params and len(population) < population_size:
            individual = initial_params.copy()
            # Убеждаемся, что все параметры из strategy_params присутствуют
            for param_name in strategy_params:
                if param_name not in individual:
                    # Если параметра нет в initial_params, генерируем случайно из диапазонов
                    # НЕ используем дефолтные значения из стратегии!
                    if param_name in param_bounds:
                        min_val, max_val = param_bounds[param_name]
                        param_obj = sig.parameters.get(param_name)
                        
                        # Проверяем, является ли это bool параметром (для диапазонов вида (0, 1))
                        if isinstance(min_val, (int, float)) and isinstance(max_val, (int, float)):
                            if min_val == 0 and max_val == 1:
                                # Это bool параметр, представленный как (0, 1)
                                individual[param_name] = bool(np.random.choice([0, 1]))
                            elif param_obj and param_obj.annotation == bool:
                                individual[param_name] = np.random.choice([True, False])
                            elif param_obj and param_obj.annotation == int:
                                individual[param_name] = int(np.random.uniform(min_val, max_val + 1))
                            else:
                                individual[param_name] = np.random.uniform(min_val, max_val)
                        elif param_obj and param_obj.annotation == bool:
                            individual[param_name] = np.random.choice([True, False])
                        elif param_obj and param_obj.annotation == int:
                            individual[param_name] = int(np.random.uniform(min_val, max_val + 1))
                        else:
                            individual[param_name] = np.random.uniform(min_val, max_val)
                    else:
                        # Параметра нет в param_bounds - генерируем случайно (не используем дефолты!)
                        param_obj = sig.parameters.get(param_name)
                        if param_obj and param_obj.annotation == bool:
                            individual[param_name] = np.random.choice([True, False])
                        elif param_obj and param_obj.annotation == int:
                            individual[param_name] = int(np.random.uniform(1, 100))
                        else:
                            individual[param_name] = np.random.uniform(0.1, 10.0)
            population.append(individual)
            
            # 4. Оставшуюся часть популяции заполняем с помощью Latin Hypercube Sampling для равномерного покрытия
            remaining_count = population_size - len(population)
            if remaining_count > 0:
                # Простая реализация Latin Hypercube Sampling
                # Разбиваем каждый параметр на N интервалов и выбираем по одному значению из каждого интервала
                num_params_with_bounds = sum(1 for p in strategy_params if p in param_bounds and p not in fixed_filters)
                if num_params_with_bounds > 0:
                    # Для параметров с границами используем LHS
                    for i in range(remaining_count):
                        individual = {}
                        for param_name in strategy_params:
                            # Если фильтр зафиксирован, используем фиксированное значение
                            if param_name in fixed_filters:
                                individual[param_name] = fixed_filters[param_name]
                            elif param_name in param_bounds:
                                min_val, max_val = param_bounds[param_name]
                                param_obj = sig.parameters.get(param_name)
                                
                                # Для LHS: делим диапазон на N частей и выбираем случайную точку из i-й части
                                segment_size = (max_val - min_val) / remaining_count
                                segment_start = min_val + i * segment_size
                                segment_end = min_val + (i + 1) * segment_size
                                
                                # Добавляем небольшое случайное смещение внутри сегмента
                                offset = np.random.random() * segment_size
                                
                                if param_obj and param_obj.annotation == bool:
                                    individual[param_name] = bool(np.random.choice([0, 1]))
                                elif param_obj and param_obj.annotation == int or any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                                    value = int(np.clip(segment_start + offset, min_val, max_val))
                                    individual[param_name] = max(1, value)
                                elif 'trend_tf_multiplier' in param_name.lower() or 'max_bars_in_trade' in param_name.lower():
                                    if np.random.random() < 0.3:
                                        individual[param_name] = None
                                    else:
                                        value = int(np.clip(segment_start + offset, min_val, max_val))
                                        individual[param_name] = max(1, value) if min_val >= 0 else value
                                else:
                                    value = float(np.clip(segment_start + offset, min_val, max_val))
                                    individual[param_name] = max(0.01, value)
                            else:
                                # Для параметров без границ - случайная генерация
                                param_obj = sig.parameters.get(param_name)
                                if param_obj and param_obj.annotation == bool:
                                    individual[param_name] = np.random.choice([True, False])
                                elif param_obj and param_obj.annotation == int:
                                    individual[param_name] = int(np.random.uniform(1, 100))
                                else:
                                    individual[param_name] = np.random.uniform(0.1, 10.0)
                        population.append(individual)
                else:
                    # Если нет параметров с границами - генерируем случайно
                    for i in range(remaining_count):
                        individual = {}
                        for param_name in strategy_params:
                            # Если фильтр зафиксирован, используем фиксированное значение
                            if param_name in fixed_filters:
                                individual[param_name] = fixed_filters[param_name]
                            else:
                                param_obj = sig.parameters.get(param_name)
                                if param_obj and param_obj.annotation == bool:
                                    individual[param_name] = np.random.choice([True, False])
                                elif param_obj and param_obj.annotation == int:
                                    individual[param_name] = int(np.random.uniform(1, 100))
                                else:
                                    individual[param_name] = np.random.uniform(0.1, 10.0)
                        population.append(individual)
            
            # Перемешиваем популяцию для случайного порядка
            np.random.shuffle(population)
            
            logger.info(f"[INIT] Популяция инициализирована: дефолтные={default_individuals_count}, "
                       f"вариации дефолтных={varied_default_count}, LHS/случайные={remaining_count}, "
                       f"initial_params={'да' if initial_params else 'нет'}, "
                       f"фиксированные фильтры={len(fixed_filters)}")
            if fixed_filters:
                logger.info(f"[INIT] Фиксированные фильтры: {', '.join([f'{k}={v}' for k, v in fixed_filters.items()])}")
        
        best_individual = None
        best_fitness = float('-inf')
        best_result = None
        best_val_result = None  # Лучший результат валидации
        fitness_history = []  # История лучших фитнесов для отслеживания улучшений
        generations_data = []  # Сохраняем данные каждого поколения
        first_error = None  # Сохраняем первую ошибку для диагностики
        
        import time
        optimization_start_time = time.time()
        
        for generation in range(generations):
            gen_start_time = time.time()
            logger.info(f"🔄 Поколение {generation + 1}/{generations} начато... (популяция: {len(population)} индивидов)")
            
            # Оценка фитнеса
            fitness_scores = []
            results = []
            
            for idx, individual in enumerate(population):
                # Логируем прогресс каждые 25% популяции
                if idx > 0 and idx % max(1, len(population) // 4) == 0:
                    progress_pct = (idx / len(population)) * 100
                    elapsed_in_gen = time.time() - gen_start_time
                    estimated_total = elapsed_in_gen * len(population) / idx if idx > 0 else 0
                    remaining = estimated_total - elapsed_in_gen
                    logger.info(f"  ⏳ Прогресс поколения {generation + 1}: {idx}/{len(population)} ({progress_pct:.0f}%), прошло: {elapsed_in_gen:.1f}с, осталось: ~{remaining:.1f}с")
                try:
                    # [ERR-OPT-001] Преобразуем параметры в правильные типы перед созданием стратегии
                    # Фильтруем только те параметры, которые есть в сигнатуре стратегии
                    strategy_params_dict = {}
                    
                    # Проверяем, что individual не содержит неправильные ключи
                    invalid_keys = [k for k in individual.keys() if k not in strategy_params and k not in ['args', 'kwargs']]
                    if invalid_keys:
                        logger.warning(f"[ERR-OPT-001] Обнаружены недопустимые ключи в individual: {invalid_keys}. Пропускаем индивида.")
                        raise ValueError(f"[ERR-OPT-001] Недопустимые ключи: {invalid_keys}")
                    
                    for param_name in strategy_params:
                        if param_name not in individual:
                            # [ERR-OPT-002] Параметр отсутствует в индивиде - используем дефолтное значение
                            param_obj = sig.parameters.get(param_name)
                            if param_obj and param_obj.default != inspect.Parameter.empty:
                                strategy_params_dict[param_name] = param_obj.default
                            else:
                                # Нет дефолтного значения - пропускаем этот индивид
                                if generation == 0 and len(fitness_scores) < 3:
                                    logger.warning(f"[ERR-OPT-002] Параметр {param_name} отсутствует в индивиде и нет дефолтного значения")
                                raise ValueError(f"[ERR-OPT-002] Параметр {param_name} отсутствует")
                        
                        param_value = individual[param_name]
                        param_obj = sig.parameters.get(param_name)
                        is_int_param = False
                        
                        if param_obj:
                            # [ERR-OPT-003] Проверяем аннотацию типа
                            if param_obj.annotation != inspect.Parameter.empty:
                                if param_obj.annotation == int:
                                    is_int_param = True
                                elif isinstance(param_obj.annotation, type) and issubclass(param_obj.annotation, int):
                                    is_int_param = True
                            # Также проверяем дефолтное значение
                            if not is_int_param and param_obj.default != inspect.Parameter.empty:
                                if isinstance(param_obj.default, int):
                                    is_int_param = True
                        
                        # Проверяем по имени параметра
                        if not is_int_param and any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            is_int_param = True
                        
                        # Обрабатываем Optional параметры (могут быть None)
                        if param_value is None and ('trend_tf_multiplier' in param_name.lower() or 'max_bars_in_trade' in param_name.lower()):
                            # Optional[int] параметры - оставляем None
                            strategy_params_dict[param_name] = None
                        # Обрабатываем bool параметры
                        elif param_obj and param_obj.annotation == bool:
                            strategy_params_dict[param_name] = bool(param_value)
                        elif is_int_param:
                            strategy_params_dict[param_name] = int(param_value) if param_value is not None else None
                        else:
                            strategy_params_dict[param_name] = float(param_value) if param_value is not None else None
                    
                    # [ERR-OPT-004] Валидация и ограничение параметров перед созданием стратегии
                    # Проверяем критические ограничения для BreakoutStrategy
                    if strategy_class.__name__ == 'BreakoutStrategy':
                        # Ограничиваем параметры диапазонами вместо ошибки
                        # param_bounds - это локальная переменная функции, не self.param_bounds
                        if 'ema_fast_len' in strategy_params_dict:
                            ema_fast_bounds = param_bounds.get('ema_fast_len', (5, 200))
                            strategy_params_dict['ema_fast_len'] = max(5, min(int(strategy_params_dict['ema_fast_len']), int(ema_fast_bounds[1])))
                        if 'ema_slow_len' in strategy_params_dict:
                            ema_slow_bounds = param_bounds.get('ema_slow_len', (5, 300))
                            strategy_params_dict['ema_slow_len'] = max(5, min(int(strategy_params_dict['ema_slow_len']), int(ema_slow_bounds[1])))
                        if 'atr_len' in strategy_params_dict:
                            atr_bounds = param_bounds.get('atr_len', (5, 50))
                            strategy_params_dict['atr_len'] = max(5, min(int(strategy_params_dict['atr_len']), int(atr_bounds[1])))
                        if 'atr_phase_len' in strategy_params_dict:
                            # Ограничиваем atr_phase_len диапазоном и максимумом 20
                            atr_phase_bounds = param_bounds.get('atr_phase_len', (3, 15))
                            max_value = min(20, int(atr_phase_bounds[1]))  # Максимум 20
                            strategy_params_dict['atr_phase_len'] = max(int(atr_phase_bounds[0]), min(int(strategy_params_dict['atr_phase_len']), max_value))
                        # Также ограничиваем range_len, если он есть
                        if 'range_len' in strategy_params_dict:
                            range_bounds = param_bounds.get('range_len', (2, 10))
                            strategy_params_dict['range_len'] = max(int(range_bounds[0]), min(int(strategy_params_dict['range_len']), int(range_bounds[1])))
                        if 'sl_atr' in strategy_params_dict and strategy_params_dict['sl_atr'] <= 0:
                            strategy_params_dict['sl_atr'] = 0.1  # Минимальное положительное значение
                    
                    # [ERR-OPT-004] Создание экземпляра стратегии
                    strategy = strategy_class(**strategy_params_dict)
                    # [ERR-OPT-005] Запуск бэктеста
                    result = backtest_strategy(
                        candles=self.train_candles,
                        strategy=strategy,
                        initial_balance=self.initial_balance,
                        commission=self.commission,
                    )
                    # [ERR-OPT-006] Расчет фитнеса с учетом min_trades_per_month и валидации
                    min_trades = 20  # Минимум 20 сделок в месяц
                    max_trades = 60  # Максимум 60 сделок в месяц
                    
                    # Тестируем на валидационной выборке (если есть)
                    val_result = None
                    if self.val_candles:
                        try:
                            val_result = backtest_strategy(
                                candles=self.val_candles,
                                strategy=strategy,
                                initial_balance=self.initial_balance,
                                commission=self.commission,
                            )
                        except Exception as e:
                            logger.warning(f"Ошибка при валидации: {e}")
                            val_result = None
                    
                    fitness = self.calculate_fitness(
                        result,
                        min_trades_per_month=min_trades,
                        max_trades_per_month=max_trades,
                        penalty_low_trades=0.8,
                        penalty_high_trades=0.5,
                        val_result=val_result,
                        overfitting_penalty_weight=0.5,
                    )
                    fitness_scores.append(fitness)
                    results.append((result, val_result))  # Сохраняем оба результата
                    
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_individual = individual.copy()
                        best_result = result
                        best_val_result = val_result  # Сохраняем лучший результат валидации
                
                except Exception as e:
                    # [ERR-OPT-007] Логируем ошибку для диагностики (только первые несколько)
                    error_code = "[ERR-OPT-007]"
                    error_msg = str(e)
                    if "[ERR-OPT-002]" in error_msg:
                        error_code = "[ERR-OPT-002]"
                    elif "TypeError" in type(e).__name__ or "__init__" in error_msg:
                        error_code = "[ERR-OPT-004]"
                    elif "backtest" in error_msg.lower():
                        error_code = "[ERR-OPT-005]"
                    elif "fitness" in error_msg.lower() or "calculate_fitness" in error_msg:
                        error_code = "[ERR-OPT-006]"
                    
                    # Сохраняем первую ошибку для диагностики
                    if first_error is None:
                        first_error = {
                            'error_code': error_code,
                            'error_type': type(e).__name__,
                            'error_message': str(e),
                            'individual': individual.copy() if individual else None,
                            'strategy_params': strategy_params.copy() if strategy_params else None,
                        }
                        if 'strategy_params_dict' in locals():
                            first_error['strategy_params_dict'] = strategy_params_dict.copy()
                        import traceback
                        first_error['traceback'] = traceback.format_exc()
                    
                    # Логируем ошибки более агрессивно для диагностики
                    if generation == 0 and len(fitness_scores) < 10:  # Увеличиваем количество логируемых ошибок
                        logger.error(f"{error_code} Ошибка при создании стратегии: {type(e).__name__}: {e}")
                        logger.error(f"{error_code} Параметры индивида: {individual}")
                        logger.error(f"{error_code} Ожидаемые параметры стратегии: {strategy_params}")
                        if 'strategy_params_dict' in locals():
                            logger.error(f"{error_code} Параметры стратегии: {strategy_params_dict}")
                        else:
                            logger.error(f"{error_code} Параметры стратегии: не созданы")
                        import traceback
                        logger.error(f"{error_code} Traceback: {traceback.format_exc()}")
                    elif generation == 0 and len(fitness_scores) == 10:
                        # Логируем только тип ошибки для остальных, чтобы не засорять логи
                        logger.warning(f"{error_code} И еще ошибки при создании стратегии (логируем только тип): {type(e).__name__}")
                    fitness_scores.append(float('-inf'))
                    results.append((None, None))
            
            if generation % 5 == 0:
                print(f"Поколение {generation}/{generations}: лучший фитнес={best_fitness:.4f}")
            
            # Сохраняем данные поколения
            if fitness_scores:
                avg_fitness = np.mean([f for f in fitness_scores if f != float('-inf')])
                best_equity_curve = best_result.equity_curve if best_result else []
                
                gen_data = GenerationData(
                    generation=generation,
                    best_fitness=best_fitness if best_fitness != float('-inf') else 0.0,
                    avg_fitness=avg_fitness,
                    best_params=best_individual.copy() if best_individual else {},
                    best_equity_curve=best_equity_curve,
                    population_stats={
                        'min': np.min([f for f in fitness_scores if f != float('-inf')]) if fitness_scores and len([f for f in fitness_scores if f != float('-inf')]) > 0 else 0.0,
                        'max': best_fitness if best_fitness != float('-inf') else 0.0,
                        'std': np.std([f for f in fitness_scores if f != float('-inf')]) if len(fitness_scores) > 1 else 0.0,
                    }
                )
                generations_data.append(gen_data)
            
            gen_elapsed = time.time() - gen_start_time
            total_elapsed = time.time() - optimization_start_time
            
            # Отслеживаем улучшения
            improvement = ""
            if len(fitness_history) > 0:
                prev_best = fitness_history[-1]
                if best_fitness > prev_best:
                    improvement = f" ⬆️ +{best_fitness - prev_best:.2f}"
                elif best_fitness == prev_best and generation > 2:
                    improvement = " ⚠️ (не изменился)"
            
            fitness_history.append(best_fitness)
            
            logger.info(f"✅ Поколение {generation + 1}/{generations} завершено за {gen_elapsed:.1f}с "
                       f"(всего {total_elapsed:.1f}с). Best fitness: {best_fitness:.4f}{improvement}")
            
            # Селекция, кроссовер и мутация
            if generation < generations - 1:
                # УЛУЧШЕНИЕ 1: Увеличиваем размер элиты до 50% для большего разнообразия
                sorted_indices = np.argsort(fitness_scores)[::-1]
                elite_size = max(int(population_size * 0.5), 10)  # Увеличено с 30% до 50%, минимум 10
                elite = [population[i] for i in sorted_indices[:elite_size]]
                
                # УЛУЧШЕНИЕ 2: Адаптивная мутация - уменьшается со временем для тонкой настройки
                # В начале - больше исследования, в конце - больше тонкой настройки
                progress = generation / max(generations - 1, 1)  # 0.0 в начале, 1.0 в конце
                adaptive_mutation_rate = mutation_rate * (1.0 - progress * 0.3)  # Уменьшается на 30% к концу
                adaptive_mutation_strength = 0.15 * (1.0 - progress * 0.5)  # Сила мутации уменьшается на 50%
                
                # Логируем улучшения для первых и последних поколений
                if generation == 0 or generation == generations - 2:
                    logger.debug(f"[GA-IMPROVE] Поколение {generation + 1}: элита={elite_size} ({elite_size/population_size*100:.0f}%), "
                               f"мутация={adaptive_mutation_rate:.3f} (сила={adaptive_mutation_strength:.3f}), "
                               f"прогресс={progress:.2f}")
                
                # УЛУЧШЕНИЕ 3: Добавляем случайных индивидов для исследования новых областей (10-15%)
                random_individuals_count = max(int(population_size * 0.12), 3)  # 12% случайных индивидов
                
                # Новая популяция = элита + случайные индивиды + потомки
                new_population = elite.copy()
                
                # Добавляем случайных индивидов для исследования
                for _ in range(random_individuals_count):
                    random_individual = {}
                    for param_name in strategy_params:
                        if param_name in param_bounds:
                            min_val, max_val = param_bounds[param_name]
                        else:
                            param_obj = sig.parameters.get(param_name)
                            if param_obj and param_obj.annotation == int:
                                min_val, max_val = (1, 100)
                            else:
                                min_val, max_val = (0.1, 10.0)
                        
                        param_obj = sig.parameters.get(param_name)
                        if param_obj and param_obj.annotation == bool:
                            random_individual[param_name] = np.random.choice([True, False])
                        elif param_obj and param_obj.annotation == int:
                            random_individual[param_name] = int(np.random.uniform(min_val, max_val + 1))
                        else:
                            random_individual[param_name] = np.random.uniform(min_val, max_val)
                    new_population.append(random_individual)
                
                # Генерируем потомков до заполнения популяции
                while len(new_population) < population_size:
                    # УЛУЧШЕНИЕ 5: Взвешенный кроссовер по фитнесу родителей
                    # Выбираем родителей с вероятностью пропорциональной их фитнесу
                    elite_fitness = [fitness_scores[sorted_indices[i]] for i in range(len(elite))]
                    # Нормализуем фитнесы (делаем их положительными для вероятностей)
                    min_elite_fitness = min(elite_fitness)
                    normalized_fitness = [f - min_elite_fitness + 1.0 for f in elite_fitness]  # +1 чтобы избежать нулей
                    total_fitness = sum(normalized_fitness)
                    probabilities = [f / total_fitness for f in normalized_fitness]
                    
                    # Выбираем родителей взвешенно по фитнесу
                    parent1_idx = np.random.choice(len(elite), p=probabilities)
                    parent2_idx = np.random.choice(len(elite), p=probabilities)
                    parent1 = elite[parent1_idx]
                    parent2 = elite[parent2_idx]
                    parent1_fitness = elite_fitness[parent1_idx]
                    parent2_fitness = elite_fitness[parent2_idx]
                    
                    child = {}
                    # Используем только параметры из сигнатуры стратегии
                    for param_name in strategy_params:
                        # Если фильтр зафиксирован, используем фиксированное значение (не кроссовер)
                        if param_name in fixed_filters:
                            child[param_name] = fixed_filters[param_name]
                        else:
                            # Взвешенный выбор: лучший родитель имеет больше влияния (70/30 вместо 50/50)
                            if parent1_fitness >= parent2_fitness:
                                # parent1 лучше - берем от него с вероятностью 70%
                                if np.random.random() < 0.7:
                                    child[param_name] = parent1.get(param_name, parent2.get(param_name))
                                else:
                                    child[param_name] = parent2.get(param_name, parent1.get(param_name))
                            else:
                                # parent2 лучше - берем от него с вероятностью 70%
                                if np.random.random() < 0.7:
                                    child[param_name] = parent2.get(param_name, parent1.get(param_name))
                                else:
                                    child[param_name] = parent1.get(param_name, parent2.get(param_name))
                    
                    # УЛУЧШЕНИЕ 4: Улучшенная мутация - небольшие изменения вместо полной замены
                    # НЕ мутируем фиксированные фильтры
                    mutable_params = [p for p in strategy_params if p not in fixed_filters]
                    if len(mutable_params) > 0 and np.random.random() < adaptive_mutation_rate:
                        param_to_mutate = np.random.choice(mutable_params)
                        if param_to_mutate in param_bounds:
                            min_val, max_val = param_bounds[param_to_mutate]
                        else:
                            param_obj = sig.parameters.get(param_to_mutate)
                            if param_obj and param_obj.annotation == int:
                                min_val, max_val = (1, 100)
                            else:
                                min_val, max_val = (0.1, 10.0)
                        
                        param_obj = sig.parameters.get(param_to_mutate)
                        current_value = child.get(param_to_mutate)
                        
                        if param_obj:
                            if param_obj.annotation == bool:
                                # Для bool - инвертируем
                                child[param_to_mutate] = not current_value if current_value is not None else np.random.choice([True, False])
                            elif param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                                # Для int - небольшие изменения (±20% или ±1-5 единиц)
                                if current_value is not None and isinstance(current_value, (int, float)):
                                    # Небольшое изменение от текущего значения
                                    change = int(np.random.normal(0, max(1, int((max_val - min_val) * adaptive_mutation_strength))))
                                    new_value = int(np.clip(current_value + change, min_val, max_val))
                                    child[param_to_mutate] = new_value
                                else:
                                    child[param_to_mutate] = int(np.random.uniform(min_val, max_val + 1))
                            else:
                                # Для float - небольшие изменения (±adaptive_mutation_strength%)
                                if current_value is not None and isinstance(current_value, (int, float)):
                                    # Небольшое изменение от текущего значения (мультипликативная мутация)
                                    change_factor = 1.0 + np.random.normal(0, adaptive_mutation_strength)
                                    new_value = current_value * change_factor
                                    child[param_to_mutate] = float(np.clip(new_value, min_val, max_val))
                                else:
                                    child[param_to_mutate] = np.random.uniform(min_val, max_val)
                        elif 'filter' in param_to_mutate.lower() or ('use' in param_to_mutate.lower() and 'trend' in param_to_mutate.lower()):
                            child[param_to_mutate] = not current_value if current_value is not None else np.random.choice([True, False])
                        elif any(x in param_to_mutate.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            if current_value is not None and isinstance(current_value, (int, float)):
                                change = int(np.random.normal(0, max(1, int((max_val - min_val) * adaptive_mutation_strength))))
                                new_value = int(np.clip(current_value + change, min_val, max_val))
                                child[param_to_mutate] = new_value
                            else:
                                child[param_to_mutate] = int(np.random.uniform(min_val, max_val + 1))
                        else:
                            if current_value is not None and isinstance(current_value, (int, float)):
                                change_factor = 1.0 + np.random.normal(0, adaptive_mutation_strength)
                                new_value = current_value * change_factor
                                child[param_to_mutate] = float(np.clip(new_value, min_val, max_val))
                            else:
                                child[param_to_mutate] = np.random.uniform(min_val, max_val)
                        param_to_mutate = np.random.choice(strategy_params)
                        if param_to_mutate in param_bounds:
                            min_val, max_val = param_bounds[param_to_mutate]
                        else:
                            # Дефолтные диапазоны
                            param_obj = sig.parameters.get(param_to_mutate)
                            if param_obj and param_obj.annotation == int:
                                min_val, max_val = (1, 100)
                            else:
                                min_val, max_val = (0.1, 10.0)
                        
                        param_obj = sig.parameters.get(param_to_mutate)
                        if param_obj:
                            # Проверяем bool параметры
                            if param_obj.annotation == bool:
                                # Для bool параметров - инвертируем значение или случайный выбор
                                child[param_to_mutate] = not child.get(param_to_mutate, False) if param_to_mutate in child else np.random.choice([True, False])
                            elif param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                                child[param_to_mutate] = int(np.random.uniform(min_val, max_val + 1))
                            else:
                                child[param_to_mutate] = np.random.uniform(min_val, max_val)
                        elif 'filter' in param_to_mutate.lower() or ('use' in param_to_mutate.lower() and 'trend' in param_to_mutate.lower()):
                            # Bool параметры типа use_trend_filter
                            child[param_to_mutate] = not child.get(param_to_mutate, False) if param_to_mutate in child else np.random.choice([True, False])
                        elif any(x in param_to_mutate.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            child[param_to_mutate] = int(np.random.uniform(min_val, max_val + 1))
                        else:
                            child[param_to_mutate] = np.random.uniform(min_val, max_val)
                    
                    new_population.append(child)
                
                population = new_population
        
        if best_individual is None:
            # Логируем подробную информацию для диагностики
            logger.error("[ERR-OPT-008] Не удалось найти оптимальные параметры. Все попытки создания стратегии завершились ошибкой.")
            logger.error(f"[ERR-OPT-008] Стратегия: {strategy_class.__name__}")
            logger.error(f"[ERR-OPT-008] Параметры стратегии: {strategy_params}")
            logger.error(f"[ERR-OPT-008] Размер популяции: {population_size}, Поколений: {generations}")
            logger.error(f"[ERR-OPT-008] Всего попыток: {population_size * generations}")
            if len(population) > 0:
                logger.error(f"[ERR-OPT-008] Пример параметров последнего индивида: {population[0]}")
            
            # Формируем детальное сообщение об ошибке
            error_msg = "[ERR-OPT-008] Не удалось найти оптимальные параметры. Все попытки создания стратегии завершились ошибкой."
            if first_error:
                error_msg += f"\n\nПервая ошибка:\n"
                error_msg += f"  Код ошибки: {first_error['error_code']}\n"
                error_msg += f"  Тип ошибки: {first_error['error_type']}\n"
                error_msg += f"  Сообщение: {first_error['error_message']}\n"
                if first_error.get('strategy_params_dict'):
                    error_msg += f"  Параметры стратегии: {first_error['strategy_params_dict']}\n"
                elif first_error.get('individual'):
                    error_msg += f"  Параметры индивида: {first_error['individual']}\n"
                error_msg += f"\n  Traceback:\n{first_error.get('traceback', 'N/A')}"
            
            raise ValueError(error_msg)
        
        winrate = (best_result.winning_trades / best_result.total_trades * 100) if best_result.total_trades > 0 else 0
        
        # Преобразуем найденные параметры в OptimizedParams
        # Используем найденные значения или дефолтные для отсутствующих
        # Поддержка новой архитектуры: ema_fast_len, ema_slow_len, range_len, body_atr_threshold, atr_phase_len, atr_phase_mult, bias
        # best_individual содержит параметры BreakoutStrategy (ema_fast_len, ema_slow_len, range_len, sl_atr, tp_r, body_atr_threshold, atr_phase_len, atr_phase_mult, bias)
        # Поддержка обратной совместимости со старыми названиями (kama_len, kama_slow, entry_mult, exit_mult, atr_sl_mult, body_atr_mult)
        optimized_params = OptimizedParams(
            ema_fast_len=int(best_individual.get('ema_fast_len', best_individual.get('kama_len', 20))),
            ema_slow_len=int(best_individual.get('ema_slow_len', best_individual.get('kama_slow', 50))),
            range_len=int(best_individual.get('range_len', 3)),
            atr_len=int(best_individual.get('atr_len', 14)),
            sl_atr=float(best_individual.get('sl_atr', best_individual.get('atr_sl_mult', best_individual.get('entry_mult', 1.0)))),
            tp_r=float(best_individual.get('tp_r', best_individual.get('exit_mult', 1.8))),
            body_atr_threshold=float(best_individual.get('body_atr_threshold', best_individual.get('body_atr_mult', 0.5))),
            atr_phase_len=int(best_individual.get('atr_phase_len', 10)),
            atr_phase_mult=float(best_individual.get('atr_phase_mult', 1.0)),
            bias=float(best_individual.get('bias', 1.0)),
            fitness_score=best_fitness,
            total_profit_pct=best_result.total_profit_pct,
            sharpe_ratio=best_result.sharpe_ratio,
            max_drawdown_pct=best_result.max_drawdown_pct,
            win_rate=winrate,
            total_trades=best_result.total_trades,
        )
        
        if return_generations_data:
            return optimized_params, generations_data
        return optimized_params, None


class AdaptiveStrategy:
    """
    Адаптивная стратегия, которая периодически переобучается на новых данных
    """
    
    def __init__(
        self,
        figi: str,
        optimized_params: OptimizedParams,
        strategy_class: Optional[Type[Any]] = None,
        retrain_period_days: int = 30,  # Переобучение раз в 30 дней
        pinescript_code: Optional[str] = None,  # Код PineScript, если есть
        name: Optional[str] = None,  # Название стратегии
    ):
        self.figi = figi
        self.optimized_params = optimized_params
        self.retrain_period_days = retrain_period_days
        self.last_retrain_date = datetime.now()
        self.pinescript_code = pinescript_code  # Код PineScript
        self.name = name  # Название стратегии
        
        # strategy_class должен быть указан явно, если нет pinescript_code
        if strategy_class is None and not pinescript_code:
            raise ValueError(
                "strategy_class не указан. "
                "Укажите strategy_class явно при создании AdaptiveStrategy, или используйте pinescript_code."
            )
        
        # Для PineScript стратегий не создаем экземпляр класса
        if pinescript_code:
            self.strategy = None  # PineScript стратегии выполняются через код
        elif strategy_class:
            try:
                # Создаем стратегию с оптимальными параметрами
                # Преобразуем OptimizedParams в словарь параметров
                # Пытаемся определить параметры стратегии автоматически
                import inspect
                sig = inspect.signature(strategy_class.__init__)
                strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                
                params_dict = {}
                for param_name in strategy_params:
                    # Определяем тип параметра из сигнатуры
                    param_obj = sig.parameters.get(param_name)
                    param_value = None
                    
                    # Маппинг параметров OptimizedParams на параметры стратегии
                    # Поддержка обратной совместимости со старыми названиями (kama_len, kama_slow, entry_mult, exit_mult, atr_sl_mult, body_atr_mult)
                if 'ema_fast' in param_name.lower() or ('fast' in param_name.lower() and 'slow' not in param_name.lower()) or 'kama_len' in param_name.lower():
                    param_value = getattr(optimized_params, 'ema_fast_len', getattr(optimized_params, 'kama_len', 20))
                elif 'ema_slow' in param_name.lower() or ('slow' in param_name.lower() and 'fast' not in param_name.lower()) or 'kama_slow' in param_name.lower():
                    param_value = getattr(optimized_params, 'ema_slow_len', getattr(optimized_params, 'kama_slow', 50))
                elif 'range' in param_name.lower() and 'len' in param_name.lower():
                    param_value = getattr(optimized_params, 'range_len', 3)
                elif 'sl' in param_name.lower() and 'atr' in param_name.lower() or 'atr_sl_mult' in param_name.lower() or 'entry_mult' in param_name.lower():
                    param_value = getattr(optimized_params, 'sl_atr', getattr(optimized_params, 'atr_sl_mult', getattr(optimized_params, 'entry_mult', 1.0)))
                elif ('tp' in param_name.lower() and 'r' in param_name.lower()) or param_name.lower() == 'tp_r' or 'exit_mult' in param_name.lower():
                    param_value = getattr(optimized_params, 'tp_r', getattr(optimized_params, 'exit_mult', 1.8))
                elif 'atr' in param_name.lower() and 'len' in param_name.lower() and 'phase' not in param_name.lower():
                    param_value = optimized_params.atr_len
                elif 'body_atr_threshold' in param_name.lower() or 'body_atr_mult' in param_name.lower():
                    param_value = getattr(optimized_params, 'body_atr_threshold', getattr(optimized_params, 'body_atr_mult', 0.5))
                elif 'atr_phase_len' in param_name.lower():
                    param_value = optimized_params.atr_phase_len
                elif 'atr_phase_mult' in param_name.lower():
                    param_value = optimized_params.atr_phase_mult
                elif 'bias' in param_name.lower():
                    param_value = getattr(optimized_params, 'bias', 1.0)
                elif 'volume_ma_len' in param_name.lower():
                    param_value = 20  # Дефолт: 20 периодов
                elif 'volume_mult' in param_name.lower():
                    param_value = 1.5  # Дефолт: 1.5x средний объём
                elif 'use_volume_filter' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                elif 'use_fakeout_protection' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                elif 'adx_len' in param_name.lower():
                    param_value = 14  # Дефолт: 14 периодов
                elif 'adx_threshold' in param_name.lower():
                    param_value = 25.0  # Дефолт: ADX > 25 = сильный тренд
                elif 'use_adx_filter' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                elif 'use_trend_filter' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                elif 'use_body_atr_filter' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                elif 'trailing_stop_activation' in param_name.lower():
                    param_value = 1.0  # Дефолт: активация при 1R прибыли
                elif 'trailing_stop_distance' in param_name.lower():
                    param_value = 0.5  # Дефолт: 50% от прибыли
                elif 'use_trailing_stop' in param_name.lower():
                    param_value = True  # Включен по умолчанию
                # Старые KAMA параметры (для обратной совместимости)
                elif 'kama_fast' in param_name:
                    param_value = getattr(optimized_params, 'kama_fast', 2)
                
                # Преобразуем в правильный тип
                if param_value is not None:
                    if param_obj:
                        # Проверяем тип из аннотации
                        if param_obj.annotation == bool:
                            params_dict[param_name] = bool(param_value)
                        elif param_obj.annotation == int or (hasattr(param_obj, 'default') and isinstance(param_obj.default, int)):
                            params_dict[param_name] = int(param_value)
                        else:
                            params_dict[param_name] = float(param_value)
                    elif 'filter' in param_name.lower() or 'use' in param_name.lower():
                        # Bool параметры
                        params_dict[param_name] = bool(param_value)
                    elif any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                        params_dict[param_name] = int(param_value)
                    else:
                        params_dict[param_name] = float(param_value)
            
                # Логируем параметры для диагностики
                logger.debug(f"Создание стратегии {strategy_class.__name__} с параметрами: {params_dict}")
                
                try:
                    self.strategy = strategy_class(**params_dict)
                except (ValueError, TypeError) as e:
                    # Если не удалось создать стратегию (например, из-за невалидных параметров),
                    # сохраняем стратегию без экземпляра - она все равно может использоваться для получения параметров
                    logger.warning(f"Не удалось создать экземпляр стратегии из-за невалидных параметров: {e}. Стратегия будет сохранена без экземпляра.")
                    self.strategy = None
            except Exception as e:
                # Если произошла ошибка при создании стратегии, сохраняем без экземпляра
                logger.warning(f"Ошибка при создании стратегии: {e}. Стратегия будет сохранена без экземпляра.")
                self.strategy = None
    
    def should_retrain(self) -> bool:
        """Проверка, нужно ли переобучать стратегию"""
        days_since_retrain = (datetime.now() - self.last_retrain_date).days
        return days_since_retrain >= self.retrain_period_days
    
    def to_dict(self) -> Dict[str, Any]:
        """Сериализация в словарь"""
        result = {
            'figi': self.figi,
            'params': asdict(self.optimized_params),
            'last_retrain_date': self.last_retrain_date.isoformat(),
            'retrain_period_days': self.retrain_period_days,
        }
        if self.pinescript_code:
            result['pinescript_code'] = self.pinescript_code
        if self.name:
            result['name'] = self.name
        if hasattr(self, 'timeframe'):
            result['timeframe'] = self.timeframe  # Сохраняем таймфрейм (H1 или H4)
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AdaptiveStrategy':
        """Десериализация из словаря"""
        params = OptimizedParams(**data['params'])
        
        # Для обратной совместимости: если нет strategy_class и pinescript_code,
        # используем BreakoutStrategy по умолчанию
        pinescript_code = data.get('pinescript_code', None)
        strategy_class = None
        
        if not pinescript_code:
            # Если нет PineScript кода, пытаемся использовать BreakoutStrategy по умолчанию
            try:
                from examples.strategies.breakout_strategy import BreakoutStrategy
                strategy_class = BreakoutStrategy
            except ImportError:
                pass
        
        strategy = cls(
            figi=data['figi'],
            optimized_params=params,
            retrain_period_days=data.get('retrain_period_days', 30),
            pinescript_code=pinescript_code,
            strategy_class=strategy_class,
            name=data.get('name', None),
        )
        strategy.last_retrain_date = datetime.fromisoformat(data['last_retrain_date'])
        # Восстанавливаем таймфрейм, если есть
        if 'timeframe' in data:
            strategy.timeframe = data['timeframe']
        return strategy


def save_optimized_strategy(strategy: AdaptiveStrategy, filepath: str):
    """Сохранить оптимизированную стратегию в файл"""
    def convert_to_native_types(obj):
        """Конвертирует numpy типы в нативные Python типы"""
        import numpy as np
        if isinstance(obj, np.integer):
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
        elif hasattr(obj, '__dict__'):
            return convert_to_native_types(obj.__dict__)
        else:
            return obj
    
    strategy_dict = strategy.to_dict()
    converted_dict = convert_to_native_types(strategy_dict)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(converted_dict, f, indent=2, ensure_ascii=False)


def load_optimized_strategy(filepath: str) -> AdaptiveStrategy:
    """Загрузить оптимизированную стратегию из файла"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return AdaptiveStrategy.from_dict(data)

