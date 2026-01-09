#!/usr/bin/env python3
"""
Продвинутый оптимизатор стратегий с параметризацией, составной целевой функцией,
валидацией и визуализацией эволюции поколений
"""
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Callable
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import json
import os
import logging
from strategies_backtest import backtest_strategy, Candle, BacktestResult
from typing import Type, Any

logger = logging.getLogger(__name__)


@dataclass
class ParameterRange:
    """Диапазон параметра для оптимизации"""
    min: float
    max: float
    step: float = 1.0
    param_type: str = 'float'  # 'float' или 'int'
    
    def generate_value(self) -> float:
        """Сгенерировать случайное значение в диапазоне"""
        if self.param_type == 'int':
            return int(np.random.uniform(self.min, self.max + 1))
        else:
            # Округляем до step
            num_steps = int((self.max - self.min) / self.step) + 1
            step_index = np.random.randint(0, num_steps)
            value = self.min + step_index * self.step
            return round(value, len(str(self.step).split('.')[-1]) if '.' in str(self.step) else 0)


@dataclass
class BooleanParameter:
    """Булевый параметр (вкл/выкл)"""
    enabled: bool = True
    threshold: Optional[ParameterRange] = None


@dataclass
class StrategyParameterConfig:
    """Конфигурация параметров стратегии"""
    ema_fast: Optional[ParameterRange] = None
    ema_slow: Optional[ParameterRange] = None
    range_len: Optional[ParameterRange] = None
    sl_atr: Optional[ParameterRange] = None
    tp_r: Optional[ParameterRange] = None
    atr_len: Optional[ParameterRange] = None
    adx_filter: Optional[BooleanParameter] = None
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'StrategyParameterConfig':
        """Создать конфигурацию из словаря"""
        config = cls()
        
        # Проверяем, что config_dict не None и является словарем
        if config_dict is None:
            return config
        if not isinstance(config_dict, dict):
            return config
        
        for key, value in config_dict.items():
            if value is None:
                continue
                
            if isinstance(value, dict):
                if 'enabled' in value or 'threshold' in value:
                    # Boolean parameter
                    threshold = None
                    try:
                        if 'threshold' in value:
                            threshold_value = value.get('threshold')
                            if isinstance(threshold_value, dict):
                                thresh_dict = threshold_value
                                if 'min' in thresh_dict and 'max' in thresh_dict:
                                    threshold = ParameterRange(
                                        min=thresh_dict['min'],
                                        max=thresh_dict['max'],
                                        step=thresh_dict.get('step', 1.0),
                                        param_type=thresh_dict.get('type', 'int')
                                    )
                        setattr(config, key, BooleanParameter(
                            enabled=value.get('enabled', True),
                            threshold=threshold
                        ))
                    except AttributeError as e:
                        import logging
                        logger = logging.getLogger(__name__)
                        logger.error(f"[LOCATION: advanced_strategy_optimizer.py:83-95] Ошибка при обработке threshold для {key}: {e}")
                        logger.error(f"value type: {type(value)}, value: {value}")
                        raise
                else:
                    # Parameter range
                    if 'min' in value and 'max' in value:
                        param_range = ParameterRange(
                            min=value['min'],
                            max=value['max'],
                            step=value.get('step', 1.0),
                            param_type=value.get('type', 'float')
                        )
                        setattr(config, key, param_range)
        
        return config
    
    def generate_individual(self) -> Dict[str, Any]:
        """Сгенерировать случайную особь (набор параметров)"""
        individual = {}
        
        for attr_name in dir(self):
            if attr_name.startswith('_'):
                continue
            
            attr_value = getattr(self, attr_name)
            
            if isinstance(attr_value, ParameterRange):
                individual[attr_name] = attr_value.generate_value()
            elif isinstance(attr_value, BooleanParameter):
                individual[f"{attr_name}_enabled"] = attr_value.enabled
                if attr_value.threshold:
                    individual[f"{attr_name}_threshold"] = attr_value.threshold.generate_value()
        
        return individual


@dataclass
class GenerationResult:
    """Результаты одного поколения"""
    generation: int
    best_fitness: float
    avg_fitness: float
    best_params: Dict[str, Any]
    best_result: BacktestResult
    population_fitness: List[float]
    population_results: List[Optional[BacktestResult]]
    timestamp: datetime


@dataclass
class OptimizationResult:
    """Результат оптимизации"""
    best_params: Dict[str, Any]
    best_fitness: float
    train_result: BacktestResult
    val_result: Optional[BacktestResult]
    generations: List[GenerationResult]
    config: StrategyParameterConfig
    optimization_time: float
    total_generations: int
    total_population_size: int


class AdvancedStrategyOptimizer:
    """
    Продвинутый оптимизатор с параметризацией, составной целевой функцией и валидацией
    """
    
    def __init__(
        self,
        candles: List[Candle],
        initial_balance: float = 100000.0,
        commission: float = 0.05,
        train_period: Optional[Tuple[datetime, datetime]] = None,
        val_period: Optional[Tuple[datetime, datetime]] = None,
    ):
        self.candles = sorted(candles, key=lambda x: x.time)
        self.initial_balance = initial_balance
        self.commission = commission
        
        # Разделение на обучающую и валидационную выборки
        if train_period and val_period:
            train_start, train_end = train_period
            val_start, val_end = val_period
            
            self.train_candles = [
                c for c in self.candles
                if train_start <= c.time < train_end
            ]
            self.val_candles = [
                c for c in self.candles
                if val_start <= c.time < val_end
            ]
        else:
            # Автоматическое разделение 80/20
            split_index = int(len(self.candles) * 0.8)
            self.train_candles = self.candles[:split_index]
            self.val_candles = self.candles[split_index:]
    
    def calculate_composite_fitness(
        self,
        result: BacktestResult,
        min_trades_per_month: int = 20,
        penalty_low_trades: float = 0.5,
        penalty_overfitting: float = 0.3,
        check_stability: bool = True,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Составная целевая функция: Score = PF × (1 − DD%) × sqrt(TradeCount)
        
        Args:
            result: результат бэктеста
            min_trades_per_month: минимальное количество сделок в месяц
            penalty_low_trades: штраф за малое количество сделок
            penalty_overfitting: штраф за переобучение
            check_stability: проверять стабильность кривой капитала
        
        Returns:
            (fitness_score, metrics_dict)
        """
        metrics = {}
        
        # Базовые метрики
        profit_factor = result.profit_factor if result.profit_factor > 0 else 0.01
        drawdown_pct = abs(result.max_drawdown_pct) / 100.0  # 0.0 - 1.0
        trade_count = result.total_trades
        
        # Базовая формула: PF × (1 − DD%) × sqrt(TradeCount)
        base_score = profit_factor * (1.0 - drawdown_pct) * np.sqrt(max(trade_count, 1))
        metrics['base_score'] = base_score
        
        # РЕГУЛЯРИЗАЦИЯ: Штраф за слишком высокую прибыль (может указывать на переобучение)
        # Если прибыль > 200%, добавляем штраф
        if result.total_profit_pct > 200:
            overfit_penalty = penalty_overfitting * min((result.total_profit_pct - 200) / 200, 0.5)
            base_score *= (1.0 - overfit_penalty)
            metrics['overfit_penalty'] = overfit_penalty
        else:
            metrics['overfit_penalty'] = 0.0
        
        # Штраф за малое количество сделок (УСИЛЕН)
        if len(self.train_candles) > 0:
            # Оцениваем количество месяцев в данных
            time_span = (self.train_candles[-1].time - self.train_candles[0].time).days / 30.0
            trades_per_month = trade_count / max(time_span, 1.0)
            
            if trades_per_month < min_trades_per_month:
                # Усиленный штраф: если сделок очень мало (< 5), штраф максимальный
                if trade_count < 5:
                    penalty = 0.9  # Штраф 90% за критически малое количество сделок
                elif trade_count < 10:
                    penalty = 0.7  # Штраф 70% за очень малое количество сделок
                else:
                    penalty = penalty_low_trades * (1.0 - trades_per_month / min_trades_per_month)
                base_score *= (1.0 - penalty)
                metrics['low_trades_penalty'] = penalty
                metrics['trades_per_month'] = trades_per_month
                metrics['critical_low_trades'] = trade_count < 5
            else:
                metrics['low_trades_penalty'] = 0.0
                metrics['trades_per_month'] = trades_per_month
                metrics['critical_low_trades'] = False
        else:
            metrics['low_trades_penalty'] = 0.0
            metrics['trades_per_month'] = 0.0
            metrics['critical_low_trades'] = False
        
        # Штраф за нестабильную кривую капитала
        if check_stability and len(result.equity_curve) > 10:
            equity_array = np.array(result.equity_curve)
            # Коэффициент вариации (CV) как мера стабильности
            if np.mean(equity_array) > 0:
                cv = np.std(equity_array) / np.mean(equity_array)
                # Штраф за высокую волатильность
                if cv > 0.3:  # CV > 30% считается нестабильным
                    stability_penalty = penalty_overfitting * min((cv - 0.3) / 0.3, 1.0)
                    base_score *= (1.0 - stability_penalty)
                    metrics['stability_penalty'] = stability_penalty
                    metrics['equity_cv'] = cv
                else:
                    metrics['stability_penalty'] = 0.0
                    metrics['equity_cv'] = cv
            else:
                metrics['stability_penalty'] = 0.0
                metrics['equity_cv'] = 0.0
        else:
            metrics['stability_penalty'] = 0.0
            metrics['equity_cv'] = 0.0
        
        # Штраф за переобучение (если работает только в одном году)
        # Проверяем распределение сделок по времени
        if len(result.trades) > 0:
            trade_years = {}
            for trade in result.trades:
                if trade.entry_time:
                    year = trade.entry_time.year
                    trade_years[year] = trade_years.get(year, 0) + 1
            
            if len(trade_years) > 0:
                # Если более 50% сделок в одном году - возможное переобучение
                max_year_trades = max(trade_years.values())
                total_trades = sum(trade_years.values())
                year_concentration = max_year_trades / total_trades
                
                if year_concentration > 0.5:
                    overfitting_penalty = penalty_overfitting * (year_concentration - 0.5) * 2
                    base_score *= (1.0 - overfitting_penalty)
                    metrics['overfitting_penalty'] = overfitting_penalty
                    metrics['year_concentration'] = year_concentration
                else:
                    metrics['overfitting_penalty'] = 0.0
                    metrics['year_concentration'] = year_concentration
            else:
                metrics['overfitting_penalty'] = 0.0
                metrics['year_concentration'] = 0.0
        else:
            metrics['overfitting_penalty'] = 0.0
            metrics['year_concentration'] = 0.0
        
        # Финальный фитнес
        final_fitness = max(base_score, 0.0)  # Не может быть отрицательным
        metrics['final_fitness'] = final_fitness
        metrics['profit_factor'] = profit_factor
        metrics['drawdown_pct'] = drawdown_pct
        metrics['trade_count'] = trade_count
        
        return final_fitness, metrics
    
    def optimize_genetic_advanced(
        self,
        param_config: StrategyParameterConfig,
        strategy_class: Type[Any],
        population_size: int = 50,
        generations: int = 20,
        mutation_rate: float = 0.1,
        elite_size: Optional[int] = None,
        min_trades_per_month: int = 20,
        validate_on_val: bool = True,
        log_generations: bool = True,
        use_val_in_fitness: bool = False,  # Использовать валидацию в фитнес-функции
    ) -> OptimizationResult:
        """
        Продвинутая оптимизация генетическим алгоритмом с логированием
        
        Args:
            param_config: конфигурация параметров
            strategy_class: класс стратегии
            population_size: размер популяции
            generations: количество поколений
            mutation_rate: вероятность мутации
            elite_size: размер элиты (если None, то 50% популяции)
            min_trades_per_month: минимальное количество сделок в месяц
            validate_on_val: валидировать на валидационной выборке
            log_generations: логировать каждое поколение
        
        Returns:
            результат оптимизации
        """
        if elite_size is None:
            elite_size = population_size // 2
        
        start_time = datetime.now()
        generation_results = []
        
        # Проверяем, что конфигурация параметров не пустая
        param_count = 0
        for attr_name in dir(param_config):
            if attr_name.startswith('_'):
                continue
            attr_value = getattr(param_config, attr_name)
            if isinstance(attr_value, ParameterRange) or isinstance(attr_value, BooleanParameter):
                param_count += 1
        
        if param_count == 0:
            import logging
            logger = logging.getLogger(__name__)
            logger.error("[LOCATION: advanced_strategy_optimizer.py:357] КРИТИЧЕСКАЯ ОШИБКА: Конфигурация параметров пустая!")
            logger.error("Нет параметров для оптимизации. Проверьте param_config.")
            raise ValueError("Конфигурация параметров пустая. Нет параметров для оптимизации. Убедитесь, что param_config содержит хотя бы один ParameterRange или BooleanParameter.")
        
        # Инициализация популяции
        population = []
        sample_individual = None
        for i in range(population_size):
            individual = param_config.generate_individual()
            if i == 0:
                sample_individual = individual  # Сохраняем первый для диагностики
            population.append(individual)
        
        # Проверяем, что индивиды не пустые
        if sample_individual and len(sample_individual) == 0:
            import logging
            logger = logging.getLogger(__name__)
            logger.error("[LOCATION: advanced_strategy_optimizer.py:370] КРИТИЧЕСКАЯ ОШИБКА: Сгенерированные индивиды пустые!")
            logger.error(f"Пример индивида: {sample_individual}")
            logger.error("Проверьте, что param_config правильно настроен и содержит параметры.")
            raise ValueError("Сгенерированные индивиды пустые. Проверьте конфигурацию параметров.")
        
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[LOCATION: advanced_strategy_optimizer.py:370] Начало оптимизации: популяция={population_size}, поколений={generations}, параметров={param_count}")
        logger.info(f"Пример сгенерированного индивида: {sample_individual}")
        
        best_individual = None
        best_fitness = float('-inf')
        best_result = None
        best_metrics = None
        
        # Счетчики для диагностики
        total_attempts = 0
        failed_attempts = 0
        error_messages = {}
        
        for generation in range(generations):
            # Оценка фитнеса
            fitness_scores = []
            results = []
            all_metrics = []
            generation_errors = []
            
            for individual in population:
                total_attempts += 1
                try:
                    # [ERR-ADV-002] Фильтруем параметры перед созданием стратегии
                    import inspect
                    sig = inspect.signature(strategy_class.__init__)
                    strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                    
                    # Фильтруем только те параметры, которые есть в сигнатуре стратегии
                    filtered_params = {}
                    for param_name in strategy_params:
                        # Проверяем прямое совпадение
                        if param_name in individual:
                            param_value = individual[param_name]
                        # Проверяем совпадение с суффиксом _len (например, ema_fast -> ema_fast_len)
                        elif f"{param_name}_len" in individual:
                            param_value = individual[f"{param_name}_len"]
                        # Проверяем совпадение без суффикса (например, ema_fast_len -> ema_fast)
                        elif any(k.startswith(param_name) for k in individual.keys()):
                            matching_key = next(k for k in individual.keys() if k.startswith(param_name))
                            param_value = individual[matching_key]
                        else:
                            # Параметр отсутствует - используем дефолтное значение
                            param_obj = sig.parameters.get(param_name)
                            if param_obj and param_obj.default != inspect.Parameter.empty:
                                filtered_params[param_name] = param_obj.default
                                continue
                            else:
                                # Нет дефолтного значения - пропускаем этот индивид
                                if len(generation_errors) < 3:
                                    logger.warning(f"[ERR-ADV-002] Параметр {param_name} отсутствует в индивиде и нет дефолтного значения")
                                raise ValueError(f"[ERR-ADV-002] Параметр {param_name} отсутствует")
                        
                        # Преобразуем тип параметра
                        param_obj = sig.parameters.get(param_name)
                        is_int_param = False
                        
                        if param_obj:
                            if param_obj.annotation != inspect.Parameter.empty:
                                if param_obj.annotation == int:
                                    is_int_param = True
                                elif isinstance(param_obj.annotation, type) and issubclass(param_obj.annotation, int):
                                    is_int_param = True
                            if not is_int_param and param_obj.default != inspect.Parameter.empty:
                                if isinstance(param_obj.default, int):
                                    is_int_param = True
                        
                        # Проверяем по имени параметра
                        if not is_int_param and any(x in param_name.lower() for x in ['len', 'fast', 'slow', 'phase_len']):
                            is_int_param = True
                        
                        if is_int_param:
                            filtered_params[param_name] = int(param_value)
                        else:
                            filtered_params[param_name] = float(param_value)
                    
                    # [ERR-ADV-003] Создаем стратегию с отфильтрованными параметрами
                    strategy = strategy_class(**filtered_params)
                    result = backtest_strategy(
                        candles=self.train_candles,
                        strategy=strategy,
                        initial_balance=self.initial_balance,
                        commission=self.commission,
                    )
                    
                    fitness, metrics = self.calculate_composite_fitness(
                        result,
                        min_trades_per_month=min_trades_per_month,
                    )
                    
                    fitness_scores.append(fitness)
                    results.append(result)
                    all_metrics.append(metrics)
                    
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_individual = individual.copy()
                        best_result = result
                        best_metrics = metrics
                
                except Exception as e:
                    failed_attempts += 1
                    error_msg = str(e)
                    error_type = type(e).__name__
                    
                    # Собираем статистику ошибок
                    if error_type not in error_messages:
                        error_messages[error_type] = []
                    error_messages[error_type].append(error_msg[:200])  # Первые 200 символов
                    
                    # Логируем первые несколько ошибок для диагностики с полными деталями
                    if len(generation_errors) < 5:
                        import traceback
                        full_traceback = traceback.format_exc()
                        generation_errors.append({
                            'type': error_type,
                            'message': error_msg,
                            'individual': individual.copy() if isinstance(individual, dict) else str(individual),
                            'traceback': full_traceback.split('\n')[-3:] if len(full_traceback.split('\n')) > 3 else full_traceback.split('\n')
                        })
                    
                    fitness_scores.append(float('-inf'))
                    results.append(None)
                    all_metrics.append(None)
            
            # Логируем ошибки поколения, если они есть
            if generation_errors and generation == 0:  # Только для первого поколения, чтобы не засорять логи
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"[ERR-ADV-006] Ошибки в поколении {generation + 1}:")
                for i, err in enumerate(generation_errors):
                    if isinstance(err, dict):
                        error_code = err.get('code', '[ERR-ADV-006]')
                        logger.error(f"  {error_code} Ошибка #{i+1}: {err['type']}: {err['message']}")
                        logger.error(f"    {error_code} Параметры индивида: {err['individual']}")
                        if 'filtered_params' in err:
                            logger.error(f"    {error_code} Отфильтрованные параметры: {err['filtered_params']}")
                        logger.error(f"    {error_code} Последние строки traceback:")
                        for line in err['traceback']:
                            logger.error(f"      {line}")
                    else:
                        logger.error(f"  - {err}")
            
            # Статистика поколения
            valid_fitness = [f for f in fitness_scores if f != float('-inf')]
            avg_fitness = np.mean(valid_fitness) if valid_fitness else 0.0
            
            # Логирование поколения
            if log_generations:
                # Безопасное копирование best_individual
                best_params_safe = {}
                if best_individual and isinstance(best_individual, dict):
                    best_params_safe = best_individual.copy()
                
                gen_result = GenerationResult(
                    generation=generation,
                    best_fitness=best_fitness,
                    avg_fitness=avg_fitness,
                    best_params=best_params_safe,
                    best_result=best_result,
                    population_fitness=fitness_scores.copy(),
                    population_results=results.copy(),
                    timestamp=datetime.now(),
                )
                generation_results.append(gen_result)
                
                # Безопасное получение метрик
                pf = best_metrics.get('profit_factor', 0) if best_metrics and isinstance(best_metrics, dict) else 0
                dd = best_metrics.get('drawdown_pct', 0) if best_metrics and isinstance(best_metrics, dict) else 0
                
                print(f"Поколение {generation + 1}/{generations}: "
                      f"лучший фитнес={best_fitness:.4f}, "
                      f"средний={avg_fitness:.4f}, "
                      f"PF={pf:.2f}, "
                      f"DD={dd*100:.2f}%")
            
            # Селекция, кроссовер и мутация
            if generation < generations - 1:
                # Сортируем по фитнесу
                sorted_indices = np.argsort(fitness_scores)[::-1]
                elite = [population[i] for i in sorted_indices[:elite_size]]
                
                # Новая популяция = элита + потомки
                new_population = elite.copy()
                
                while len(new_population) < population_size:
                    # Кроссовер
                    parent1 = elite[np.random.randint(0, len(elite))]
                    parent2 = elite[np.random.randint(0, len(elite))]
                    
                    child = {}
                    for param in parent1.keys():
                        if np.random.random() < 0.5:
                            child[param] = parent1[param]
                        else:
                            child[param] = parent2[param]
                    
                    # Мутация
                    if np.random.random() < mutation_rate:
                        param_to_mutate = np.random.choice(list(child.keys()))
                        param_attr = getattr(param_config, param_to_mutate, None)
                        
                        if isinstance(param_attr, ParameterRange):
                            child[param_to_mutate] = param_attr.generate_value()
                        elif isinstance(param_attr, BooleanParameter):
                            if param_to_mutate.endswith('_enabled'):
                                child[param_to_mutate] = not child.get(param_to_mutate, True)
                            elif param_to_mutate.endswith('_threshold') and param_attr.threshold:
                                child[param_to_mutate] = param_attr.threshold.generate_value()
                    
                    new_population.append(child)
                
                population = new_population
        
        if best_individual is None:
            # Детальная диагностика проблемы
            import logging
            logger = logging.getLogger(__name__)
            
            logger.error("=" * 60)
            logger.error("[LOCATION: advanced_strategy_optimizer.py:476] КРИТИЧЕСКАЯ ОШИБКА: Не удалось найти оптимальные параметры")
            logger.error("=" * 60)
            logger.error(f"Всего попыток: {total_attempts}")
            logger.error(f"Неудачных попыток: {failed_attempts}")
            logger.error(f"Успешных попыток: {total_attempts - failed_attempts}")
            logger.error(f"Процент успеха: {((total_attempts - failed_attempts) / total_attempts * 100) if total_attempts > 0 else 0:.1f}%")
            
            if error_messages:
                logger.error("\nСтатистика ошибок:")
                for error_type, messages in error_messages.items():
                    unique_messages = list(set(messages))[:5]  # Первые 5 уникальных сообщений
                    logger.error(f"  {error_type}: {len(messages)} раз(а)")
                    for msg in unique_messages:
                        logger.error(f"    - {msg}")
            
            # Проверяем конфигурацию параметров
            logger.error("\nПроверка конфигурации параметров:")
            param_count = 0
            for attr_name in dir(param_config):
                if attr_name.startswith('_'):
                    continue
                attr_value = getattr(param_config, attr_name)
                if isinstance(attr_value, ParameterRange) or isinstance(attr_value, BooleanParameter):
                    param_count += 1
                    logger.error(f"  - {attr_name}: {type(attr_value).__name__}")
            
            if param_count == 0:
                logger.error("  ⚠️ КОНФИГУРАЦИЯ ПАРАМЕТРОВ ПУСТАЯ! Нет параметров для оптимизации.")
                logger.error("  Проверьте, что param_config содержит хотя бы один ParameterRange или BooleanParameter")
            
            # Проверяем пример сгенерированного индивида
            try:
                sample_individual = param_config.generate_individual()
                logger.error(f"\nПример сгенерированного индивида: {sample_individual}")
                logger.error(f"Количество параметров в индивиде: {len(sample_individual)}")
            except Exception as e:
                logger.error(f"\nОшибка при генерации примера индивида: {e}")
            
            # Проверяем класс стратегии
            logger.error(f"\nКласс стратегии: {strategy_class.__name__}")
            try:
                import inspect
                sig = inspect.signature(strategy_class.__init__)
                required_params = [p for p in sig.parameters.keys() if p != 'self']
                logger.error(f"Параметры конструктора стратегии: {required_params}")
                
                # Проверяем соответствие параметров
                if sample_individual:
                    individual_params = set(sample_individual.keys())
                    required_params_set = set(required_params)
                    
                    missing_params = required_params_set - individual_params
                    extra_params = individual_params - required_params_set
                    
                    if missing_params:
                        logger.error(f"⚠️ ОТСУТСТВУЮТ ПАРАМЕТРЫ в индивиде (требуются стратегией): {missing_params}")
                    if extra_params:
                        logger.error(f"⚠️ ЛИШНИЕ ПАРАМЕТРЫ в индивиде (не требуются стратегией): {extra_params}")
                    if not missing_params and not extra_params:
                        logger.error("✅ Параметры соответствуют конструктору стратегии")
                    
                    # [ERR-ADV-008] Пробуем создать стратегию с примером индивида для диагностики
                    logger.error("\n[ERR-ADV-008] Попытка создать стратегию с примером индивида для диагностики:")
                    try:
                        # Фильтруем параметры как при обычном создании
                        import inspect
                        sig = inspect.signature(strategy_class.__init__)
                        strategy_params = [p for p in sig.parameters.keys() if p != 'self']
                        
                        filtered_sample = {}
                        for param_name in strategy_params:
                            if param_name in sample_individual:
                                filtered_sample[param_name] = sample_individual[param_name]
                            elif f"{param_name}_len" in sample_individual:
                                filtered_sample[param_name] = sample_individual[f"{param_name}_len"]
                            elif any(k.startswith(param_name) for k in sample_individual.keys()):
                                matching_key = next(k for k in sample_individual.keys() if k.startswith(param_name))
                                filtered_sample[param_name] = sample_individual[matching_key]
                            else:
                                param_obj = sig.parameters.get(param_name)
                                if param_obj and param_obj.default != inspect.Parameter.empty:
                                    filtered_sample[param_name] = param_obj.default
                        
                        test_strategy = strategy_class(**filtered_sample)
                        logger.error("✅ Стратегия успешно создана с примером индивида")
                    except Exception as test_e:
                        logger.error(f"❌ Ошибка при создании стратегии: {type(test_e).__name__}: {test_e}")
                        import traceback
                        logger.error(f"Полный traceback:\n{traceback.format_exc()}")
            except Exception as e:
                logger.error(f"Не удалось получить параметры конструктора: {e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
            
            logger.error("=" * 60)
            
            error_detail = f"Всего попыток: {total_attempts}, успешных: {total_attempts - failed_attempts}"
            if error_messages:
                main_error = list(error_messages.keys())[0]
                error_detail += f". Основная ошибка: {main_error}"
            if param_count == 0:
                error_detail += ". Конфигурация параметров пустая!"
            
            raise ValueError(f"[ERR-ADV-001] Не удалось найти оптимальные параметры. {error_detail}. Проверьте логи сервера для деталей.")
        
        # Валидация на валидационной выборке
        val_result = None
        if validate_on_val and len(self.val_candles) > 0:
            try:
                strategy = strategy_class(**best_individual)
                val_result = backtest_strategy(
                    candles=self.val_candles,
                    strategy=strategy,
                    initial_balance=self.initial_balance,
                    commission=self.commission,
                )
            except Exception as e:
                print(f"Ошибка валидации: {e}")
        
        optimization_time = (datetime.now() - start_time).total_seconds()
        
        return OptimizationResult(
            best_params=best_individual,
            best_fitness=best_fitness,
            train_result=best_result,
            val_result=val_result,
            generations=generation_results,
            config=param_config,
            optimization_time=optimization_time,
            total_generations=generations,
            total_population_size=population_size,
        )
    
    def filter_overfitted(
        self,
        optimization_result: OptimizationResult,
        min_val_profit_pct: float = -10.0,
        min_val_sharpe: float = 0.0,
        min_profit_factor: float = 1.0,
    ) -> bool:
        """
        Фильтрация переобученных и убыточных результатов
        
        Args:
            optimization_result: результат оптимизации
            min_val_profit_pct: минимальная прибыль на валидации (%)
            min_val_sharpe: минимальный Sharpe Ratio на валидации
            min_profit_factor: минимальный Profit Factor (по умолчанию 1.0 - стратегия должна быть прибыльной)
        
        Returns:
            True если стратегия прошла фильтрацию
        """
        train_result = optimization_result.train_result
        
        # КРИТИЧЕСКАЯ ПРОВЕРКА: Profit Factor на обучении должен быть >= 1.0
        if train_result.profit_factor < min_profit_factor:
            return False  # Стратегия убыточна на обучении
        
        # Проверяем общую прибыльность на обучении
        if train_result.total_profit_pct < -5.0:  # Допускаем небольшие убытки, но не критичные
            return False
        
        if optimization_result.val_result is None:
            # Если нет валидации, проверяем только обучение
            return True
        
        val_result = optimization_result.val_result
        
        # КРИТИЧЕСКАЯ ПРОВЕРКА: Profit Factor на валидации должен быть >= 1.0
        if val_result.profit_factor < min_profit_factor:
            return False  # Стратегия убыточна на валидации
        
        # Проверяем прибыльность на валидации
        if val_result.total_profit_pct < min_val_profit_pct:
            return False
        
        # Проверяем Sharpe Ratio на валидации
        if val_result.sharpe_ratio < min_val_sharpe:
            return False
        
        # Проверяем, что валидация не сильно хуже обучения
        train_profit = train_result.total_profit_pct
        val_profit = val_result.total_profit_pct
        
        # СТРОГАЯ ПРОВЕРКА: Если валидация хуже обучения более чем на 50% - переобучение
        if train_profit > 0 and val_profit < train_profit * 0.5:
            return False
        
        # ЕЩЕ БОЛЕЕ СТРОГАЯ ПРОВЕРКА: Если прибыль на обучении > 100%, а на валидации < 0 - явное переобучение
        if train_profit > 100 and val_profit < 0:
            return False
        
        # Проверяем, что Profit Factor на валидации не сильно хуже обучения
        if train_result.profit_factor > 1.5 and val_result.profit_factor < train_result.profit_factor * 0.6:
            return False  # Возможное переобучение по Profit Factor
        
        # Проверяем Win Rate - не должен сильно падать
        if train_result.win_rate > 60 and val_result.win_rate < train_result.win_rate * 0.7:
            return False  # Win Rate упал слишком сильно
        
        # Проверяем Sharpe Ratio - не должен сильно падать
        if train_result.sharpe_ratio > 1.5 and val_result.sharpe_ratio < train_result.sharpe_ratio * 0.5:
            return False  # Sharpe Ratio упал слишком сильно
        
        return True


def save_optimization_result(
    result: OptimizationResult,
    filepath: str,
    include_generations: bool = True,
):
    """Сохранить результат оптимизации в JSON"""
    def convert_to_dict(obj):
        if isinstance(obj, OptimizationResult):
            data = {
                'best_params': obj.best_params,
                'best_fitness': obj.best_fitness,
                'train_result': {
                    'total_trades': obj.train_result.total_trades,
                    'winning_trades': obj.train_result.winning_trades,
                    'total_profit_pct': obj.train_result.total_profit_pct,
                    'sharpe_ratio': obj.train_result.sharpe_ratio,
                    'max_drawdown_pct': obj.train_result.max_drawdown_pct,
                    'profit_factor': obj.train_result.profit_factor,
                    'win_rate': obj.train_result.win_rate,
                },
                'optimization_time': obj.optimization_time,
                'total_generations': obj.total_generations,
                'total_population_size': obj.total_population_size,
            }
            
            if obj.val_result:
                data['val_result'] = {
                    'total_trades': obj.val_result.total_trades,
                    'winning_trades': obj.val_result.winning_trades,
                    'total_profit_pct': obj.val_result.total_profit_pct,
                    'sharpe_ratio': obj.val_result.sharpe_ratio,
                    'max_drawdown_pct': obj.val_result.max_drawdown_pct,
                    'profit_factor': obj.val_result.profit_factor,
                    'win_rate': obj.val_result.win_rate,
                }
            
            if include_generations:
                data['generations'] = []
                for gen in obj.generations:
                    gen_data = {
                        'generation': gen.generation,
                        'best_fitness': gen.best_fitness,
                        'avg_fitness': gen.avg_fitness,
                        'best_params': gen.best_params,
                        'timestamp': gen.timestamp.isoformat(),
                    }
                    data['generations'].append(gen_data)
            
            return data
        elif isinstance(obj, datetime):
            return obj.isoformat()
        else:
            return obj
    
    data = convert_to_dict(result)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_optimization_result(filepath: str) -> Dict[str, Any]:
    """Загрузить результат оптимизации из JSON"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Проверяем, что данные не None и являются словарем
            if data is None:
                return {}
            if not isinstance(data, dict):
                return {}
            return data
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}
    except Exception:
        return {}


def get_generation_visualization_data(optimization_result: OptimizationResult) -> Dict[str, Any]:
    """
    Получить данные для визуализации эволюции поколений
    
    Returns:
        словарь с данными для графиков
    """
    generations = optimization_result.generations
    
    if not generations:
        return {}
    
    # Данные для графика эволюции фитнеса
    gen_numbers = [g.generation for g in generations]
    best_fitness = [g.best_fitness for g in generations]
    avg_fitness = [g.avg_fitness for g in generations]
    
    # Данные для графика капитала по поколениям
    equity_curves = []
    for gen in generations:
        if gen.best_result and gen.best_result.equity_curve:
            equity_curves.append(gen.best_result.equity_curve)
    
    # Данные для распределения сделок
    trades_distribution = []
    for gen in generations:
        if gen.best_result:
            trades_distribution.append({
                'generation': gen.generation,
                'total_trades': gen.best_result.total_trades,
                'winning_trades': gen.best_result.winning_trades,
                'losing_trades': gen.best_result.losing_trades,
            })
    
    # Данные для тепловой карты параметров (топ 10 лучших)
    top_generations = sorted(generations, key=lambda x: x.best_fitness, reverse=True)[:10]
    param_heatmap = {}
    
    if top_generations:
        # Собираем все уникальные параметры
        all_params = set()
        for gen in top_generations:
            # Проверяем, что best_params не None и является словарем
            if gen.best_params and isinstance(gen.best_params, dict):
                all_params.update(gen.best_params.keys())
        
        for param in all_params:
            param_heatmap[param] = []
            for gen in top_generations:
                try:
                    if gen.best_params and isinstance(gen.best_params, dict):
                        param_heatmap[param].append(gen.best_params.get(param, 0))
                    else:
                        param_heatmap[param].append(0)
                except AttributeError as e:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.error(f"[LOCATION: advanced_strategy_optimizer.py:707] Ошибка при получении параметра '{param}' для поколения {gen.generation}: {e}")
                    logger.error(f"gen.best_params type: {type(gen.best_params) if hasattr(gen, 'best_params') else 'N/A'}")
                    param_heatmap[param].append(0)
    
    # Метрики по поколениям
    metrics_by_generation = []
    for gen in generations:
        if gen.best_result:
            metrics_by_generation.append({
                'generation': gen.generation,
                'profit_factor': gen.best_result.profit_factor,
                'max_drawdown_pct': gen.best_result.max_drawdown_pct,
                'sharpe_ratio': gen.best_result.sharpe_ratio,
                'win_rate': gen.best_result.win_rate,
                'total_profit_pct': gen.best_result.total_profit_pct,
            })
    
    result_data = {
        'evolution': {
            'generations': gen_numbers,
            'best_fitness': best_fitness,
            'avg_fitness': avg_fitness,
        },
        'equity_curves': equity_curves[:5],  # Топ 5 для визуализации
        'trades_distribution': trades_distribution,
        'param_heatmap': param_heatmap,
        'metrics_by_generation': metrics_by_generation,
        'best_params': optimization_result.best_params if isinstance(optimization_result.best_params, dict) else {},
        'final_metrics': {
            'train': {
                'total_trades': optimization_result.train_result.total_trades,
                'total_profit_pct': optimization_result.train_result.total_profit_pct,
                'sharpe_ratio': optimization_result.train_result.sharpe_ratio,
                'max_drawdown_pct': optimization_result.train_result.max_drawdown_pct,
                'profit_factor': optimization_result.train_result.profit_factor,
                'win_rate': optimization_result.train_result.win_rate,
            },
        },
    }
    
    if optimization_result.val_result:
        result_data['final_metrics']['val'] = {
            'total_trades': optimization_result.val_result.total_trades,
            'total_profit_pct': optimization_result.val_result.total_profit_pct,
            'sharpe_ratio': optimization_result.val_result.sharpe_ratio,
            'max_drawdown_pct': optimization_result.val_result.max_drawdown_pct,
            'profit_factor': optimization_result.val_result.profit_factor,
            'win_rate': optimization_result.val_result.win_rate,
        }
    
    return result_data

