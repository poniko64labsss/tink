#!/usr/bin/env python3
"""
Автоматическая настройка фильтров стратегии на основе результатов валидации

Если стратегия показывает плохие результаты на валидации, система автоматически
пробует разные комбинации фильтров для улучшения показателей.
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from strategies_backtest import BacktestResult, Candle, backtest_strategy


def calculate_trades_per_month(candles: List[Candle], total_trades: int) -> float:
    """
    Рассчитать количество сделок в месяц на основе данных
    
    Args:
        candles: список свечей
        total_trades: общее количество сделок
    
    Returns:
        количество сделок в месяц
    """
    if not candles or total_trades == 0:
        return 0.0
    
    time_span_days = (candles[-1].time - candles[0].time).days
    time_span_months = time_span_days / 30.0
    
    if time_span_months <= 0:
        return 0.0
    
    return total_trades / time_span_months


@dataclass
class FilterConfig:
    """Конфигурация фильтров стратегии"""
    use_volatility_filter: bool = True
    use_trend_filter: bool = True
    use_candle_body_filter: bool = True
    use_adx_filter: bool = False
    adx_threshold: float = 25.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразовать в словарь"""
        return {
            'use_volatility_filter': self.use_volatility_filter,
            'use_trend_filter': self.use_trend_filter,
            'use_candle_body_filter': self.use_candle_body_filter,
            'use_adx_filter': self.use_adx_filter,
            'adx_threshold': self.adx_threshold,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FilterConfig':
        """Создать из словаря"""
        try:
            if not isinstance(data, dict):
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(f"[LOCATION: auto_filter_tuner.py:38-42] data не является словарем: {type(data)}, используем значения по умолчанию")
                data = {}
            return cls(
                use_volatility_filter=data.get('use_volatility_filter', True),
                use_trend_filter=data.get('use_trend_filter', True),
                use_candle_body_filter=data.get('use_candle_body_filter', True),
                use_adx_filter=data.get('use_adx_filter', False),
                adx_threshold=data.get('adx_threshold', 25.0),
            )
        except AttributeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[LOCATION: auto_filter_tuner.py:38-42] Ошибка при создании FilterConfig из словаря: {e}")
            logger.error(f"data type: {type(data)}, data: {data}")
            raise


@dataclass
class TuningResult:
    """Результат автоматической настройки фильтров и параметров"""
    best_filter_config: FilterConfig
    train_result: BacktestResult
    val_result: BacktestResult
    improvement_score: float  # Насколько улучшились результаты
    tried_configs: List[Tuple[FilterConfig, BacktestResult, BacktestResult]]  # Все попытки
    best_params: Optional[Dict[str, Any]] = None  # Лучшие параметры (если настраивались)


class AutoFilterTuner:
    """
    Автоматическая настройка фильтров и параметров стратегии
    
    Если стратегия показывает плохие результаты на валидации,
    автоматически пробует разные комбинации фильтров и параметров для улучшения.
    """
    
    def __init__(
        self,
        train_candles: List[Candle],
        val_candles: List[Candle],
        initial_balance: float = 100000.0,
        commission: float = 0.05,
    ):
        self.train_candles = train_candles
        self.val_candles = val_candles
        self.initial_balance = initial_balance
        self.commission = commission
    
    def generate_filter_combinations(
        self,
        base_config: Optional[FilterConfig] = None,
        max_combinations: int = 20,
    ) -> List[FilterConfig]:
        """
        Генерировать комбинации фильтров для тестирования
        
        Args:
            base_config: базовая конфигурация (если None, используется по умолчанию)
            max_combinations: максимальное количество комбинаций
        
        Returns:
            список конфигураций фильтров для тестирования
        """
        if base_config is None:
            base_config = FilterConfig()
        
        combinations = []
        
        # Базовые стратегии улучшения:
        # 1. Отключить все фильтры (больше сделок)
        combinations.append(FilterConfig(
            use_volatility_filter=False,
            use_trend_filter=False,
            use_candle_body_filter=False,
            use_adx_filter=False,
        ))
        
        # 2. Включить только волатильность
        combinations.append(FilterConfig(
            use_volatility_filter=True,
            use_trend_filter=False,
            use_candle_body_filter=False,
            use_adx_filter=False,
        ))
        
        # 3. Включить только тренд
        combinations.append(FilterConfig(
            use_volatility_filter=False,
            use_trend_filter=True,
            use_candle_body_filter=False,
            use_adx_filter=False,
        ))
        
        # 4. Включить только тело свечи
        combinations.append(FilterConfig(
            use_volatility_filter=False,
            use_trend_filter=False,
            use_candle_body_filter=True,
            use_adx_filter=False,
        ))
        
        # 5. Включить ADX (сильный тренд)
        combinations.append(FilterConfig(
            use_volatility_filter=True,
            use_trend_filter=True,
            use_candle_body_filter=True,
            use_adx_filter=True,
            adx_threshold=20.0,
        ))
        
        # 6. Включить ADX с высоким порогом (очень сильный тренд)
        combinations.append(FilterConfig(
            use_volatility_filter=True,
            use_trend_filter=True,
            use_candle_body_filter=True,
            use_adx_filter=True,
            adx_threshold=30.0,
        ))
        
        # 7. Комбинация: волатильность + тело свечи
        combinations.append(FilterConfig(
            use_volatility_filter=True,
            use_trend_filter=False,
            use_candle_body_filter=True,
            use_adx_filter=False,
        ))
        
        # 8. Комбинация: тренд + тело свечи
        combinations.append(FilterConfig(
            use_volatility_filter=False,
            use_trend_filter=True,
            use_candle_body_filter=True,
            use_adx_filter=False,
        ))
        
        # 9. Все фильтры кроме ADX
        combinations.append(FilterConfig(
            use_volatility_filter=True,
            use_trend_filter=True,
            use_candle_body_filter=True,
            use_adx_filter=False,
        ))
        
        # 10. Только ADX
        combinations.append(FilterConfig(
            use_volatility_filter=False,
            use_trend_filter=False,
            use_candle_body_filter=False,
            use_adx_filter=True,
            adx_threshold=25.0,
        ))
        
        # 11-20: Вариации ADX threshold
        for threshold in [15, 20, 25, 30, 35]:
            combinations.append(FilterConfig(
                use_volatility_filter=True,
                use_trend_filter=True,
                use_candle_body_filter=True,
                use_adx_filter=True,
                adx_threshold=float(threshold),
            ))
        
        # Ограничиваем количество
        return combinations[:max_combinations]
    
    def test_filter_config(
        self,
        strategy_class,
        base_params: Dict[str, Any],
        filter_config: FilterConfig,
    ) -> Tuple[BacktestResult, BacktestResult]:
        """
        Протестировать конфигурацию фильтров
        
        Args:
            strategy_class: класс стратегии
            base_params: базовые параметры стратегии
            filter_config: конфигурация фильтров
        
        Returns:
            (train_result, val_result)
        """
        # Объединяем базовые параметры с фильтрами
        strategy_params = {**base_params, **filter_config.to_dict()}
        
        # Тестируем на обучении
        strategy_train = strategy_class(**strategy_params)
        train_result = backtest_strategy(
            candles=self.train_candles,
            strategy=strategy_train,
            initial_balance=self.initial_balance,
            commission=self.commission,
        )
        
        # Тестируем на валидации
        strategy_val = strategy_class(**strategy_params)
        val_result = backtest_strategy(
            candles=self.val_candles,
            strategy=strategy_val,
            initial_balance=self.initial_balance,
            commission=self.commission,
        )
        
        return train_result, val_result
    
    def calculate_improvement_score(
        self,
        train_result: BacktestResult,
        val_result: BacktestResult,
    ) -> float:
        """
        Рассчитать оценку улучшения
        
        Чем выше оценка, тем лучше комбинация фильтров.
        
        Критерии:
        - Profit Factor на валидации >= 1.0 (обязательно)
        - Прибыль на валидации >= 0 (обязательно)
        - Win Rate на валидации >= 40%
        - Sharpe Ratio на валидации >= 0.5
        - Прибыль на валидации близка к обучению (не переобучение)
        """
        score = 0.0
        
        # Критичные проверки (если не проходят, score = 0)
        if val_result.profit_factor < 1.0:
            return 0.0  # Убыточная стратегия
        
        if val_result.total_profit_pct < 0:
            return 0.0  # Убыток на валидации
        
        # Базовый score = Profit Factor на валидации
        score = val_result.profit_factor
        
        # Бонус за Win Rate
        if val_result.win_rate >= 50:
            score += 0.5
        elif val_result.win_rate >= 40:
            score += 0.2
        
        # Бонус за Sharpe Ratio
        if val_result.sharpe_ratio >= 1.0:
            score += 0.5
        elif val_result.sharpe_ratio >= 0.5:
            score += 0.2
        
        # Бонус за количество сделок (минимум 20)
        if val_result.total_trades >= 20:
            score += 0.3
        elif val_result.total_trades >= 10:
            score += 0.1
        
        # Штраф за переобучение (если валидация сильно хуже обучения)
        train_profit = train_result.total_profit_pct
        val_profit = val_result.total_profit_pct
        
        if train_profit > 0:
            ratio = val_profit / train_profit if train_profit > 0 else 0
            if ratio >= 0.7:  # Валидация >= 70% от обучения
                score += 0.5  # Большой бонус
            elif ratio >= 0.5:  # Валидация >= 50% от обучения
                score += 0.2  # Малый бонус
            elif ratio < 0.3:  # Валидация < 30% от обучения
                score *= 0.5  # Штраф за переобучение
        
        # Штраф за высокую просадку
        if val_result.max_drawdown_pct < -30:
            score *= 0.7
        elif val_result.max_drawdown_pct < -20:
            score *= 0.9
        
        return score
    
    def generate_parameter_variations(
        self,
        base_params: Dict[str, Any],
        target_more_trades: bool = False,  # Флаг для увеличения количества сделок
    ) -> List[Dict[str, Any]]:
        """
        Генерировать вариации параметров для улучшения результатов
        
        Args:
            base_params: базовые параметры стратегии
            target_more_trades: если True, генерируем вариации для увеличения количества сделок
        
        Returns:
            список вариаций параметров
        """
        variations = []
        
        if target_more_trades:
            # АГРЕССИВНЫЕ ВАРИАЦИИ ДЛЯ УВЕЛИЧЕНИЯ КОЛИЧЕСТВА СДЕЛОК
            # Приоритет: больше сделок любой ценой
            
            # 1. Уменьшаем range_len (самый важный параметр для увеличения сделок)
            if 'range_len' in base_params:
                current_range = int(base_params['range_len'])
                # Агрессивно уменьшаем range_len
                variations.append({**base_params, 'range_len': max(2, current_range - 2)})
                variations.append({**base_params, 'range_len': max(2, current_range - 3)})
                variations.append({**base_params, 'range_len': 2})  # Минимальное значение
                variations.append({**base_params, 'range_len': 3})  # Альтернатива
            
            # 2. Уменьшаем sl_atr (более частые входы)
            if 'sl_atr' in base_params:
                current_sl = float(base_params['sl_atr'])
                variations.append({**base_params, 'sl_atr': max(0.5, current_sl * 0.5)})  # Уменьшаем на 50%
                variations.append({**base_params, 'sl_atr': max(0.6, current_sl * 0.6)})  # Уменьшаем на 40%
                variations.append({**base_params, 'sl_atr': 0.8})  # Фиксированное низкое значение
                variations.append({**base_params, 'sl_atr': 1.0})  # Фиксированное значение
            
            # 3. Уменьшаем разницу между EMA Fast и Slow (более чувствительный тренд)
            if 'ema_fast_len' in base_params and 'ema_slow_len' in base_params:
                current_fast = int(base_params['ema_fast_len'])
                current_slow = int(base_params['ema_slow_len'])
                diff = current_slow - current_fast
                
                # Уменьшаем разницу между EMA
                if diff > 20:
                    variations.append({**base_params, 'ema_slow_len': current_fast + 15})  # Уменьшаем разницу
                    variations.append({**base_params, 'ema_slow_len': current_fast + 20})
                if current_fast > 15:
                    variations.append({**base_params, 'ema_fast_len': max(10, current_fast - 5)})  # Быстрее
                if current_slow > 40:
                    variations.append({**base_params, 'ema_slow_len': max(30, current_slow - 10)})  # Быстрее
            
            # 4. Уменьшаем entry_mult (если есть)
            if 'entry_mult' in base_params:
                current_entry = float(base_params['entry_mult'])
                variations.append({**base_params, 'entry_mult': max(0.5, current_entry * 0.7)})  # Ослабляем
                variations.append({**base_params, 'entry_mult': max(0.5, current_entry * 0.8)})
                variations.append({**base_params, 'entry_mult': 0.8})  # Фиксированное низкое значение
            
            # 5. Отключаем фильтр тренда для максимальной частоты
            if 'use_trend_filter' in base_params:
                variations.append({**base_params, 'use_trend_filter': False})
            else:
                # Если параметра нет, добавляем его
                variations.append({**base_params, 'use_trend_filter': False})
            
            # 6. Делаем фильтр тренда более мягким
            if 'trend_tolerance' in base_params:
                current_tolerance = float(base_params['trend_tolerance'])
                variations.append({**base_params, 'trend_tolerance': max(0.99, current_tolerance - 0.01)})
                variations.append({**base_params, 'trend_tolerance': 0.99})  # Очень мягкий
            else:
                variations.append({**base_params, 'trend_tolerance': 0.99})
            
            # 7. Комбинированные вариации для максимального количества сделок
            if 'range_len' in base_params and 'sl_atr' in base_params:
                current_range = int(base_params['range_len'])
                current_sl = float(base_params['sl_atr'])
                variations.append({
                    **base_params,
                    'range_len': max(2, current_range - 2),
                    'sl_atr': max(0.6, current_sl * 0.7),
                    'use_trend_filter': False,  # Отключаем фильтр тренда
                })
                variations.append({
                    **base_params,
                    'range_len': 2,
                    'sl_atr': 0.8,
                    'use_trend_filter': False,  # Отключаем фильтр тренда
                })
            
            return variations
        
        # ОБЫЧНЫЕ ВАРИАЦИИ (для улучшения качества, а не количества)
        # Если есть sl_atr - ужесточаем SL (меньше просадка)
        if 'sl_atr' in base_params:
            current_sl = base_params['sl_atr']
            variations.append({**base_params, 'sl_atr': max(0.5, current_sl * 0.7)})  # Ужесточаем на 30%
            variations.append({**base_params, 'sl_atr': max(0.5, current_sl * 0.8)})  # Ужесточаем на 20%
            variations.append({**base_params, 'sl_atr': min(3.0, current_sl * 1.2)})  # Ослабляем на 20%
        
        # Если есть atr_sl_mult - ужесточаем SL
        if 'atr_sl_mult' in base_params:
            current_sl = base_params['atr_sl_mult']
            variations.append({**base_params, 'atr_sl_mult': max(1.0, current_sl * 0.7)})
            variations.append({**base_params, 'atr_sl_mult': max(1.0, current_sl * 0.8)})
            variations.append({**base_params, 'atr_sl_mult': min(4.0, current_sl * 1.2)})
        
        # Если есть entry_mult - ужесточаем вход (лучше качество)
        if 'entry_mult' in base_params:
            current_entry = base_params['entry_mult']
            variations.append({**base_params, 'entry_mult': current_entry * 1.2})  # Ужесточаем
            variations.append({**base_params, 'entry_mult': current_entry * 1.5})  # Сильно ужесточаем
            variations.append({**base_params, 'entry_mult': max(0.5, current_entry * 0.8)})  # Ослабляем
        
        # Если есть tp_r - улучшаем TP
        if 'tp_r' in base_params:
            current_tp = base_params['tp_r']
            variations.append({**base_params, 'tp_r': min(5.0, current_tp * 1.2)})  # Увеличиваем TP
            variations.append({**base_params, 'tp_r': min(5.0, current_tp * 1.5)})  # Сильно увеличиваем
            variations.append({**base_params, 'tp_r': max(1.0, current_tp * 0.8)})  # Уменьшаем
        
        # Если есть range_len - увеличиваем для больше сделок
        if 'range_len' in base_params:
            current_range = base_params['range_len']
            variations.append({**base_params, 'range_len': max(2, current_range - 1)})  # Меньше range = больше сделок
            variations.append({**base_params, 'range_len': max(2, current_range - 2)})
            variations.append({**base_params, 'range_len': min(10, current_range + 1)})  # Больше range = меньше сделок
        
        # Если есть ema_fast_len - настраиваем
        if 'ema_fast_len' in base_params:
            current_fast = base_params['ema_fast_len']
            variations.append({**base_params, 'ema_fast_len': max(5, current_fast - 5)})  # Быстрее
            variations.append({**base_params, 'ema_fast_len': min(50, current_fast + 5)})  # Медленнее
        
        # Если есть ema_slow_len - настраиваем
        if 'ema_slow_len' in base_params:
            current_slow = base_params['ema_slow_len']
            variations.append({**base_params, 'ema_slow_len': max(20, current_slow - 10)})  # Быстрее
            variations.append({**base_params, 'ema_slow_len': min(200, current_slow + 10)})  # Медленнее
        
        return variations
    
    def tune_filters(
        self,
        strategy_class,
        base_params: Dict[str, Any],
        base_train_result: Optional[BacktestResult] = None,
        base_val_result: Optional[BacktestResult] = None,
        max_combinations: int = 20,
        tune_parameters: bool = True,  # Настраивать параметры, а не только фильтры
    ) -> TuningResult:
        """
        Автоматическая настройка фильтров
        
        Args:
            strategy_class: класс стратегии
            base_params: базовые параметры стратегии (без фильтров)
            base_train_result: результат на обучении с базовыми параметрами (опционально)
            base_val_result: результат на валидации с базовыми параметрами (опционально)
            max_combinations: максимальное количество комбинаций для тестирования
        
        Returns:
            результат настройки с лучшей конфигурацией фильтров
        """
        # Если базовые результаты не предоставлены, тестируем базовую конфигурацию
        if base_train_result is None or base_val_result is None:
            base_config = FilterConfig()  # По умолчанию все включено
            base_train_result, base_val_result = self.test_filter_config(
                strategy_class, base_params, base_config
            )
        
        # Проверяем, нужна ли настройка
        base_score = self.calculate_improvement_score(base_train_result, base_val_result)
        
        # Если базовая конфигурация уже хорошая, возвращаем её
        if base_score >= 2.0 and base_val_result.profit_factor >= 1.2:
            return TuningResult(
                best_filter_config=FilterConfig(),
                train_result=base_train_result,
                val_result=base_val_result,
                improvement_score=base_score,
                tried_configs=[(FilterConfig(), base_train_result, base_val_result)],
            )
        
        # Генерируем комбинации для тестирования
        test_configs = []
        
        # Если стратегия поддерживает фильтры, генерируем комбинации фильтров
        import inspect
        sig = inspect.signature(strategy_class.__init__)
        supported_params = set(sig.parameters.keys()) - {'self'}
        has_filters = any(k in supported_params for k in ['use_volatility_filter', 'use_adx_filter'])
        
        if has_filters:
            filter_combinations = self.generate_filter_combinations(max_combinations=10)
            for filter_config in filter_combinations:
                test_configs.append(('filter', filter_config, None))
        
        # Генерируем вариации параметров
        if tune_parameters:
            # Проверяем, нужно ли увеличить количество сделок (проверяем сделки в месяц, а не общее количество)
            target_more_trades = False
            if base_train_result and len(self.train_candles) > 0:
                trades_per_month = calculate_trades_per_month(self.train_candles, base_train_result.total_trades)
                if trades_per_month < 20:  # Меньше 20 сделок в месяц
                    target_more_trades = True
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.info(f"⚠️ КРИТИЧЕСКИ МАЛО СДЕЛОК В МЕСЯЦ ({trades_per_month:.1f}, всего {base_train_result.total_trades})! Генерируем агрессивные вариации для увеличения количества сделок.")
            
            param_variations = self.generate_parameter_variations(base_params, target_more_trades=target_more_trades)
            max_variations = 20 if target_more_trades else 10  # Больше вариаций при малом количестве сделок
            for param_variation in param_variations[:max_variations]:
                test_configs.append(('params', None, param_variation))
        
        # Если нет ни фильтров, ни параметров для настройки - возвращаем базовый результат
        if not test_configs:
            return TuningResult(
                best_filter_config=FilterConfig(),
                train_result=base_train_result,
                val_result=base_val_result,
                improvement_score=0.0,
                tried_configs=[(FilterConfig(), base_train_result, base_val_result)],
            )
        
        # Тестируем каждую комбинацию
        best_config = FilterConfig()
        best_params = base_params.copy()
        best_train_result = base_train_result
        best_val_result = base_val_result
        best_score = base_score
        tried_configs = [(FilterConfig(), base_train_result, base_val_result)]
        
        print(f"\n{'='*60}")
        print(f"🔧 АВТОМАТИЧЕСКАЯ НАСТРОЙКА ФИЛЬТРОВ И ПАРАМЕТРОВ")
        print(f"{'='*60}")
        print(f"Базовая оценка: {base_score:.2f}")
        print(f"Обучение: Прибыль={base_train_result.total_profit_pct:.2f}%, PF={base_train_result.profit_factor:.2f}, Сделок={base_train_result.total_trades}")
        print(f"Валидация: Прибыль={base_val_result.total_profit_pct:.2f}%, PF={base_val_result.profit_factor:.2f}, Сделок={base_val_result.total_trades}")
        print(f"Тестируем {len(test_configs)} комбинаций...")
        print(f"{'='*60}\n")
        
        for i, (config_type, filter_config, param_variation) in enumerate(test_configs, 1):
            try:
                if config_type == 'filter':
                    # Тестируем фильтры
                    train_result, val_result = self.test_filter_config(
                        strategy_class, base_params, filter_config
                    )
                    test_params = base_params.copy()
                    test_params.update(filter_config.to_dict())
                else:
                    # Тестируем параметры
                    test_params = param_variation
                    strategy_train = strategy_class(**test_params)
                    train_result = backtest_strategy(
                        candles=self.train_candles,
                        strategy=strategy_train,
                        initial_balance=self.initial_balance,
                        commission=self.commission,
                    )
                    strategy_val = strategy_class(**test_params)
                    val_result = backtest_strategy(
                        candles=self.val_candles,
                        strategy=strategy_val,
                        initial_balance=self.initial_balance,
                        commission=self.commission,
                    )
                    filter_config = FilterConfig()  # Для совместимости
                
                score = self.calculate_improvement_score(train_result, val_result)
                
                # При малом количестве сделок в месяц приоритизируем увеличение количества сделок
                if base_train_result and len(self.train_candles) > 0:
                    base_trades_per_month = calculate_trades_per_month(self.train_candles, base_train_result.total_trades)
                    if base_trades_per_month < 20:  # Меньше 20 сделок в месяц
                        # Бонус за увеличение количества сделок в месяц
                        trades_bonus = 0.0
                        current_trades_per_month = calculate_trades_per_month(self.train_candles, train_result.total_trades)
                        if current_trades_per_month > base_trades_per_month:
                            trades_improvement = (current_trades_per_month - base_trades_per_month) / max(base_trades_per_month, 1)
                            trades_bonus = min(trades_improvement * 0.5, 1.0)  # Максимум +1.0 к score
                        score += trades_bonus
                
                tried_configs.append((filter_config, train_result, val_result))
                
                config_desc = filter_config.to_dict() if config_type == 'filter' else {k: v for k, v in test_params.items() if k not in base_params or test_params[k] != base_params[k]}
                
                print(f"   [{i}/{len(test_configs)}] "
                      f"Score: {score:.2f}, "
                      f"Train Trades: {train_result.total_trades}, "
                      f"Val PF: {val_result.profit_factor:.2f}, "
                      f"Val Profit: {val_result.total_profit_pct:.2f}%, "
                      f"Val Trades: {val_result.total_trades}, "
                      f"Config: {config_desc}")
                
                if score > best_score:
                    best_score = score
                    best_config = filter_config
                    best_params = test_params.copy()
                    best_train_result = train_result
                    best_val_result = val_result
                    
            except Exception as e:
                print(f"   ⚠️  Ошибка при тестировании комбинации {i}: {e}")
                continue
        
        improvement = best_score - base_score
        
        print(f"\n{'='*60}")
        print(f"✅ НАСТРОЙКА ЗАВЕРШЕНА!")
        print(f"{'='*60}")
        print(f"Лучшая оценка: {best_score:.2f} (улучшение: {improvement:+.2f})")
        print(f"Лучшая конфигурация фильтров: {best_config.to_dict()}")
        changed_params = {k: v for k, v in best_params.items() if k not in base_params or best_params[k] != base_params[k]}
        if changed_params:
            print(f"Измененные параметры: {changed_params}")
        print(f"\nРезультаты после настройки:")
        print(f"  Обучение: Прибыль={best_train_result.total_profit_pct:.2f}%, PF={best_train_result.profit_factor:.2f}, Сделок={best_train_result.total_trades}")
        print(f"  Валидация: Прибыль={best_val_result.total_profit_pct:.2f}%, PF={best_val_result.profit_factor:.2f}, Сделок={best_val_result.total_trades}")
        print(f"{'='*60}\n")
        
        # Сохраняем лучшие параметры в результате
        result = TuningResult(
            best_filter_config=best_config,
            train_result=best_train_result,
            val_result=best_val_result,
            improvement_score=improvement,
            tried_configs=tried_configs,
            best_params=best_params,
        )
        
        return result

