#!/usr/bin/env python3
"""
Интерфейс для торговых стратегий
Позволяет создавать гибкие стратегии с опциональными фильтрами
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from strategies_backtest import Candle


@dataclass
class StrategySignal:
    """Сигнал стратегии"""
    action: str  # 'BUY', 'SELL', 'HOLD'
    price: float
    time: Any
    reason: Optional[str] = None
    confidence: float = 1.0  # Уверенность в сигнале (0.0 - 1.0)


class BaseStrategy(ABC):
    """
    Базовый класс для всех торговых стратегий
    """
    
    @abstractmethod
    def get_signals(self, candles: List[Candle]) -> List[Dict[str, Any]]:
        """
        Получить сигналы стратегии
        
        Args:
            candles: список свечей
            
        Returns:
            список сигналов
        """
        pass
    
    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """
        Получить текущие параметры стратегии
        
        Returns:
            словарь параметров
        """
        pass
    
    @abstractmethod
    def set_params(self, params: Dict[str, Any]):
        """
        Установить параметры стратегии
        
        Args:
            params: словарь параметров
        """
        pass


class StrategyFilter:
    """
    Базовый класс для фильтров стратегии
    Фильтры можно включать/выключать для оптимизации структуры стратегии
    """
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
    
    def apply(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        """
        Применить фильтр к сигналу
        
        Args:
            signal: сигнал стратегии
            candles: список свечей
            current_index: текущий индекс свечи
            
        Returns:
            True если сигнал проходит фильтр, False если блокируется
        """
        if not self.enabled:
            return True  # Если фильтр выключен, пропускаем все сигналы
        
        return self._filter(signal, candles, current_index)
    
    @abstractmethod
    def _filter(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        """
        Логика фильтра (переопределяется в подклассах)
        """
        pass


class VolatilityFilter(StrategyFilter):
    """Фильтр по волатильности (ATR Phase)"""
    
    def __init__(self, enabled: bool = True, atr_phase_len: int = 50, atr_phase_mult: float = 1.0):
        super().__init__(enabled)
        self.atr_phase_len = atr_phase_len
        self.atr_phase_mult = atr_phase_mult
    
    def _filter(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        # Упрощенная проверка волатильности
        if current_index < self.atr_phase_len:
            return False
        
        # Здесь должна быть логика проверки ATR Phase
        # Для примера всегда пропускаем
        return True


class TrendFilter(StrategyFilter):
    """Фильтр по тренду (KAMA Delta)"""
    
    def __init__(self, enabled: bool = True, min_delta: float = 0.0):
        super().__init__(enabled)
        self.min_delta = min_delta
    
    def _filter(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        if not self.enabled:
            return True
        
        # Проверка тренда через KAMA Delta
        # Упрощенная версия
        return True


class CandleBodyFilter(StrategyFilter):
    """Фильтр по телу свечи (сильные бычьи свечи)"""
    
    def __init__(self, enabled: bool = True, body_atr_mult: float = 0.5):
        super().__init__(enabled)
        self.body_atr_mult = body_atr_mult
    
    def _filter(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        if not self.enabled:
            return True
        
        if current_index >= len(candles):
            return False
        
        candle = candles[current_index]
        body = abs(candle.close - candle.open)
        
        # Упрощенная проверка
        return body > 0


class ADXFilter(StrategyFilter):
    """Фильтр по ADX (сила тренда)"""
    
    def __init__(self, enabled: bool = True, threshold: float = 25.0):
        super().__init__(enabled)
        self.threshold = threshold
    
    def _filter(self, signal: Dict[str, Any], candles: List[Candle], current_index: int) -> bool:
        if not self.enabled:
            return True
        
        # Здесь должна быть логика расчета ADX
        # Для примера всегда пропускаем
        return True


class FlexibleStrategy(BaseStrategy):
    """
    Гибкая стратегия с опциональными фильтрами
    Позволяет оптимизировать не только параметры, но и структуру (какие фильтры использовать)
    """
    
    def __init__(
        self,
        base_params: Dict[str, Any],
        filters_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            base_params: базовые параметры стратегии
            filters_config: конфигурация фильтров {'volatility': {'enabled': True, ...}, ...}
        """
        self.base_params = base_params.copy()
        self.filters_config = filters_config or {}
        
        # Инициализируем фильтры
        self.filters = {}
        
        # Volatility Filter
        vol_config = self.filters_config.get('volatility', {})
        self.filters['volatility'] = VolatilityFilter(
            enabled=vol_config.get('enabled', True),
            atr_phase_len=vol_config.get('atr_phase_len', 50),
            atr_phase_mult=vol_config.get('atr_phase_mult', 1.0),
        )
        
        # Trend Filter
        trend_config = self.filters_config.get('trend', {})
        self.filters['trend'] = TrendFilter(
            enabled=trend_config.get('enabled', True),
            min_delta=trend_config.get('min_delta', 0.0),
        )
        
        # Candle Body Filter
        body_config = self.filters_config.get('candle_body', {})
        self.filters['candle_body'] = CandleBodyFilter(
            enabled=body_config.get('enabled', True),
            body_atr_mult=body_config.get('body_atr_mult', 0.5),
        )
        
        # ADX Filter
        adx_config = self.filters_config.get('adx', {})
        self.filters['adx'] = ADXFilter(
            enabled=adx_config.get('enabled', False),
            threshold=adx_config.get('threshold', 25.0),
        )
    
    def get_signals(self, candles: List[Candle]) -> List[Dict[str, Any]]:
        """
        Получить сигналы с применением фильтров
        """
        # Генерируем базовые сигналы (здесь должна быть логика стратегии)
        base_signals = self._generate_base_signals(candles)
        
        # Применяем фильтры
        filtered_signals = []
        for i, signal in enumerate(base_signals):
            # Проверяем все активные фильтры
            passes_all = True
            for filter_name, filter_obj in self.filters.items():
                if not filter_obj.apply(signal, candles, i):
                    passes_all = False
                    break
            
            if passes_all:
                filtered_signals.append(signal)
        
        return filtered_signals
    
    def _generate_base_signals(self, candles: List[Candle]) -> List[Dict[str, Any]]:
        """
        Генерация базовых сигналов (переопределяется в конкретных стратегиях)
        """
        # Заглушка - должна быть реализована в подклассах
        return []
    
    def get_params(self) -> Dict[str, Any]:
        """Получить все параметры (базовые + фильтры)"""
        params = self.base_params.copy()
        params['filters'] = {}
        
        for filter_name, filter_obj in self.filters.items():
            params['filters'][filter_name] = {
                'enabled': filter_obj.enabled,
                **self._get_filter_params(filter_obj)
            }
        
        return params
    
    def _get_filter_params(self, filter_obj: StrategyFilter) -> Dict[str, Any]:
        """Получить параметры конкретного фильтра"""
        params = {}
        if isinstance(filter_obj, VolatilityFilter):
            params['atr_phase_len'] = filter_obj.atr_phase_len
            params['atr_phase_mult'] = filter_obj.atr_phase_mult
        elif isinstance(filter_obj, TrendFilter):
            params['min_delta'] = filter_obj.min_delta
        elif isinstance(filter_obj, CandleBodyFilter):
            params['body_atr_mult'] = filter_obj.body_atr_mult
        elif isinstance(filter_obj, ADXFilter):
            params['threshold'] = filter_obj.threshold
        return params
    
    def set_params(self, params: Dict[str, Any]):
        """Установить параметры"""
        # Обновляем базовые параметры
        if 'filters' in params:
            filters_config = params.pop('filters')
        else:
            filters_config = {}
        
        self.base_params.update(params)
        
        # Обновляем фильтры
        for filter_name, filter_config in filters_config.items():
            if filter_name in self.filters:
                self.filters[filter_name].enabled = filter_config.get('enabled', True)
                # Обновляем параметры фильтра
                for key, value in filter_config.items():
                    if key != 'enabled' and hasattr(self.filters[filter_name], key):
                        setattr(self.filters[filter_name], key, value)




