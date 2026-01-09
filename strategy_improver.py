#!/usr/bin/env python3
"""
Модуль для автоматической доработки стратегий
Анализирует стратегию и предлагает улучшенные варианты с оптимизацией фильтров
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from strategies_backtest import backtest_strategy, Candle, BacktestResult
from strategy_interface import FlexibleStrategy, BaseStrategy
import numpy as np


@dataclass
class StrategyImprovement:
    """Предложение по улучшению стратегии"""
    description: str
    changes: Dict[str, Any]  # Изменения в параметрах/фильтрах
    expected_improvement: str  # Ожидаемое улучшение
    confidence: float  # Уверенность в улучшении (0.0 - 1.0)
    test_result: Optional[BacktestResult] = None  # Результат тестирования улучшения


class StrategyImprover:
    """
    Анализатор и улучшатель стратегий
    """
    
    def __init__(
        self,
        candles: List[Candle],
        initial_balance: float = 100000.0,
        commission: float = 0.05,
    ):
        self.candles = candles
        self.initial_balance = initial_balance
        self.commission = commission
    
    def analyze_strategy(
        self,
        strategy: BaseStrategy,
        test_candles: Optional[List[Candle]] = None,
    ) -> Dict[str, Any]:
        """
        Анализирует стратегию и выявляет проблемы
        
        Returns:
            словарь с анализом: проблемы, метрики, рекомендации
        """
        if test_candles is None:
            test_candles = self.candles
        
        # Тестируем текущую стратегию
        result = backtest_strategy(
            candles=test_candles,
            strategy=strategy,
            initial_balance=self.initial_balance,
            commission=self.commission,
        )
        
        analysis = {
            'current_result': result,
            'problems': [],
            'strengths': [],
            'recommendations': [],
        }
        
        # Анализ проблем
        if result.total_trades < 20:
            analysis['problems'].append({
                'type': 'low_trades',
                'severity': 'high',
                'message': f'Мало сделок: {result.total_trades}. Рекомендуется минимум 20.',
            })
        
        if result.max_drawdown_pct < -30:
            analysis['problems'].append({
                'type': 'high_drawdown',
                'severity': 'high',
                'message': f'Высокая просадка: {result.max_drawdown_pct:.2f}%',
            })
        
        if result.profit_factor < 1.0:
            analysis['problems'].append({
                'type': 'negative_pf',
                'severity': 'critical',
                'message': f'Profit Factor < 1.0: {result.profit_factor:.2f}. Стратегия убыточна.',
            })
        
        if result.win_rate < 40:
            analysis['problems'].append({
                'type': 'low_winrate',
                'severity': 'medium',
                'message': f'Низкий процент побед: {result.win_rate:.2f}%',
            })
        
        # Анализ сильных сторон
        if result.profit_factor > 2.0:
            analysis['strengths'].append('Высокий Profit Factor')
        
        if result.sharpe_ratio > 1.5:
            analysis['strengths'].append('Хороший Sharpe Ratio')
        
        if result.win_rate > 60:
            analysis['strengths'].append('Высокий процент побед')
        
        return analysis
    
    def suggest_improvements(
        self,
        strategy: BaseStrategy,
        max_suggestions: int = 5,
    ) -> List[StrategyImprovement]:
        """
        Предлагает варианты улучшения стратегии
        
        Args:
            strategy: текущая стратегия
            max_suggestions: максимальное количество предложений
            
        Returns:
            список предложений по улучшению
        """
        suggestions = []
        
        # Анализируем текущую стратегию
        analysis = self.analyze_strategy(strategy)
        current_result = analysis['current_result']
        
        # Получаем текущие параметры
        current_params = strategy.get_params()
        
        # 1. Предложение: отключить фильтры, которые могут блокировать сделки
        if isinstance(strategy, FlexibleStrategy):
            suggestions.extend(self._suggest_filter_changes(strategy, current_result, current_params))
        
        # 2. Предложение: оптимизировать параметры фильтров
        suggestions.extend(self._suggest_parameter_tuning(strategy, current_result, current_params))
        
        # 3. Предложение: добавить недостающие фильтры
        suggestions.extend(self._suggest_new_filters(strategy, current_result, current_params))
        
        # Тестируем предложения
        tested_suggestions = []
        for suggestion in suggestions[:max_suggestions]:
            improved_strategy = self._apply_improvement(strategy, suggestion.changes)
            if improved_strategy:
                test_result = backtest_strategy(
                    candles=self.candles,
                    strategy=improved_strategy,
                    initial_balance=self.initial_balance,
                    commission=self.commission,
                )
                suggestion.test_result = test_result
                
                # Обновляем уверенность на основе результатов
                if test_result.profit_factor > current_result.profit_factor:
                    suggestion.confidence = min(0.9, suggestion.confidence + 0.2)
                if test_result.total_profit_pct > current_result.total_profit_pct:
                    suggestion.confidence = min(0.9, suggestion.confidence + 0.1)
                
                tested_suggestions.append(suggestion)
        
        # Сортируем по уверенности и ожидаемому улучшению
        tested_suggestions.sort(key=lambda x: x.confidence, reverse=True)
        
        return tested_suggestions
    
    def _suggest_filter_changes(
        self,
        strategy: FlexibleStrategy,
        current_result: BacktestResult,
        current_params: Dict[str, Any],
    ) -> List[StrategyImprovement]:
        """Предложения по изменению фильтров"""
        suggestions = []
        
        filters_config = current_params.get('filters', {})
        
        # Если мало сделок - предлагаем отключить строгие фильтры
        if current_result.total_trades < 20:
            for filter_name, filter_config in filters_config.items():
                if filter_config.get('enabled', True):
                    suggestions.append(StrategyImprovement(
                        description=f'Отключить фильтр "{filter_name}" для увеличения количества сделок',
                        changes={'filters': {filter_name: {'enabled': False}}},
                        expected_improvement=f'Увеличение количества сделок с {current_result.total_trades} до ~{current_result.total_trades * 2}',
                        confidence=0.6,
                    ))
        
        # Если много убыточных сделок - предлагаем включить дополнительные фильтры
        if current_result.win_rate < 45:
            if not filters_config.get('adx', {}).get('enabled', False):
                suggestions.append(StrategyImprovement(
                    description='Включить ADX фильтр для фильтрации слабых трендов',
                    changes={'filters': {'adx': {'enabled': True, 'threshold': 25.0}}},
                    expected_improvement=f'Улучшение Win Rate с {current_result.win_rate:.1f}% до ~{current_result.win_rate + 5:.1f}%',
                    confidence=0.5,
                ))
        
        return suggestions
    
    def _suggest_parameter_tuning(
        self,
        strategy: BaseStrategy,
        current_result: BacktestResult,
        current_params: Dict[str, Any],
    ) -> List[StrategyImprovement]:
        """Предложения по настройке параметров"""
        suggestions = []
        
        # Если высокая просадка - предлагаем ужесточить SL
        if current_result.max_drawdown_pct < -20:
            if 'atr_sl_mult' in current_params:
                current_sl = current_params['atr_sl_mult']
                new_sl = max(1.0, current_sl * 0.8)  # Ужесточаем SL
                suggestions.append(StrategyImprovement(
                    description=f'Ужесточить Stop Loss: {current_sl:.2f} → {new_sl:.2f}',
                    changes={'atr_sl_mult': new_sl},
                    expected_improvement=f'Снижение просадки с {current_result.max_drawdown_pct:.1f}% до ~{current_result.max_drawdown_pct * 0.8:.1f}%',
                    confidence=0.7,
                ))
        
        # Если низкий Profit Factor - предлагаем улучшить входы
        if current_result.profit_factor < 1.5:
            if 'entry_mult' in current_params:
                current_entry = current_params['entry_mult']
                new_entry = current_entry * 1.2  # Ужесточаем вход
                suggestions.append(StrategyImprovement(
                    description=f'Ужесточить условия входа: {current_entry:.2f} → {new_entry:.2f}',
                    changes={'entry_mult': new_entry},
                    expected_improvement=f'Улучшение Profit Factor с {current_result.profit_factor:.2f} до ~{current_result.profit_factor * 1.1:.2f}',
                    confidence=0.6,
                ))
        
        return suggestions
    
    def _suggest_new_filters(
        self,
        strategy: BaseStrategy,
        current_result: BacktestResult,
        current_params: Dict[str, Any],
    ) -> List[StrategyImprovement]:
        """Предложения по добавлению новых фильтров"""
        suggestions = []
        
        if isinstance(strategy, FlexibleStrategy):
            filters_config = current_params.get('filters', {})
            
            # Если много сделок но низкая прибыль - предлагаем добавить фильтры
            if current_result.total_trades > 50 and current_result.profit_factor < 1.3:
                if not filters_config.get('volatility', {}).get('enabled', False):
                    suggestions.append(StrategyImprovement(
                        description='Добавить фильтр волатильности для торговли только в волатильных фазах',
                        changes={'filters': {'volatility': {'enabled': True, 'atr_phase_len': 50, 'atr_phase_mult': 1.0}}},
                        expected_improvement='Улучшение качества сделок, снижение количества убыточных',
                        confidence=0.5,
                    ))
        
        return suggestions
    
    def _apply_improvement(
        self,
        strategy: BaseStrategy,
        changes: Dict[str, Any],
    ) -> Optional[BaseStrategy]:
        """Применить улучшение к стратегии"""
        try:
            # Получаем текущие параметры
            current_params = strategy.get_params()
            
            # Применяем изменения
            if 'filters' in changes:
                if 'filters' not in current_params:
                    current_params['filters'] = {}
                current_params['filters'].update(changes['filters'])
            
            # Обновляем остальные параметры
            for key, value in changes.items():
                if key != 'filters':
                    current_params[key] = value
            
            # Создаем новую стратегию с обновленными параметрами
            if isinstance(strategy, FlexibleStrategy):
                new_strategy = FlexibleStrategy(
                    base_params={k: v for k, v in current_params.items() if k != 'filters'},
                    filters_config=current_params.get('filters', {}),
                )
                return new_strategy
            else:
                # Для других стратегий просто обновляем параметры
                strategy.set_params(current_params)
                return strategy
        
        except Exception as e:
            print(f"Ошибка применения улучшения: {e}")
            return None
    
    def get_best_improvement(
        self,
        strategy: BaseStrategy,
    ) -> Optional[StrategyImprovement]:
        """
        Получить лучшее предложение по улучшению
        
        Returns:
            лучшее предложение или None
        """
        suggestions = self.suggest_improvements(strategy, max_suggestions=10)
        
        if not suggestions:
            return None
        
        # Выбираем предложение с лучшим результатом тестирования
        best = None
        best_score = float('-inf')
        
        for suggestion in suggestions:
            if suggestion.test_result:
                # Комплексная оценка улучшения
                score = (
                    suggestion.test_result.profit_factor * 0.4 +
                    (suggestion.test_result.total_profit_pct / 100) * 0.3 +
                    suggestion.test_result.sharpe_ratio * 0.2 +
                    suggestion.confidence * 0.1
                )
                
                if score > best_score:
                    best_score = score
                    best = suggestion
        
        return best



