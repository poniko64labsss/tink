#!/usr/bin/env python3
"""
Модуль для поиска и загрузки лучших стратегий
Использует сохраненные стратегии как эталоны
"""
import os
import json
import glob
from typing import List, Dict, Any, Optional
from datetime import datetime
from strategy_optimizer import OptimizedParams, load_optimized_strategy, AdaptiveStrategy


class BestStrategyFinder:
    """
    Поиск лучших стратегий из сохраненных файлов
    """
    
    def __init__(self, strategies_dir: str = "strategies"):
        self.strategies_dir = strategies_dir
        os.makedirs(strategies_dir, exist_ok=True)
    
    def find_all_strategies(self) -> List[Dict[str, Any]]:
        """
        Найти все сохраненные стратегии
        
        Returns:
            список словарей с информацией о стратегиях
        """
        strategies = []
        pattern = os.path.join(self.strategies_dir, "*_optimized*.json")
        
        for file_path in glob.glob(pattern):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Извлекаем метрики из OptimizedParams
                if 'optimized_params' in data:
                    params = data['optimized_params']
                    strategies.append({
                        'file': file_path,
                        'figi': data.get('figi', ''),
                        'name': data.get('name', os.path.basename(file_path)),
                        'fitness_score': params.get('fitness_score', 0.0),
                        'total_profit_pct': params.get('total_profit_pct', 0.0),
                        'sharpe_ratio': params.get('sharpe_ratio', 0.0),
                        'max_drawdown_pct': params.get('max_drawdown_pct', 0.0),
                        'win_rate': params.get('win_rate', 0.0),
                        'total_trades': params.get('total_trades', 0),
                        'timestamp': os.path.getmtime(file_path),
                    })
            except Exception as e:
                print(f"Ошибка загрузки {file_path}: {e}")
                continue
        
        return strategies
    
    def find_best_strategies(
        self,
        min_trades: int = 20,
        min_sharpe: float = 1.0,
        min_profit_pct: float = 0.0,
        max_drawdown_pct: float = -30.0,
        limit: int = 10,
        sort_by: str = 'fitness_score',  # 'fitness_score', 'sharpe_ratio', 'total_profit_pct'
    ) -> List[Dict[str, Any]]:
        """
        Найти лучшие стратегии по критериям
        
        Args:
            min_trades: минимальное количество сделок
            min_sharpe: минимальный Sharpe Ratio
            min_profit_pct: минимальная прибыль в %
            max_drawdown_pct: максимальная просадка в %
            limit: максимальное количество результатов
            sort_by: поле для сортировки
        
        Returns:
            список лучших стратегий
        """
        all_strategies = self.find_all_strategies()
        
        # Фильтруем по критериям
        filtered = []
        for strategy in all_strategies:
            if (strategy['total_trades'] >= min_trades and
                strategy['sharpe_ratio'] >= min_sharpe and
                strategy['total_profit_pct'] >= min_profit_pct and
                strategy['max_drawdown_pct'] >= max_drawdown_pct):
                filtered.append(strategy)
        
        # Сортируем
        reverse = True  # По убыванию
        filtered.sort(key=lambda x: x.get(sort_by, 0), reverse=reverse)
        
        return filtered[:limit]
    
    def get_best_strategy(self, figi: Optional[str] = None) -> Optional[AdaptiveStrategy]:
        """
        Получить лучшую стратегию (как эталон)
        
        Args:
            figi: если указан, ищет лучшую стратегию для этого инструмента
        
        Returns:
            AdaptiveStrategy или None
        """
        if figi:
            # Ищем лучшую стратегию для конкретного инструмента
            strategies = self.find_all_strategies()
            figi_strategies = [s for s in strategies if s['figi'] == figi]
            
            if not figi_strategies:
                return None
            
            # Сортируем по fitness_score
            figi_strategies.sort(key=lambda x: x['fitness_score'], reverse=True)
            best_file = figi_strategies[0]['file']
        else:
            # Ищем лучшую стратегию вообще
            best_strategies = self.find_best_strategies(limit=1)
            if not best_strategies:
                return None
            best_file = best_strategies[0]['file']
        
        # Загружаем стратегию
        try:
            return load_optimized_strategy(best_file)
        except Exception as e:
            print(f"Ошибка загрузки стратегии из {best_file}: {e}")
            return None
    
    def get_strategy_as_reference(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Получить стратегию как эталон для сравнения
        
        Args:
            file_path: путь к файлу стратегии
        
        Returns:
            словарь с параметрами и метриками стратегии
        """
        try:
            strategy = load_optimized_strategy(file_path)
            if strategy:
                return {
                    'strategy': strategy,
                    'params': strategy.optimized_params,
                    'metrics': {
                        'fitness_score': strategy.optimized_params.fitness_score,
                        'total_profit_pct': strategy.optimized_params.total_profit_pct,
                        'sharpe_ratio': strategy.optimized_params.sharpe_ratio,
                        'max_drawdown_pct': strategy.optimized_params.max_drawdown_pct,
                        'win_rate': strategy.optimized_params.win_rate,
                        'total_trades': strategy.optimized_params.total_trades,
                    },
                    'figi': strategy.figi,
                    'name': strategy.name,
                }
        except Exception as e:
            print(f"Ошибка загрузки стратегии: {e}")
            return None
    
    def compare_with_best(self, new_strategy_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        Сравнить новую стратегию с лучшими
        
        Args:
            new_strategy_metrics: метрики новой стратегии
        
        Returns:
            словарь с результатами сравнения
        """
        best_strategies = self.find_best_strategies(limit=5)
        
        if not best_strategies:
            return {
                'is_better': True,
                'message': 'Нет сохраненных стратегий для сравнения',
            }
        
        # Сравниваем с лучшей
        best = best_strategies[0]
        
        comparison = {
            'is_better': False,
            'better_than': 0,
            'worse_than': 0,
            'best_strategy': best,
            'comparison': {},
        }
        
        # Сравниваем метрики
        metrics_to_compare = ['fitness_score', 'sharpe_ratio', 'total_profit_pct', 'win_rate']
        for metric in metrics_to_compare:
            new_value = new_strategy_metrics.get(metric, 0)
            best_value = best.get(metric, 0)
            comparison['comparison'][metric] = {
                'new': new_value,
                'best': best_value,
                'diff': new_value - best_value,
                'better': new_value > best_value,
            }
        
        # Подсчитываем, лучше ли новая стратегия
        better_count = sum(1 for m in comparison['comparison'].values() if m['better'])
        comparison['better_than'] = sum(1 for s in best_strategies if new_strategy_metrics.get('fitness_score', 0) > s.get('fitness_score', 0))
        comparison['worse_than'] = len(best_strategies) - comparison['better_than']
        comparison['is_better'] = better_count >= len(metrics_to_compare) / 2
        
        return comparison


