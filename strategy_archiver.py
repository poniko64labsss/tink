#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль для архивирования и управления стратегиями
- Сравнивает новую стратегию с предыдущей по FIGI
- Перемещает старую в архив, если новая лучше
- Очищает архив, оставляя только 5 лучших стратегий
"""
import os
import json
import shutil
from typing import Optional, List, Dict, Tuple
from datetime import datetime
from strategy_optimizer import load_optimized_strategy, AdaptiveStrategy
import logging

logger = logging.getLogger(__name__)


def get_strategy_score(strategy: AdaptiveStrategy) -> float:
    """
    Вычисляет комплексный score стратегии для сравнения
    
    Args:
        strategy: Стратегия для оценки
    
    Returns:
        Комплексный score (чем выше, тем лучше)
    """
    params = strategy.optimized_params
    
    # Используем валидационную прибыль как основной критерий
    # Если валидации нет, используем train прибыль
    profit = params.total_profit_pct
    
    # Учитываем количество сделок (больше сделок = лучше для статистики)
    trades_bonus = min(params.total_trades / 100.0, 1.0) * 5.0  # Максимум +5 баллов
    
    # Учитываем Sharpe ratio
    sharpe_bonus = max(params.sharpe_ratio * 10, 0)  # Максимум +10 баллов при Sharpe=1
    
    # Учитываем win rate
    winrate_bonus = (params.win_rate / 100.0) * 3.0  # Максимум +3 балла при 100% win rate
    
    # Штраф за большой drawdown
    drawdown_penalty = abs(params.max_drawdown_pct) * 0.5  # Штраф за каждый % drawdown
    
    score = profit + trades_bonus + sharpe_bonus + winrate_bonus - drawdown_penalty
    
    return score


def find_best_strategy_for_figi(figi: str, strategies_dir: str = "strategies") -> Optional[Tuple[str, AdaptiveStrategy]]:
    """
    Находит лучшую стратегию для данного FIGI
    
    Args:
        figi: FIGI инструмента
        strategies_dir: Директория со стратегиями
    
    Returns:
        Tuple[имя файла, стратегия] или None
    """
    if not os.path.exists(strategies_dir):
        return None
    
    best_file = None
    best_strategy = None
    best_score = float('-inf')
    
    for filename in os.listdir(strategies_dir):
        if not filename.endswith('.json'):
            continue
        
        # Пропускаем архивные файлы
        if filename.startswith('archive_'):
            continue
        
        filepath = os.path.join(strategies_dir, filename)
        
        try:
            strategy = load_optimized_strategy(filepath)
            if strategy.figi == figi:
                score = get_strategy_score(strategy)
                if score > best_score:
                    best_score = score
                    best_file = filename
                    best_strategy = strategy
        except Exception as e:
            logger.warning(f"Не удалось загрузить стратегию {filename}: {e}")
            continue
    
    if best_file and best_strategy:
        return (best_file, best_strategy)
    return None


def archive_strategy(filepath: str, archive_dir: str = "strategies/archive") -> bool:
    """
    Перемещает стратегию в архив
    
    Args:
        filepath: Путь к файлу стратегии
        archive_dir: Директория архива
    
    Returns:
        True если успешно, False иначе
    """
    try:
        # Создаем директорию архива, если не существует
        os.makedirs(archive_dir, exist_ok=True)
        
        filename = os.path.basename(filepath)
        archive_filename = f"archive_{filename}"
        archive_path = os.path.join(archive_dir, archive_filename)
        
        # Перемещаем файл
        shutil.move(filepath, archive_path)
        logger.info(f"Стратегия {filename} перемещена в архив: {archive_path}")
        return True
    except Exception as e:
        logger.error(f"Ошибка при архивировании стратегии {filepath}: {e}")
        return False


def clean_archive(figi: str, keep_count: int = 5, archive_dir: str = "strategies/archive") -> int:
    """
    Очищает архив, оставляя только N лучших стратегий для данного FIGI
    
    Args:
        figi: FIGI инструмента
        keep_count: Количество стратегий для сохранения
        archive_dir: Директория архива
    
    Returns:
        Количество удаленных стратегий
    """
    if not os.path.exists(archive_dir):
        return 0
    
    archived_strategies = []
    
    # Собираем все архивные стратегии для данного FIGI
    for filename in os.listdir(archive_dir):
        if not filename.endswith('.json') or not filename.startswith('archive_'):
            continue
        
        filepath = os.path.join(archive_dir, filename)
        
        try:
            strategy = load_optimized_strategy(filepath)
            if strategy.figi == figi:
                score = get_strategy_score(strategy)
                archived_strategies.append((score, filepath, filename))
        except Exception as e:
            logger.warning(f"Не удалось загрузить архивную стратегию {filename}: {e}")
            continue
    
    # Сортируем по score (лучшие первыми)
    archived_strategies.sort(key=lambda x: x[0], reverse=True)
    
    # Удаляем все, кроме первых N
    deleted_count = 0
    for score, filepath, filename in archived_strategies[keep_count:]:
        try:
            os.remove(filepath)
            logger.info(f"Удалена архивная стратегия {filename} (score: {score:.2f})")
            deleted_count += 1
        except Exception as e:
            logger.error(f"Ошибка при удалении архивной стратегии {filepath}: {e}")
    
    return deleted_count


def process_new_strategy(
    new_strategy: AdaptiveStrategy,
    new_filepath: str,
    strategies_dir: str = "strategies",
    archive_dir: str = "strategies/archive"
) -> Dict[str, any]:
    """
    Обрабатывает новую стратегию: сравнивает с предыдущей, архивирует старую если нужно
    
    Args:
        new_strategy: Новая стратегия
        new_filepath: Путь к файлу новой стратегии
        strategies_dir: Директория со стратегиями
        archive_dir: Директория архива
    
    Returns:
        Словарь с информацией о результате обработки
    """
    result = {
        'new_is_better': False,
        'old_archived': False,
        'old_file': None,
        'deleted_from_archive': 0,
        'new_score': 0.0,
        'old_score': 0.0,
    }
    
    figi = new_strategy.figi
    new_score = get_strategy_score(new_strategy)
    result['new_score'] = new_score
    
    # Ищем предыдущую лучшую стратегию для этого FIGI
    best_old = find_best_strategy_for_figi(figi, strategies_dir)
    
    if best_old:
        old_file, old_strategy = best_old
        old_score = get_strategy_score(old_strategy)
        result['old_score'] = old_score
        result['old_file'] = old_file
        
        # Сравниваем результаты
        if new_score > old_score:
            result['new_is_better'] = True
            
            # Архивируем старую стратегию
            old_filepath = os.path.join(strategies_dir, old_file)
            if os.path.exists(old_filepath):
                if archive_strategy(old_filepath, archive_dir):
                    result['old_archived'] = True
                    logger.info(f"Старая стратегия {old_file} (score: {old_score:.2f}) архивирована. Новая стратегия (score: {new_score:.2f}) лучше.")
                else:
                    logger.warning(f"Не удалось архивировать старую стратегию {old_file}")
        else:
            logger.info(f"Новая стратегия (score: {new_score:.2f}) хуже старой (score: {old_score:.2f}). Старая остается основной.")
    else:
        logger.info(f"Не найдена предыдущая стратегия для {figi}. Новая стратегия становится основной.")
        result['new_is_better'] = True
    
    # Очищаем архив, оставляя только 5 лучших
    deleted_count = clean_archive(figi, keep_count=5, archive_dir=archive_dir)
    result['deleted_from_archive'] = deleted_count
    
    return result

