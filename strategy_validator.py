#!/usr/bin/env python3
"""
Модуль валидации стратегий
Проверяет стратегии на соответствие минимальным требованиям качества
"""
import json
import os
from typing import Tuple, Dict, Any
from dataclasses import dataclass


# Пороговые значения
MIN_TRADES_TRAIN = 10
MIN_TRADES_VALID = 5
MAX_VAL_DRAWDOWN = -15.0
MIN_VAL_PROFIT = 1.0
MIN_VAL_WINRATE = 30.0


@dataclass
class ValidationResult:
    """Результат валидации стратегии"""
    is_valid: bool
    reason: str
    failed_checks: list[str]


def is_valid_strategy(data: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Проверить, соответствует ли стратегия минимальным требованиям качества
    
    Args:
        data: словарь с данными стратегии (параметры и метрики)
            Может быть в двух форматах:
            - Новый формат: train_metrics и validation_metrics
            - Старый формат: params с метриками оптимизации + отдельные train_result и validation_result
    
    Returns:
        (is_valid, reason): кортеж (валидна ли стратегия, причина)
    """
    # Пробуем новый формат (train_metrics/validation_metrics)
    train = data.get("train_metrics", {})
    valid = data.get("validation_metrics", {})
    
    # Если нет нового формата, пробуем старый формат (params + результаты)
    if not train and not valid:
        params = data.get("params", {})
        train_result = data.get("train_result", {})
        val_result = data.get("validation_result", {})
        
        # Формируем train_metrics из params или train_result
        if params:
            train = {
                "trades": params.get("total_trades", 0),
                "profit": params.get("total_profit_pct", 0.0),
                "winrate": params.get("win_rate", 0.0),
                "max_drawdown": params.get("max_drawdown_pct", 0.0),
            }
        elif train_result:
            train = {
                "trades": train_result.get("total_trades", 0),
                "profit": train_result.get("total_profit_pct", 0.0),
                "winrate": train_result.get("win_rate", 0.0),
                "max_drawdown": train_result.get("max_drawdown_pct", 0.0),
            }
        
        # Формируем validation_metrics из validation_result
        if val_result:
            valid = {
                "trades": val_result.get("total_trades", 0),
                "profit": val_result.get("total_profit_pct", 0.0),
                "winrate": val_result.get("win_rate", 0.0),
                "max_drawdown": val_result.get("max_drawdown_pct", 0.0),
            }
    
    # Если все еще нет метрик, считаем невалидной
    if not train and not valid:
        return False, "Отсутствуют метрики"
    
    # Проверка на достаточное количество сделок
    train_trades = train.get("trades", 0)
    if train_trades < MIN_TRADES_TRAIN:
        return False, f"Мало сделок на обучении ({train_trades} < {MIN_TRADES_TRAIN})"
    
    valid_trades = valid.get("trades", 0)
    if valid_trades < MIN_TRADES_VALID:
        return False, f"Мало сделок на валидации ({valid_trades} < {MIN_TRADES_VALID})"
    
    # Проверка на переобучение (только если есть валидационные метрики)
    if valid:
        train_profit = train.get("profit", 0.0)
        val_profit = valid.get("profit", 0.0)
        
        # Проверка на переобучение: результаты должны быть похожими
        if train_profit > 0 and val_profit > 0:
            # Если validation < 30% от train - переобучение
            if val_profit < train_profit * 0.3:
                return False, f"Переобучение: валидация ({val_profit:.2f}%) < 30% от обучения ({train_profit:.2f}%)"
            # Если validation < 50% от train - предупреждение, но не блокируем
        elif train_profit > 0 and val_profit < 0:
            # Если train прибыль, а val убыток - сильное переобучение
            return False, f"Переобучение: обучение прибыльно ({train_profit:.2f}%), валидация убыточна ({val_profit:.2f}%)"
        
        if val_profit < MIN_VAL_PROFIT:
            return False, f"Нулевая или отрицательная прибыль на валидации ({val_profit:.2f}% < {MIN_VAL_PROFIT}%)"
        
        val_winrate = valid.get("winrate", 0.0)
        if val_winrate < MIN_VAL_WINRATE:
            return False, f"Слабый WinRate на валидации ({val_winrate:.2f}% < {MIN_VAL_WINRATE}%)"
        
        val_drawdown = valid.get("max_drawdown", 0.0)
        if val_drawdown < MAX_VAL_DRAWDOWN:
            return False, f"Слишком большая просадка на валидации ({val_drawdown:.2f}% < {MAX_VAL_DRAWDOWN}%)"
    
    return True, "OK"


def validate_strategy_detailed(data: Dict[str, Any]) -> ValidationResult:
    """
    Детальная проверка стратегии с возвратом списка неудавшихся проверок
    
    Args:
        data: словарь с данными стратегии
    
    Returns:
        ValidationResult с результатами проверки
    """
    train = data.get("train_metrics", {})
    valid = data.get("validation_metrics", {})
    failed_checks = []
    
    if not train and not valid:
        return ValidationResult(False, "Отсутствуют метрики", ["Отсутствуют метрики"])
    
    # Проверка на достаточное количество сделок
    if train.get("trades", 0) < MIN_TRADES_TRAIN:
        failed_checks.append(f"Мало сделок на обучении ({train.get('trades', 0)} < {MIN_TRADES_TRAIN})")
    
    if valid.get("trades", 0) < MIN_TRADES_VALID:
        failed_checks.append(f"Мало сделок на валидации ({valid.get('trades', 0)} < {MIN_TRADES_VALID})")
    
    # Проверка на переобучение
    val_profit = valid.get("profit", 0.0)
    if val_profit < MIN_VAL_PROFIT:
        failed_checks.append(f"Низкая прибыль на валидации ({val_profit:.2f}% < {MIN_VAL_PROFIT}%)")
    
    val_winrate = valid.get("winrate", 0.0)
    if val_winrate < MIN_VAL_WINRATE:
        failed_checks.append(f"Слабый WinRate на валидации ({val_winrate:.2f}% < {MIN_VAL_WINRATE}%)")
    
    val_drawdown = valid.get("max_drawdown", 0.0)
    if val_drawdown < MAX_VAL_DRAWDOWN:
        failed_checks.append(f"Слишком большая просадка на валидации ({val_drawdown:.2f}% < {MAX_VAL_DRAWDOWN}%)")
    
    is_valid = len(failed_checks) == 0
    reason = "OK" if is_valid else "; ".join(failed_checks)
    
    return ValidationResult(is_valid, reason, failed_checks)


def validate_strategy_file(filepath: str) -> Tuple[bool, str]:
    """
    Валидация стратегии из JSON файла
    
    Args:
        filepath: путь к JSON файлу со стратегией
    
    Returns:
        (is_valid, reason): кортеж (валидна ли стратегия, причина)
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return is_valid_strategy(data)
    except FileNotFoundError:
        return False, f"Файл не найден: {filepath}"
    except json.JSONDecodeError as e:
        return False, f"Ошибка парсинга JSON: {e}"
    except Exception as e:
        return False, f"Ошибка валидации: {e}"


def validate_all_strategies(folder: str = "strategies/") -> list[Tuple[str, bool, str]]:
    """
    Валидация всех стратегий в папке
    
    Args:
        folder: путь к папке со стратегиями
    
    Returns:
        список кортежей (имя файла, валидна ли, причина)
    """
    results = []
    
    if not os.path.exists(folder):
        return results
    
    for file in os.listdir(folder):
        if file.endswith(".json"):
            filepath = os.path.join(folder, file)
            is_valid, reason = validate_strategy_file(filepath)
            results.append((file, is_valid, reason))
    
    return results


if __name__ == "__main__":
    # Пример использования
    folder = "strategies/"
    results = validate_all_strategies(folder)
    
    for file, is_valid, reason in results:
        status = "✅" if is_valid else "❌"
        print(f"{file}: {status} — {reason}")

