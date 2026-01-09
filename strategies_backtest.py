#!/usr/bin/env python3
"""
Модуль для бэктестинга торговых стратегий
"""
import numpy as np
from decimal import Decimal
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import csv
import json


@dataclass
class Candle:
    """Свеча для бэктестинга"""
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass
class Trade:
    """Сделка"""
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    quantity: int
    direction: str  # 'LONG' or 'SHORT'
    profit: Optional[float] = None
    profit_pct: Optional[float] = None


@dataclass
class BacktestResult:
    """Результат бэктестинга"""
    total_trades: int
    winning_trades: int
    losing_trades: int
    total_profit: float
    total_profit_pct: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    trades: List[Trade]
    equity_curve: List[float]
    final_balance: float
    # Расширенные метрики
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    profit_factor: float = 0.0
    average_win: float = 0.0
    average_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    win_rate: float = 0.0
    average_trade_duration_days: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    recovery_factor: float = 0.0
    expectancy: float = 0.0  # Математическое ожидание сделки
    risk_reward_ratio: float = 0.0
    filter_blocked_stats: Optional[Dict[str, Any]] = None  # Статистика блокировок фильтров


def calculate_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """
    Рассчитать ATR (Average True Range)
    
    Args:
        high: массив максимальных цен
        low: массив минимальных цен
        close: массив цен закрытия
        length: период ATR
    
    Returns:
        массив значений ATR
    """
    tr = np.zeros(len(high))
    tr[0] = high[0] - low[0]
    
    for i in range(1, len(high)):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i - 1])
        tr3 = abs(low[i] - close[i - 1])
        tr[i] = max(tr1, tr2, tr3)
    
    atr = np.zeros(len(high))
    atr[:length] = np.nan
    
    # Первое значение ATR - простая средняя TR
    atr[length] = np.mean(tr[1:length + 1])
    
    # Остальные значения - экспоненциальная средняя
    for i in range(length + 1, len(high)):
        atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    
    return atr


def backtest_strategy(
    candles: List[Candle],
    strategy: Any,  # Любая стратегия с методом get_signals()
    initial_balance: float = 100000.0,
    commission: float = 0.05,  # 0.05% комиссия
    use_percent_of_equity: bool = True,
    equity_percent: float = 100.0,  # 100% от баланса
) -> BacktestResult:
    """
    Бэктест стратегии
    
    Args:
        candles: список свечей
        strategy: стратегия для тестирования
        initial_balance: начальный баланс
        commission: комиссия в процентах (0.05 = 0.05%)
        use_percent_of_equity: использовать процент от баланса
        equity_percent: процент от баланса для сделки
    
    Returns:
        результат бэктестинга
    """
    # Получаем сигналы и статистику блокировок (если поддерживается)
    # Пробуем вызвать с collect_filter_stats=True (новый формат)
    try:
        signals_result = strategy.get_signals(candles, collect_filter_stats=True)
        if isinstance(signals_result, tuple) and len(signals_result) == 2:
            signals, filter_stats = signals_result
        else:
            signals = signals_result if isinstance(signals_result, list) else list(signals_result)
            filter_stats = {}
    except TypeError:
        # Обратная совместимость: если стратегия не поддерживает collect_filter_stats
        signals = strategy.get_signals(candles)
        filter_stats = {}
    
    balance = initial_balance
    position = 0  # количество акций
    entry_price = 0.0
    trades = []
    equity_curve = [balance]
    
    for signal in signals:
        if signal['action'] == 'BUY':
            if position == 0:  # Открываем LONG позицию
                if use_percent_of_equity:
                    cost = balance * (equity_percent / 100.0)
                    quantity = int(cost / signal['price'])
                else:
                    quantity = 1  # По умолчанию 1 лот
                
                if quantity > 0:
                    total_cost = quantity * signal['price']
                    commission_cost = total_cost * (commission / 100.0)
                    
                    if total_cost + commission_cost <= balance:
                        balance -= (total_cost + commission_cost)
                        position = quantity
                        entry_price = signal['price']
                        
                        trades.append(Trade(
                            entry_time=signal['time'],
                            exit_time=None,
                            entry_price=entry_price,
                            exit_price=None,
                            quantity=quantity,
                            direction='LONG',
                        ))
            
            elif position < 0:  # Закрываем SHORT позицию
                # Покупаем обратно акции для закрытия шорта
                buy_cost = abs(position) * signal['price']
                commission_cost = buy_cost * (commission / 100.0)
                
                # Прибыль шорта = (цена продажи - цена покупки) * количество - комиссии
                profit = (entry_price - signal['price']) * abs(position) - commission_cost - (abs(position) * entry_price * commission / 100.0)
                profit_pct = (profit / (abs(position) * entry_price)) * 100.0
                
                balance -= (buy_cost + commission_cost)
                balance += profit + (abs(position) * entry_price)  # Возвращаем залог + прибыль
                
                if trades:
                    last_trade = trades[-1]
                    last_trade.exit_time = signal['time']
                    last_trade.exit_price = signal['price']
                    last_trade.profit = profit
                    last_trade.profit_pct = profit_pct
                
                position = 0
                entry_price = 0.0
        
        elif signal['action'] == 'SELL':
            if position > 0:  # Закрываем LONG позицию
                revenue = position * signal['price']
                commission_cost = revenue * (commission / 100.0)
                balance += (revenue - commission_cost)
                
                profit = revenue - commission_cost - (position * entry_price) - (position * entry_price * commission / 100.0)
                profit_pct = (profit / (position * entry_price)) * 100.0
                
                if trades:
                    last_trade = trades[-1]
                    last_trade.exit_time = signal['time']
                    last_trade.exit_price = signal['price']
                    last_trade.profit = profit
                    last_trade.profit_pct = profit_pct
                
                position = 0
                entry_price = 0.0
            
            elif position == 0:  # Открываем SHORT позицию
                if use_percent_of_equity:
                    cost = balance * (equity_percent / 100.0)
                    quantity = int(cost / signal['price'])
                else:
                    quantity = 1  # По умолчанию 1 лот
                
                if quantity > 0:
                    # Для шорта: "продаём" акции которых нет, получаем деньги
                    # Но нужен залог (маржа) - упрощённо считаем 100% залог
                    margin_required = quantity * signal['price']
                    commission_cost = margin_required * (commission / 100.0)
                    
                    if margin_required + commission_cost <= balance:
                        balance -= commission_cost  # Только комиссия, залог "замораживается"
                        position = -quantity  # Отрицательная позиция = шорт
                        entry_price = signal['price']
                        
                        trades.append(Trade(
                            entry_time=signal['time'],
                            exit_time=None,
                            entry_price=entry_price,
                            exit_price=None,
                            quantity=quantity,
                            direction='SHORT',
                        ))
        
        # Обновляем кривую капитала
        current_equity = balance
        if position != 0 and len(candles) > 0:
            # Находим текущую цену
            current_price = candles[-1].close
            if position > 0:  # LONG
                current_equity = balance + position * current_price
            else:  # SHORT
                # Для шорта: прибыль = (entry_price - current_price) * quantity
                unrealized_pnl = (entry_price - current_price) * abs(position)
                current_equity = balance + unrealized_pnl
        
        equity_curve.append(current_equity)
    
    # Закрываем последнюю позицию если есть
    if position > 0 and len(candles) > 0:  # Закрываем LONG
        last_price = candles[-1].close
        revenue = position * last_price
        commission_cost = revenue * (commission / 100.0)
        balance += (revenue - commission_cost)
        
        profit = revenue - commission_cost - (position * entry_price) - (position * entry_price * commission / 100.0)
        profit_pct = (profit / (position * entry_price)) * 100.0
        
        if trades:
            last_trade = trades[-1]
            last_trade.exit_time = candles[-1].time
            last_trade.exit_price = last_price
            last_trade.profit = profit
            last_trade.profit_pct = profit_pct
    
    elif position < 0 and len(candles) > 0:  # Закрываем SHORT
        last_price = candles[-1].close
        buy_cost = abs(position) * last_price
        commission_cost = buy_cost * (commission / 100.0)
        
        profit = (entry_price - last_price) * abs(position) - commission_cost - (abs(position) * entry_price * commission / 100.0)
        profit_pct = (profit / (abs(position) * entry_price)) * 100.0
        
        balance -= (buy_cost + commission_cost)
        balance += profit + (abs(position) * entry_price)
        
        if trades:
            last_trade = trades[-1]
            last_trade.exit_time = candles[-1].time
            last_trade.exit_price = last_price
            last_trade.profit = profit
            last_trade.profit_pct = profit_pct
    
    # Расчет статистики
    completed_trades = [t for t in trades if t.exit_time is not None]
    winning_trades = [t for t in completed_trades if t.profit and t.profit > 0]
    losing_trades = [t for t in completed_trades if t.profit and t.profit <= 0]
    
    total_profit = balance - initial_balance
    total_profit_pct = (balance / initial_balance - 1) * 100.0
    
    # Max Drawdown
    if len(equity_curve) == 0:
        max_drawdown_pct = 0.0
        max_drawdown = 0.0
    else:
        equity_array = np.array(equity_curve)
        if len(equity_array) > 0:
            running_max = np.maximum.accumulate(equity_array)
            drawdown = (equity_array - running_max) / running_max * 100
            max_drawdown_pct = np.min(drawdown) if len(drawdown) > 0 else 0.0
            max_drawdown = initial_balance * (max_drawdown_pct / 100.0)
        else:
            max_drawdown_pct = 0.0
            max_drawdown = 0.0
    
    # Расчет расширенных метрик
    win_rate = (len(winning_trades) / len(completed_trades) * 100) if completed_trades else 0.0
    
    # Средние прибыль/убыток
    average_win = np.mean([t.profit for t in winning_trades]) if winning_trades and len(winning_trades) > 0 else 0.0
    average_loss = np.mean([abs(t.profit) for t in losing_trades]) if losing_trades and len(losing_trades) > 0 else 0.0
    
    # Максимальные прибыль/убыток
    largest_win = max([t.profit for t in winning_trades]) if winning_trades and len(winning_trades) > 0 else 0.0
    largest_loss = min([t.profit for t in losing_trades]) if losing_trades and len(losing_trades) > 0 else 0.0
    
    # Profit Factor
    total_wins = sum([t.profit for t in winning_trades]) if winning_trades else 0.0
    total_losses = abs(sum([t.profit for t in losing_trades])) if losing_trades else 0.0
    # Profit Factor = общая прибыль / общие убытки
    # Если нет убытков, но есть прибыли, используем более реалистичную формулу
    if total_losses > 0:
        profit_factor = total_wins / total_losses
    elif total_wins > 0:
        # Нет убытков - ограничиваем PF до разумного максимума (10)
        # Используем минимальный убыток как 1% от баланса для расчета
        estimated_avg_loss = initial_balance * 0.01  # Предполагаем средний убыток = 1% от баланса
        calculated_pf = total_wins / (estimated_avg_loss * len(completed_trades)) if completed_trades else total_wins / estimated_avg_loss
        profit_factor = min(10.0, calculated_pf)  # Ограничиваем PF до 10 для реалистичности
        # Ограничиваем до разумного максимума (10) для случаев с очень малым количеством сделок
        profit_factor = min(profit_factor, 10.0)
    else:
        profit_factor = 0.0
    
    # Математическое ожидание (Expectancy)
    expectancy = (win_rate / 100.0 * average_win) - ((100 - win_rate) / 100.0 * average_loss) if completed_trades else 0.0
    
    # Risk/Reward Ratio
    risk_reward_ratio = average_win / average_loss if average_loss > 0 else 0.0
    
    # Средняя длительность сделки (в днях)
    durations = []
    for trade in completed_trades:
        if trade.entry_time and trade.exit_time:
            duration = (trade.exit_time - trade.entry_time).total_seconds() / 86400  # дни
            durations.append(duration)
    average_trade_duration_days = np.mean(durations) if durations else 0.0
    
    # Максимальные серии побед/поражений
    max_consecutive_wins = 0
    max_consecutive_losses = 0
    current_wins = 0
    current_losses = 0
    
    for trade in completed_trades:
        if trade.profit and trade.profit > 0:
            current_wins += 1
            current_losses = 0
            max_consecutive_wins = max(max_consecutive_wins, current_wins)
        elif trade.profit and trade.profit <= 0:
            current_losses += 1
            current_wins = 0
            max_consecutive_losses = max(max_consecutive_losses, current_losses)
    
    # Sharpe Ratio (улучшенный с безрисковой ставкой)
    risk_free_rate = 0.0  # Можно настроить (например, 4% годовых = 0.04)
    if len(equity_curve) > 1:
        returns = np.diff(equity_curve) / equity_curve[:-1] * 100
        excess_returns = returns - (risk_free_rate / 252 * 100)  # Дневная безрисковая ставка
        sharpe_ratio = np.mean(excess_returns) / np.std(returns) if np.std(returns) > 0 else 0.0
    else:
        sharpe_ratio = 0.0
    
    # Sortino Ratio (учитывает только отрицательную волатильность)
    if len(equity_curve) > 1:
        returns = np.diff(equity_curve) / equity_curve[:-1] * 100
        excess_returns = returns - (risk_free_rate / 252 * 100)
        downside_returns = returns[returns < 0]
        downside_std = np.std(downside_returns) if len(downside_returns) > 0 else 0.0
        sortino_ratio = np.mean(excess_returns) / downside_std if downside_std > 0 else 0.0
    else:
        sortino_ratio = 0.0
    
    # Calmar Ratio (годовая доходность / максимальная просадка)
    if len(candles) > 0 and candles[0].time and candles[-1].time:
        total_days = (candles[-1].time - candles[0].time).days
        if total_days > 0:
            annual_return = (total_profit_pct / 100.0) * (365.0 / total_days) * 100
            calmar_ratio = annual_return / abs(max_drawdown_pct) if max_drawdown_pct != 0 else 0.0
        else:
            calmar_ratio = 0.0
    else:
        calmar_ratio = 0.0
    
    # Recovery Factor (общая прибыль / максимальная просадка)
    recovery_factor = total_profit / abs(max_drawdown) if max_drawdown != 0 else 0.0
    
    return BacktestResult(
        total_trades=len(completed_trades),
        winning_trades=len(winning_trades),
        losing_trades=len(losing_trades),
        total_profit=total_profit,
        total_profit_pct=total_profit_pct,
        max_drawdown=max_drawdown,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe_ratio,
        trades=completed_trades,
        equity_curve=equity_curve,
        final_balance=balance,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        profit_factor=profit_factor,
        average_win=average_win,
        average_loss=average_loss,
        largest_win=largest_win,
        largest_loss=largest_loss,
        win_rate=win_rate,
        average_trade_duration_days=average_trade_duration_days,
        max_consecutive_wins=max_consecutive_wins,
        max_consecutive_losses=max_consecutive_losses,
        recovery_factor=recovery_factor,
        expectancy=expectancy,
        risk_reward_ratio=risk_reward_ratio,
        filter_blocked_stats=filter_stats,
    )


def walk_forward_analysis(
    candles: List[Candle],
    strategy_class,
    strategy_params: Dict[str, Any],
    initial_balance: float = 100000.0,
    commission: float = 0.05,
    train_period_days: int = 365,
    test_period_days: int = 90,
    step_days: int = 30,
) -> Dict[str, Any]:
    """
    Walk-forward анализ - более реалистичный способ тестирования стратегий
    
    Args:
        candles: список свечей
        strategy_class: класс стратегии
        strategy_params: параметры стратегии
        initial_balance: начальный баланс
        commission: комиссия
        train_period_days: период обучения (дни)
        test_period_days: период тестирования (дни)
        step_days: шаг смещения (дни)
    
    Returns:
        результаты walk-forward анализа
    """
    if len(candles) < train_period_days + test_period_days:
        raise ValueError("Недостаточно данных для walk-forward анализа")
    
    # Сортируем свечи по времени
    sorted_candles = sorted(candles, key=lambda x: x.time)
    start_date = sorted_candles[0].time
    end_date = sorted_candles[-1].time
    
    results = []
    current_date = start_date
    
    while current_date + timedelta(days=train_period_days + test_period_days) <= end_date:
        train_end = current_date + timedelta(days=train_period_days)
        test_end = train_end + timedelta(days=test_period_days)
        
        # Разделяем на обучающую и тестовую выборки
        train_candles = [c for c in sorted_candles if current_date <= c.time < train_end]
        test_candles = [c for c in sorted_candles if train_end <= c.time < test_end]
        
        if len(train_candles) < 50 or len(test_candles) < 10:
            current_date += timedelta(days=step_days)
            continue
        
        # Тестируем на тестовой выборке
        strategy = strategy_class(**strategy_params)
        result = backtest_strategy(
            candles=test_candles,
            strategy=strategy,
            initial_balance=initial_balance,
            commission=commission,
        )
        
        results.append({
            'train_start': current_date,
            'train_end': train_end,
            'test_start': train_end,
            'test_end': test_end,
            'result': result,
        })
        
        current_date += timedelta(days=step_days)
    
    # Агрегируем результаты
    if not results:
        return {'error': 'Не удалось выполнить walk-forward анализ'}
    
    total_profit = sum([r['result'].total_profit for r in results])
    total_trades = sum([r['result'].total_trades for r in results])
    avg_profit_pct = np.mean([r['result'].total_profit_pct for r in results])
    avg_sharpe = np.mean([r['result'].sharpe_ratio for r in results])
    avg_max_dd = np.mean([r['result'].max_drawdown_pct for r in results])
    
    return {
        'periods': len(results),
        'total_profit': total_profit,
        'total_trades': total_trades,
        'average_profit_pct': avg_profit_pct,
        'average_sharpe_ratio': avg_sharpe,
        'average_max_drawdown_pct': avg_max_dd,
        'period_results': results,
    }


def export_backtest_results(
    result: BacktestResult,
    filepath: str,
    format: str = 'json',  # 'json' или 'csv'
):
    """
    Экспорт результатов бэктестинга в файл
    
    Args:
        result: результат бэктестинга
        filepath: путь к файлу
        format: формат экспорта ('json' или 'csv')
    """
    if format == 'json':
        # Экспорт метрик
        metrics = {
            'total_trades': result.total_trades,
            'winning_trades': result.winning_trades,
            'losing_trades': result.losing_trades,
            'win_rate': result.win_rate,
            'total_profit': result.total_profit,
            'total_profit_pct': result.total_profit_pct,
            'final_balance': result.final_balance,
            'max_drawdown': result.max_drawdown,
            'max_drawdown_pct': result.max_drawdown_pct,
            'sharpe_ratio': result.sharpe_ratio,
            'sortino_ratio': result.sortino_ratio,
            'calmar_ratio': result.calmar_ratio,
            'profit_factor': result.profit_factor,
            'average_win': result.average_win,
            'average_loss': result.average_loss,
            'largest_win': result.largest_win,
            'largest_loss': result.largest_loss,
            'average_trade_duration_days': result.average_trade_duration_days,
            'max_consecutive_wins': result.max_consecutive_wins,
            'max_consecutive_losses': result.max_consecutive_losses,
            'recovery_factor': result.recovery_factor,
            'expectancy': result.expectancy,
            'risk_reward_ratio': result.risk_reward_ratio,
        }
        
        # Экспорт сделок
        trades_data = []
        for trade in result.trades:
            trades_data.append({
                'entry_time': trade.entry_time.isoformat() if trade.entry_time else None,
                'exit_time': trade.exit_time.isoformat() if trade.exit_time else None,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'quantity': trade.quantity,
                'direction': trade.direction,
                'profit': trade.profit,
                'profit_pct': trade.profit_pct,
            })
        
        export_data = {
            'metrics': metrics,
            'trades': trades_data,
            'equity_curve': result.equity_curve,
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    elif format == 'csv':
        # Экспорт сделок в CSV
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Entry Time', 'Exit Time', 'Entry Price', 'Exit Price',
                'Quantity', 'Direction', 'Profit', 'Profit %'
            ])
            
            for trade in result.trades:
                writer.writerow([
                    trade.entry_time.isoformat() if trade.entry_time else '',
                    trade.exit_time.isoformat() if trade.exit_time else '',
                    trade.entry_price,
                    trade.exit_price,
                    trade.quantity,
                    trade.direction,
                    trade.profit,
                    trade.profit_pct,
                ])
        
        # Экспорт метрик в отдельный файл
        metrics_file = filepath.replace('.csv', '_metrics.csv')
        with open(metrics_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Total Trades', result.total_trades])
            writer.writerow(['Winning Trades', result.winning_trades])
            writer.writerow(['Losing Trades', result.losing_trades])
            writer.writerow(['Win Rate %', result.win_rate])
            writer.writerow(['Total Profit', result.total_profit])
            writer.writerow(['Total Profit %', result.total_profit_pct])
            writer.writerow(['Final Balance', result.final_balance])
            writer.writerow(['Max Drawdown', result.max_drawdown])
            writer.writerow(['Max Drawdown %', result.max_drawdown_pct])
            writer.writerow(['Sharpe Ratio', result.sharpe_ratio])
            writer.writerow(['Sortino Ratio', result.sortino_ratio])
            writer.writerow(['Calmar Ratio', result.calmar_ratio])
            writer.writerow(['Profit Factor', result.profit_factor])
            writer.writerow(['Average Win', result.average_win])
            writer.writerow(['Average Loss', result.average_loss])
            writer.writerow(['Largest Win', result.largest_win])
            writer.writerow(['Largest Loss', result.largest_loss])
            writer.writerow(['Average Trade Duration (days)', result.average_trade_duration_days])
            writer.writerow(['Max Consecutive Wins', result.max_consecutive_wins])
            writer.writerow(['Max Consecutive Losses', result.max_consecutive_losses])
            writer.writerow(['Recovery Factor', result.recovery_factor])
            writer.writerow(['Expectancy', result.expectancy])
            writer.writerow(['Risk/Reward Ratio', result.risk_reward_ratio])


def compare_strategies(
    candles: List[Candle],
    strategies: List[Tuple[Any, Dict[str, Any], str]],  # [(strategy_class, params, name), ...]
    initial_balance: float = 100000.0,
    commission: float = 0.05,
) -> Dict[str, Any]:
    """
    Сравнение нескольких стратегий на одних и тех же данных
    
    Args:
        candles: список свечей
        strategies: список стратегий [(класс, параметры, название), ...]
        initial_balance: начальный баланс
        commission: комиссия
    
    Returns:
        результаты сравнения
    """
    results = []
    
    for strategy_class, params, name in strategies:
        try:
            strategy = strategy_class(**params)
            result = backtest_strategy(
                candles=candles,
                strategy=strategy,
                initial_balance=initial_balance,
                commission=commission,
            )
            
            results.append({
                'name': name,
                'result': result,
            })
        except Exception as e:
            results.append({
                'name': name,
                'error': str(e),
            })
    
    # Сортируем по прибыли
    valid_results = [r for r in results if 'result' in r]
    valid_results.sort(key=lambda x: x['result'].total_profit_pct, reverse=True)
    
    comparison = {
        'strategies': results,
        'best_strategy': valid_results[0]['name'] if valid_results else None,
        'summary': []
    }
    
    # Создаем сводную таблицу
    for r in valid_results:
        comparison['summary'].append({
            'name': r['name'],
            'total_profit_pct': r['result'].total_profit_pct,
            'sharpe_ratio': r['result'].sharpe_ratio,
            'max_drawdown_pct': r['result'].max_drawdown_pct,
            'win_rate': r['result'].win_rate,
            'profit_factor': r['result'].profit_factor,
            'total_trades': r['result'].total_trades,
        })
    
    return comparison

