#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скринер инструментов для автоматического отбора подходящих бумаг
Анализирует инструменты по критериям ликвидности, волатильности и пригодности для BreakoutStrategy
"""
import os
import sys
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
import numpy as np
import requests
from urllib.parse import urlencode

# Добавляем текущую директорию в PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from tinkoff.invest.sandbox.client import SandboxClient
except ImportError:
    # Если sandbox недоступен, используем обычный клиент
    from tinkoff.invest import Client as SandboxClient

from tinkoff.invest import CandleInterval, InstrumentIdType, InstrumentType
from tinkoff.invest.utils import quotation_to_decimal, money_to_decimal, now
from strategies_backtest import Candle as BacktestCandle

logger = logging.getLogger(__name__)


@dataclass
class InstrumentScore:
    """Оценка инструмента для торговли"""
    figi: str
    ticker: str
    name: str
    score: float  # Общий рейтинг (0-100)
    liquidity_score: float  # Оценка ликвидности (0-100)
    volatility_score: float  # Оценка волатильности (0-100)
    spread_score: float  # Оценка спреда (0-100)
    suitability_score: float  # Оценка пригодности для стратегии (0-100)
    avg_volume: float  # Средний объем торгов
    avg_atr: float  # Средний ATR
    avg_spread_pct: float  # Средний спред в процентах
    price: float  # Текущая цена
    issues: List[str]  # Список проблем/предупреждений


class InstrumentScreener:
    """
    Скринер инструментов для автоматического отбора подходящих бумаг
    """
    
    def __init__(
        self,
        token: str,
        min_avg_volume: float = 1000000.0,  # Минимальный средний объем (1 млн руб)
        min_atr_pct: float = 0.5,  # Минимальный ATR в процентах от цены (0.5%)
        max_spread_pct: float = 0.3,  # Максимальный спред (0.3%)
        min_price: float = 10.0,  # Минимальная цена (10 руб)
        max_price: float = 10000.0,  # Максимальная цена (10000 руб)
    ):
        """
        Args:
            token: токен Tinkoff API
            min_avg_volume: минимальный средний объем торгов (руб)
            min_atr_pct: минимальный ATR в процентах от цены
            max_spread_pct: максимальный спред в процентах
            min_price: минимальная цена инструмента
            max_price: максимальная цена инструмента
        """
        self.token = token
        self.min_avg_volume = min_avg_volume
        self.min_atr_pct = min_atr_pct
        self.max_spread_pct = max_spread_pct
        self.min_price = min_price
        self.max_price = max_price
        
        # Кэш для маппинга тикеров -> коды Finam
        self._finam_codes_cache: Dict[str, Optional[str]] = {}
    
    def _get_all_shares_impl(self, client) -> List[Dict[str, Any]]:
        """Внутренняя реализация получения списка акций"""
        instruments = []
        try:
            # Получаем все акции
            response = client.instruments.shares()
            
            blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                         'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
            
            blue_chips_in_response = []
            blue_chips_filtered_out = []
            
            for share in response.instruments:
                is_blue_chip = share.ticker.upper() in blue_chips
                
                # Логируем голубые фишки из ответа API
                if is_blue_chip:
                    blue_chips_in_response.append({
                        'ticker': share.ticker,
                        'exchange': share.exchange,
                        'api_trade_available_flag': share.api_trade_available_flag,
                        'figi': share.figi
                    })
                
                # Фильтруем только акции на МосБирже
                # ВАЖНО: для Sandbox API может быть ограниченный список инструментов
                # Для голубых фишек ослабляем фильтр (в Sandbox api_trade_available_flag может быть False)
                is_moex = (share.exchange == 'MOEX' or 
                          share.exchange == 'MOEX_MORNING' or 
                          share.exchange == 'MOEX_EVENING' or
                          'MOEX' in share.exchange.upper())
                
                # Для обычных инструментов: нужен MOEX И api_trade_available_flag
                # Для голубых фишек: достаточно MOEX (даже если api_trade_available_flag=False)
                should_include = False
                if is_blue_chip:
                    # Голубая фишка - добавляем если exchange MOEX (даже без api_trade_available_flag)
                    should_include = is_moex
                else:
                    # Обычный инструмент - нужен MOEX И api_trade_available_flag
                    should_include = is_moex and share.api_trade_available_flag
                
                if should_include:
                    instruments.append({
                        'figi': share.figi,
                        'ticker': share.ticker,
                        'name': share.name,
                        'lot': share.lot,
                        'currency': share.currency,
                        'exchange': share.exchange,
                    })
                elif is_blue_chip:
                    # Голубая фишка была отброшена - логируем причину
                    reason = []
                    if not is_moex:
                        reason.append(f"exchange={share.exchange} (не MOEX)")
                    if not share.api_trade_available_flag and not is_blue_chip:
                        # Для голубых фишек это не причина отбрасывания
                        pass
                    if reason:
                        blue_chips_filtered_out.append({
                            'ticker': share.ticker,
                            'reason': ', '.join(reason)
                        })
            
            logger.info(f"Найдено {len(instruments)} акций на МосБирже (после фильтрации)")
            
            # Логируем информацию о голубых фишках
            if blue_chips_in_response:
                logger.info(f"📊 Голубые фишки в ответе Tinkoff API ({len(blue_chips_in_response)} шт):")
                for bc in blue_chips_in_response:
                    logger.info(f"   {bc['ticker']}: exchange={bc['exchange']}, api_trade={bc['api_trade_available_flag']}, FIGI={bc['figi']}")
            else:
                logger.error(f"❌ КРИТИЧНО: Tinkoff API НЕ вернул ни одной голубой фишки!")
                logger.error(f"   Это означает, что либо Sandbox API не содержит голубые фишки,")
                logger.error(f"   либо они называются по-другому (другие тикеры)")
            
            if blue_chips_filtered_out:
                logger.warning(f"⚠️ Голубые фишки отброшены фильтром ({len(blue_chips_filtered_out)} шт):")
                for bc in blue_chips_filtered_out:
                    logger.warning(f"   {bc['ticker']}: причина - {bc['reason']}")
            
            # Проверяем наличие голубых фишек в итоговом списке
            found_blue_chips = [inst['ticker'] for inst in instruments if inst['ticker'].upper() in blue_chips]
            if found_blue_chips:
                logger.info(f"✅ В итоговом списке акций найдены голубые фишки ({len(found_blue_chips)} шт): {', '.join(found_blue_chips)}")
            else:
                logger.error(f"❌ В итоговом списке акций НЕ найдено голубых фишек!")
                if blue_chips_in_response:
                    logger.error(f"   Голубые фишки были в ответе API, но отброшены фильтром!")
                else:
                    logger.error(f"   Голубые фишки отсутствуют в ответе Sandbox API!")
            
            return instruments
        except Exception as e:
            logger.error(f"Ошибка в _get_all_shares_impl: {e}", exc_info=True)
            return []
    
    def get_all_shares(self) -> List[Dict[str, Any]]:
        """
        Получить список всех акций, доступных для торговли
        
        Returns:
            список словарей с информацией об инструментах
        """
        try:
            logger.info(f"[SCREENER] Получение списка акций... (токен: {len(self.token) if self.token else 0} символов)")
            with SandboxClient(self.token) as client:
                result = self._get_all_shares_impl(client)
                logger.info(f"[SCREENER] Получено {len(result)} акций")
                return result
        except Exception as e:
            logger.error(f"[SCREENER] Ошибка при получении списка акций: {e}", exc_info=True)
            logger.error(f"[SCREENER] Тип ошибки: {type(e).__name__}")
            return []
    
    def calculate_atr(self, candles: List[BacktestCandle], period: int = 14) -> float:
        """
        Рассчитать средний ATR за период
        
        Args:
            candles: список свечей
            period: период для расчета ATR
        
        Returns:
            средний ATR
        """
        if len(candles) < period + 1:
            return 0.0
        
        highs = [c.high for c in candles]
        lows = [c.low for c in candles]
        closes = [c.close for c in candles]
        
        true_ranges = []
        for i in range(1, len(candles)):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i-1]),
                abs(lows[i] - closes[i-1])
            )
            true_ranges.append(tr)
        
        if len(true_ranges) < period:
            return np.mean(true_ranges) if true_ranges else 0.0
        
        # ATR = среднее TR за период
        atr_values = []
        for i in range(period - 1, len(true_ranges)):
            atr_values.append(np.mean(true_ranges[i - period + 1:i + 1]))
        
        return np.mean(atr_values) if atr_values else 0.0
    
    def _get_finam_code(self, ticker: str) -> Optional[str]:
        """
        Получить код Finam для тикера МосБиржи
        Использует кэш, статический маппинг и попытку динамического получения
        
        Args:
            ticker: тикер инструмента (например, SBER)
        
        Returns:
            код Finam или None
        """
        ticker_upper = ticker.upper()
        
        # Проверяем кэш
        if ticker_upper in self._finam_codes_cache:
            return self._finam_codes_cache[ticker_upper]
        
        # Расширенный маппинг популярных инструментов МосБиржи
        # Основан на реальных кодах Finam для МосБиржи
        finam_codes = {
            # Голубые фишки
            'SBER': '3',      # Сбербанк
            'GAZP': '16842',  # Газпром
            'LKOH': '8',      # Лукойл
            'YNDX': '25',     # Яндекс
            'NVTK': '17370',  # Новатэк
            'GMKN': '17598',  # Норникель
            'TATN': '6',      # Татнефть
            'ROSN': '17273',  # Роснефть
            'ALRS': '81820',  # Алроса
            'VTBR': '19081',  # ВТБ
            'PLZL': '17137',  # Полюс
            'MOEX': '152798', # Московская биржа
            'SNGS': '4',      # Сургутнефтегаз
            'CHMF': '16136',  # Северсталь
            'RTKM': '152308', # Ростелеком
            'NLMK': '17086',  # НЛМК
            'AFLT': '29',     # Аэрофлот
            'MTSS': '15523',  # МТС
            'IRAO': '20516',  # Интер РАО
            'MGNT': '17086',  # Магнит
            # Дополнительные ликвидные инструменты
            'FIVE': '15965',  # X5 Retail
            'POLY': '17584',  # Polymetal
            'HYDR': '20504',  # РусГидро
            'FEES': '20505',  # ФСК ЕЭС
            'AFKS': '19717',  # АФК Система
            'PHOR': '81114',  # ФосАгро
            'PIKK': '18654',  # ПИК
            'UPRO': '18584',  # Юнипро
            'TCSG': '16782',  # ТКС Холдинг
            'MAGN': '16782',  # ММК
            'ENPG': '17085',  # ЭН+ Груп
            'OGKB': '17085',  # ОГК-2
            'SBERP': '3',     # Сбербанк-п (привилегированные акции)
            # Дополнительные инструменты
            'BAZA': '182292', # ПАО ГК «БАЗИС» (найден по результатам)
        }
        
        code = finam_codes.get(ticker_upper)
        
        # Сохраняем в кэш (даже если None)
        self._finam_codes_cache[ticker_upper] = code
        
        return code
    
    def _get_candles_from_finam(
        self,
        ticker: str,
        from_date: datetime,
        to_date: datetime,
        interval: CandleInterval = CandleInterval.CANDLE_INTERVAL_HOUR,
    ) -> Optional[List[BacktestCandle]]:
        """
        Получить свечи через Finam API
        
        Args:
            ticker: тикер инструмента (например, SBER)
            from_date: начальная дата
            to_date: конечная дата
            interval: интервал свечей
        
        Returns:
            список BacktestCandle или None
        """
        try:
            # Получаем код Finam (если есть в маппинге)
            finam_code = self._get_finam_code(ticker)
            
            # Проверка для голубых фишек
            blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                         'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
            is_blue_chip = ticker.upper() in blue_chips
            
            if not finam_code and is_blue_chip:
                logger.error(f"{ticker}: КРИТИЧЕСКАЯ ОШИБКА! Код Finam не найден для голубой фишки!")
                logger.error(f"{ticker}: Без кода Finam запрос к API не сработает. Проверьте маппинг кодов.")
                # Все равно пробуем, но это скорее всего не сработает
                logger.warning(f"{ticker}: Пробуем запрос без кода Finam (вероятно, не сработает)")
            
            if finam_code:
                logger.info(f"{ticker}: используем код Finam: {finam_code}")
            elif not is_blue_chip:
                logger.debug(f"{ticker}: код Finam не найден в маппинге, пробуем без кода")
            
            # Маппинг интервалов Tinkoff -> Finam (в минутах)
            interval_map = {
                CandleInterval.CANDLE_INTERVAL_HOUR: 60,      # 60 минут = 1 час
                CandleInterval.CANDLE_INTERVAL_DAY: 24 * 60,  # 1440 минут = 1 день
                CandleInterval.CANDLE_INTERVAL_4_HOUR: 240,   # 240 минут = 4 часа
                CandleInterval.CANDLE_INTERVAL_15_MIN: 15,    # 15 минут
                CandleInterval.CANDLE_INTERVAL_5_MIN: 5,      # 5 минут
                CandleInterval.CANDLE_INTERVAL_1_MIN: 1,      # 1 минута
            }
            finam_interval = interval_map.get(interval, 60)
            
            # Формируем запрос к Finam API
            # Документация: https://www.finam.ru/profile/moex-akcii/sber/export/
            # Обязательные параметры:
            #   em - код эмитента (обязательно для акций!)
            #   market - рынок (1 = МосБиржа)
            #   code - тикер
            #   period - период свечи в минутах (или p)
            
            params = {
                'market': 1,  # 1 = МосБиржа
                'code': ticker,
                'df': from_date.day,
                'mf': from_date.month - 1,  # Finam использует 0-11 для месяцев (0 = январь, 11 = декабрь)
                'yf': from_date.year,
                'dt': to_date.day,
                'mt': to_date.month - 1,
                'yt': to_date.year,
                'p': finam_interval,  # период свечи в минутах
                'e': '.csv',
                'cn': ticker,
                'dtf': 1,  # формат даты: 1 = DD.MM.YYYY
                'tmf': 1,  # формат времени: 1 = HH:MM:SS
                'MSOR': 0, # 0 = время начала свечи, 1 = время конца свечи
                'mstime': 'on',  # московское время
                'mstimever': 1,  # версия времени
                'sep': 1,  # разделитель полей: 1 = запятая, 2 = точка, 3 = точка с запятой
                'sep2': 1, # разделитель разрядов: 1 = нет, 2 = точка, 3 = запятая
                'datf': 1, # формат данных: 1 = TICKER, PER, DATE, TIME, OPEN, HIGH, LOW, CLOSE, VOL
            }
            
            # Код эмитента (em) ОБЯЗАТЕЛЕН для акций!
            if finam_code:
                try:
                    params['em'] = int(finam_code)
                    logger.debug(f"{ticker}: используем код Finam: {finam_code}")
                except (ValueError, TypeError):
                    logger.warning(f"{ticker}: неверный формат кода Finam: {finam_code}, пробуем как строку")
                    params['em'] = str(finam_code)
            else:
                # БЕЗ КОДА ЭМИТЕНТА Finam НЕ РАБОТАЕТ для акций!
                logger.warning(f"{ticker}: код Finam не найден - запрос может не сработать")
            
            # Finam API использует универсальный endpoint export9.out
            url = f"https://export.finam.ru/export9.out?{urlencode(params)}"
            
            logger.info(f"{ticker}: запрос к Finam API: {url[:150]}...")
            
            response = requests.get(url, timeout=30)
            
            # Проверяем, что ответ успешный и содержит данные
            if response.status_code != 200:
                logger.warning(f"{ticker}: Finam вернул статус {response.status_code}, ответ: {response.text[:200]}")
                return None
            
            # Проверяем, что ответ не пустой и не содержит ошибку
            if not response.text or len(response.text.strip()) < 10:
                logger.warning(f"{ticker}: пустой ответ от Finam")
                return None
            
            # Проверяем на ошибки в ответе (HTML страница ошибки или текст ошибки)
            response_lower = response.text.lower()
            if any(keyword in response_lower for keyword in ['error', 'ошибка', '<html', '<!doctype', 'not found', '404']):
                blue_chips_check = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN']
                if ticker.upper() in blue_chips_check:
                    logger.error(f"{ticker}: ОШИБКА в ответе Finam! Первые 500 символов: {response.text[:500]}")
                    logger.error(f"{ticker}: URL запроса: {url[:200]}")
                else:
                    logger.warning(f"{ticker}: ошибка в ответе Finam (возможно, инструмент не найден или нет кода): {response.text[:200]}")
                return None
            
            # Парсим CSV ответ
            lines = response.text.strip().split('\n')
            if len(lines) < 2:  # Заголовок + минимум 1 строка данных
                logger.warning(f"{ticker}: недостаточно данных от Finam (строк: {len(lines)})")
                if len(lines) > 0:
                    logger.warning(f"{ticker}: первые строки ответа: {lines[:3]}")
                return None
            
            # Логируем первые строки для диагностики (только для первых нескольких инструментов)
            if ticker.upper() in ['SBER', 'GAZP', 'LKOH', 'TATN']:
                logger.info(f"{ticker}: первые 3 строки от Finam: {lines[:3]}")
            
            candles = []
            for line in lines[1:]:  # Пропускаем заголовок
                if not line.strip():
                    continue
                parts = line.split(',')
                if len(parts) < 9:
                    continue
                
                try:
                    # Формат Finam CSV: TICKER, PER, DATE, TIME, OPEN, HIGH, LOW, CLOSE, VOL
                    date_str = parts[2]
                    time_str = parts[3]
                    
                    # Пробуем разные форматы даты
                    try:
                        # Формат: YYYYMMDD HHMMSS
                        dt = datetime.strptime(f"{date_str} {time_str}", "%Y%m%d %H%M%S")
                    except ValueError:
                        # Альтернативный формат: DD.MM.YYYY HH:MM:SS
                        try:
                            dt = datetime.strptime(f"{date_str} {time_str}", "%d.%m.%Y %H:%M:%S")
                        except ValueError:
                            # Еще один вариант: YYYY-MM-DD HH:MM:SS
                            dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
                    
                    candles.append(BacktestCandle(
                        time=dt,
                        open=float(parts[4]),
                        high=float(parts[5]),
                        low=float(parts[6]),
                        close=float(parts[7]),
                        volume=int(float(parts[8])) if parts[8] and parts[8].strip() else 0,
                    ))
                except (ValueError, IndexError) as e:
                    logger.warning(f"{ticker}: ошибка парсинга строки Finam: {line[:100]}... - {e}")
                    # Пропускаем только первые несколько ошибок, чтобы не засорять логи
                    if len(candles) == 0:
                        logger.warning(f"{ticker}: первые строки не распарсились, возможно неверный формат CSV")
                    continue
            
            if candles:
                logger.info(f"{ticker}: получено {len(candles)} свечей от Finam API")
            else:
                logger.warning(f"{ticker}: не удалось распарсить данные от Finam")
            
            return candles if candles else None
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"{ticker}: ошибка сетевого запроса к Finam: {e}")
            return None
        except Exception as e:
            logger.warning(f"{ticker}: ошибка получения данных от Finam: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def analyze_instrument(
        self,
        figi: str,
        days: int = 30,
        interval: CandleInterval = CandleInterval.CANDLE_INTERVAL_HOUR,
        retry_count: int = 3,
        retry_delay: float = 2.0,
    ) -> Optional[InstrumentScore]:
        """
        Проанализировать инструмент по критериям
        
        Args:
            figi: FIGI инструмента
            days: количество дней истории для анализа
            interval: интервал свечей
            retry_count: количество попыток при ошибках сети
            retry_delay: задержка между попытками (секунды)
        
        Returns:
            InstrumentScore или None, если не удалось проанализировать
        """
        import time
        
        for attempt in range(retry_count):
            try:
                # Используем контекстный менеджер для клиента
                with SandboxClient(self.token) as client:
                    result = self._analyze_instrument_impl(client, figi, days, interval)
                    # Если результат None и это первая попытка, логируем
                    if result is None and attempt == 0:
                        logger.debug(f"analyze_instrument вернул None для {figi} на первой попытке")
                    return result
            except Exception as e:
                error_msg = str(e).lower()
                
                # Проверяем на ошибки сети/VPN
                if any(keyword in error_msg for keyword in ['timeout', 'connection', 'network', 'unreachable', 'refused', 'reset']):
                    if attempt < retry_count - 1:
                        logger.warning(f"[VPN/NETWORK] Ошибка сети для {figi} (попытка {attempt + 1}/{retry_count}): {e}. Повтор через {retry_delay}с...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        logger.error(f"[VPN/NETWORK] Не удалось подключиться к {figi} после {retry_count} попыток. Возможно, проблема с VPN или сетью.")
                        return None
                else:
                    # Другие ошибки - не повторяем
                    logger.warning(f"Ошибка при анализе {figi}: {e}")
                    return None
        
        return None
    
    def _analyze_instrument_impl(
        self,
        client,
        figi: str,
        days: int = 30,
        interval: CandleInterval = CandleInterval.CANDLE_INTERVAL_HOUR,
    ) -> Optional[InstrumentScore]:
        """
        Внутренняя реализация анализа инструмента
        """
        try:
            # Получаем информацию об инструменте
            try:
                instrument = client.instruments.get_instrument_by(
                    id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_FIGI,
                    id=figi
                )
                ticker = instrument.instrument.ticker
                name = instrument.instrument.name
            except Exception as e:
                logger.warning(f"Не удалось получить информацию об инструменте {figi}: {e}")
                return None
            
            # Получаем текущую цену
            try:
                last_price = client.market_data.get_last_prices(figi=[figi])
                if not last_price.last_prices:
                    logger.warning(f"{ticker} ({figi}): Нет данных о цене")
                    return None
                current_price = float(quotation_to_decimal(last_price.last_prices[0].price))
            except Exception as e:
                logger.warning(f"{ticker} ({figi}): Не удалось получить цену: {e}")
                return None
            
            # Проверка цены
            blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                         'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
            is_blue_chip = ticker.upper() in blue_chips
            
            if current_price < self.min_price or current_price > self.max_price:
                if is_blue_chip:
                    logger.warning(f"{ticker}: цена {current_price:.2f} вне диапазона [{self.min_price}, {self.max_price}] - ВНИМАНИЕ: голубая фишка!")
                else:
                    logger.debug(f"{ticker}: цена {current_price:.2f} вне диапазона [{self.min_price}, {self.max_price}]")
                return None
            
            if is_blue_chip:
                logger.info(f"{ticker}: цена {current_price:.2f} в допустимом диапазоне, продолжаем анализ...")
            
            # Получаем исторические свечи
            # ОПТИМИЗАЦИЯ: Используем Finam как первичный источник (больше данных, надежнее)
            # Tinkoff используем только как fallback
            to_date = now()
            from_date = to_date - timedelta(days=days)
            
            candles = None
            data_source = None
            
            # Сначала пробуем Finam (первичный источник)
            logger.info(f"{ticker}: попытка получить свечи от Finam API...")
            candles = self._get_candles_from_finam(ticker, from_date, to_date, interval)
            
            if candles and len(candles) >= 20:
                data_source = "Finam"
                logger.info(f"{ticker}: получено {len(candles)} свечей от Finam API (первичный источник)")
            else:
                # Fallback на Tinkoff, если Finam не дал данных или их недостаточно
                logger.info(f"{ticker}: Finam не дал достаточно данных ({len(candles) if candles else 0} свечей), пробуем Tinkoff API...")
                try:
                    candles_response = client.market_data.get_candles(
                        instrument_id=figi,
                        from_=from_date,
                        to=to_date,
                        interval=interval
                    )
                    
                    if candles_response.candles and len(candles_response.candles) >= 20:
                        data_source = "Tinkoff"
                        logger.info(f"{ticker}: получено {len(candles_response.candles)} свечей от Tinkoff API (fallback)")
                        
                        # Конвертируем свечи Tinkoff в BacktestCandle
                        candles = []
                        for candle in candles_response.candles:
                            candles.append(BacktestCandle(
                                time=candle.time,
                                open=float(quotation_to_decimal(candle.open)),
                                high=float(quotation_to_decimal(candle.high)),
                                low=float(quotation_to_decimal(candle.low)),
                                close=float(quotation_to_decimal(candle.close)),
                                volume=candle.volume,
                            ))
                    else:
                        logger.warning(f"{ticker}: Tinkoff API также не дал достаточно данных ({len(candles_response.candles) if candles_response.candles else 0} свечей)")
                except Exception as e:
                    logger.warning(f"{ticker}: ошибка получения свечей от Tinkoff: {e}")
            
            # Проверяем, получили ли мы достаточно данных
            blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                         'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
            is_blue_chip = ticker.upper() in blue_chips
            
            if not candles or len(candles) < 20:
                if is_blue_chip:
                    logger.error(f"{ticker}: недостаточно свечей ({len(candles) if candles else 0}), требуется минимум 20 - ВНИМАНИЕ: голубая фишка!")
                    logger.error(f"{ticker}: период запроса: {from_date.date()} - {to_date.date()} ({days} дней), интервал: {interval}")
                    if data_source:
                        logger.error(f"{ticker}: источник данных: {data_source}")
                    else:
                        logger.error(f"{ticker}: данные не получены ни от Finam, ни от Tinkoff")
                else:
                    logger.warning(f"{ticker}: недостаточно свечей ({len(candles) if candles else 0}), требуется минимум 20")
                    logger.warning(f"{ticker}: период запроса: {from_date.date()} - {to_date.date()} ({days} дней), интервал: {interval}")
                    if data_source:
                        logger.warning(f"{ticker}: источник данных: {data_source}")
                    else:
                        logger.warning(f"{ticker}: данные не получены ни от Finam, ни от Tinkoff")
                return None
            
            logger.debug(f"{ticker}: использованы данные от {data_source} API ({len(candles)} свечей)")
            
            logger.debug(f"{ticker}: конвертировано {len(candles)} свечей")
            
            if len(candles) < 20:  # Минимум данных для анализа
                logger.warning(f"{ticker}: недостаточно свечей ({len(candles)}), требуется минимум 20")
                logger.warning(f"{ticker}: период запроса: {from_date.date()} - {to_date.date()} ({days} дней), интервал: {interval}")
                logger.warning(f"{ticker}: попробуйте увеличить период (days) или использовать другой интервал")
                return None
            
            logger.debug(f"{ticker}: получено {len(candles)} свечей для анализа (достаточно)")
            
            # Анализируем метрики
            volumes = [c.volume for c in candles]
            avg_volume = np.mean(volumes) if volumes else 0.0
            avg_volume_rub = avg_volume * current_price  # Объем в рублях
            
            # Рассчитываем ATR
            avg_atr = self.calculate_atr(candles, period=14)
            avg_atr_pct = (avg_atr / current_price * 100) if current_price > 0 else 0.0
            
            # Рассчитываем спред (используем high-low как приближение)
            spreads = []
            for candle in candles:
                if candle.close > 0:
                    spread_pct = ((candle.high - candle.low) / candle.close) * 100
                    spreads.append(spread_pct)
            avg_spread_pct = np.mean(spreads) if spreads else 0.0
            
            # Оценки по критериям (0-100)
            issues = []
            
            # 1. Оценка ликвидности (объем)
            if avg_volume_rub >= self.min_avg_volume * 2:
                liquidity_score = 100.0
            elif avg_volume_rub >= self.min_avg_volume:
                liquidity_score = 50.0 + (avg_volume_rub / self.min_avg_volume - 1) * 50.0
            else:
                liquidity_score = (avg_volume_rub / self.min_avg_volume) * 50.0
                issues.append(f"Низкая ликвидность: {avg_volume_rub/1000000:.1f}М руб/день")
            
            # 2. Оценка волатильности (ATR)
            if avg_atr_pct >= self.min_atr_pct * 2:
                volatility_score = 100.0
            elif avg_atr_pct >= self.min_atr_pct:
                volatility_score = 50.0 + ((avg_atr_pct / self.min_atr_pct) - 1) * 50.0
            else:
                volatility_score = (avg_atr_pct / self.min_atr_pct) * 50.0
                issues.append(f"Низкая волатильность: ATR {avg_atr_pct:.2f}%")
            
            # 3. Оценка спреда
            if avg_spread_pct <= self.max_spread_pct * 0.5:
                spread_score = 100.0
            elif avg_spread_pct <= self.max_spread_pct:
                spread_score = 100.0 - ((avg_spread_pct - self.max_spread_pct * 0.5) / (self.max_spread_pct * 0.5)) * 50.0
            else:
                spread_score = max(0.0, 50.0 - ((avg_spread_pct - self.max_spread_pct) / self.max_spread_pct) * 50.0)
                issues.append(f"Высокий спред: {avg_spread_pct:.2f}%")
            
            # 4. Оценка пригодности для BreakoutStrategy
            # Комбинируем все факторы
            suitability_score = (liquidity_score * 0.3 + 
                                volatility_score * 0.4 + 
                                spread_score * 0.3)
            
            # Дополнительные проверки
            if avg_volume_rub < self.min_avg_volume:
                suitability_score *= 0.5  # Сильный штраф за низкую ликвидность
            
            if avg_atr_pct < self.min_atr_pct:
                suitability_score *= 0.5  # Сильный штраф за низкую волатильность
            
            if avg_spread_pct > self.max_spread_pct:
                suitability_score *= 0.7  # Штраф за высокий спред
            
            # Общий рейтинг (взвешенная сумма)
            # ПРИОРИТЕТ: Объем (ликвидность) - главный критерий (50%)
            # Чем больше объем, тем выше шанс получить прибыль
            total_score = (liquidity_score * 0.50 +  # Объем - главный критерий (50%)
                          volatility_score * 0.25 +  # Волатильность (25%)
                          spread_score * 0.15 +      # Спред (15%)
                          suitability_score * 0.10)  # Пригодность (10%)
            
            return InstrumentScore(
                figi=figi,
                ticker=ticker,
                name=name,
                score=total_score,
                liquidity_score=liquidity_score,
                volatility_score=volatility_score,
                spread_score=spread_score,
                suitability_score=suitability_score,
                avg_volume=avg_volume_rub,
                avg_atr=avg_atr,
                avg_spread_pct=avg_spread_pct,
                price=current_price,
                issues=issues,
            )
        
        except Exception as e:
            logger.error(f"Ошибка при анализе инструмента {figi}: {e}", exc_info=True)
            return None
    
    def screen_instruments(
        self,
        max_instruments: int = 50,
        min_score: float = 0.0,  # Минимальный рейтинг для включения (0 = без фильтра)
        top_count: Optional[int] = None,  # Количество топ инструментов для возврата (None = все)
        days: int = 30,
        interval: CandleInterval = CandleInterval.CANDLE_INTERVAL_HOUR,
    ) -> List[InstrumentScore]:
        """
        Просканировать все доступные инструменты и вернуть лучшие
        
        Args:
            max_instruments: максимальное количество инструментов для анализа
            min_score: минимальный рейтинг для включения в результат (0 = без фильтра)
            top_count: количество топ инструментов для возврата (None = все подходящие)
            days: количество дней истории для анализа
            interval: интервал свечей
        
        Returns:
            список InstrumentScore, отсортированный по рейтингу (лучшие первыми, с максимальным рейтингом)
        """
        logger.info("=" * 60)
        logger.info("🔍 ЗАПУСК СКРИНЕРА ИНСТРУМЕНТОВ")
        logger.info("=" * 60)
        
        # Получаем список всех акций
        shares = self.get_all_shares()
        
        if not shares:
            logger.warning("Не найдено акций для анализа")
            return []
        
        logger.info(f"Найдено {len(shares)} акций. Анализируем первые {max_instruments}...")
        
        # Логируем первые 10 тикеров для диагностики
        first_tickers = [s['ticker'] for s in shares[:10]]
        logger.info(f"Первые 10 тикеров в списке: {', '.join(first_tickers)}")
        
        # Проверяем наличие голубых фишек во ВСЕМ списке (не только первые max_instruments)
        blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                     'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
        
        # Все голубые фишки в списке
        all_blue_chips_in_list = [s['ticker'] for s in shares if s['ticker'].upper() in blue_chips]
        if all_blue_chips_in_list:
            logger.info(f"📊 Всего голубых фишек во ВСЕМ списке ({len(shares)} акций): {', '.join(all_blue_chips_in_list)}")
        else:
            logger.error(f"❌ КРИТИЧНО: Во ВСЕМ списке акций НЕ найдено ни одной голубой фишки!")
            logger.error(f"   Это означает проблему с получением списка из Tinkoff API или фильтрацией")
        
        # Голубые фишки в первых max_instruments
        found_blue_chips = [s['ticker'] for s in shares[:max_instruments] if s['ticker'].upper() in blue_chips]
        if found_blue_chips:
            logger.info(f"📊 Голубые фишки в первых {max_instruments} для анализа: {', '.join(found_blue_chips)}")
        else:
            logger.warning(f"⚠️ В первых {max_instruments} инструментах НЕ найдено голубых фишек!")
            if all_blue_chips_in_list:
                # Находим позиции голубых фишек в списке
                blue_chip_positions = []
                for i, s in enumerate(shares):
                    if s['ticker'].upper() in blue_chips:
                        blue_chip_positions.append(f"{s['ticker']}(#{i+1})")
                logger.warning(f"   Голубые фишки находятся позже в списке: {', '.join(blue_chip_positions[:10])}")
        
        # ПРИОРИТИЗАЦИЯ: Перемещаем голубые фишки в начало списка
        # Это гарантирует, что они будут анализироваться первыми
        blue_chip_shares = [s for s in shares if s['ticker'].upper() in blue_chips]
        other_shares = [s for s in shares if s['ticker'].upper() not in blue_chips]
        
        # Сортируем голубые фишки по важности (SBER, GAZP, LKOH и т.д. первыми)
        blue_chip_priority = {ticker: i for i, ticker in enumerate(blue_chips)}
        blue_chip_shares.sort(key=lambda x: blue_chip_priority.get(x['ticker'].upper(), 999))
        
        # Объединяем: сначала голубые фишки, потом остальные
        shares = blue_chip_shares + other_shares
        
        if blue_chip_shares:
            logger.info(f"✅ ПРИОРИТИЗАЦИЯ: Перемещено {len(blue_chip_shares)} голубых фишек в начало списка")
            logger.info(f"   Порядок голубых фишек: {', '.join([s['ticker'] for s in blue_chip_shares[:10]])}")
        
        # Анализируем инструменты
        scores = []
        analyzed = 0
        low_score_count = 0  # Инструменты с рейтингом ниже минимума
        no_data_count = 0    # Инструменты без данных
        
        errors_count = 0
        blue_chips_found_in_analysis = []  # Отслеживаем голубые фишки при анализе
        
        for i, share in enumerate(shares[:max_instruments]):
            figi = share['figi']
            ticker = share['ticker']
            is_blue_chip = ticker.upper() in blue_chips
            
            if is_blue_chip:
                blue_chips_found_in_analysis.append(ticker)
            
            try:
                prefix = "🔵 ГОЛУБАЯ ФИШКА: " if is_blue_chip else ""
                logger.info(f"{prefix}[{i+1}/{min(len(shares), max_instruments)}] Анализ {ticker} ({figi})...")
                
                score = self.analyze_instrument(figi, days=days, interval=interval)
                
                if score:
                    analyzed += 1
                    # Добавляем все инструменты с рейтингом (фильтр по min_score применятся позже)
                    scores.append(score)
                    if min_score > 0 and score.score >= min_score:
                        logger.info(f"  ✅ {ticker}: рейтинг {score.score:.1f}/100 "
                                  f"(объем: {score.avg_volume/1000000:.1f}М руб, "
                                  f"ликвидность: {score.liquidity_score:.1f}, "
                                  f"волатильность: {score.volatility_score:.1f}, "
                                  f"спред: {score.spread_score:.1f})")
                    elif min_score > 0:
                        low_score_count += 1
                        logger.info(f"  ⚠️ {ticker}: рейтинг {score.score:.1f} < {min_score} (будет отфильтрован)")
                    else:
                        logger.info(f"  ✅ {ticker}: рейтинг {score.score:.1f}/100 "
                                  f"(объем: {score.avg_volume/1000000:.1f}М руб, "
                                  f"ликвидность: {score.liquidity_score:.1f}, "
                                  f"волатильность: {score.volatility_score:.1f}, "
                                  f"спред: {score.spread_score:.1f})")
                else:
                    no_data_count += 1
                    errors_count += 1
                    # Для голубых фишек логируем как warning, для остальных - info
                    blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                                 'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
                    if ticker.upper() in blue_chips:
                        logger.warning(f"  ❌ {ticker}: не удалось проанализировать (нет данных) - ВНИМАНИЕ: голубая фишка!")
                    else:
                        logger.info(f"  ❌ {ticker}: не удалось проанализировать (нет данных)")
            except Exception as e:
                errors_count += 1
                no_data_count += 1
                blue_chips = ['SBER', 'GAZP', 'LKOH', 'TATN', 'YNDX', 'GMKN', 'ROSN', 'NVTK', 'CHMF', 'PLZL', 
                             'ALRS', 'VTBR', 'MOEX', 'SNGS', 'RTKM', 'NLMK', 'AFLT', 'MTSS', 'IRAO', 'MGNT']
                if ticker.upper() in blue_chips:
                    logger.error(f"  ❌ {ticker}: ошибка при анализе: {e} - ВНИМАНИЕ: голубая фишка!")
                else:
                    logger.warning(f"  ❌ {ticker}: ошибка при анализе: {e}")
        
        # Логируем итоговую статистику по голубым фишкам
        if blue_chips_found_in_analysis:
            logger.info(f"🔵 Всего голубых фишек в анализе: {len(blue_chips_found_in_analysis)}")
            logger.info(f"🔵 Список голубых фишек: {', '.join(blue_chips_found_in_analysis)}")
            blue_chips_with_score = [s.ticker for s in scores if s.ticker.upper() in blue_chips]
            if blue_chips_with_score:
                logger.info(f"🔵 Голубые фишки с рейтингом: {', '.join(blue_chips_with_score)}")
            else:
                logger.warning(f"🔵 ⚠️ НИ ОДНА голубая фишка не получила рейтинг! Все отброшены на этапе анализа.")
        else:
            logger.warning(f"🔵 ⚠️ Голубые фишки НЕ попали в список для анализа (первые {max_instruments} инструментов)")
        
        # Сортируем по объему торгов (приоритет 1), затем по общему рейтингу
        # Чем больше объем, тем выше шанс получить прибыль
        scores.sort(key=lambda x: (x.avg_volume, x.score), reverse=True)
        
        # Применяем фильтр по минимальному рейтингу, если задан
        if min_score > 0:
            filtered_scores = [s for s in scores if s.score >= min_score]
            scores = filtered_scores
            filter_info = f" (рейтинг ≥ {min_score})"
        else:
            filter_info = " (без фильтра по рейтингу)"
        
        # Ограничиваем количество возвращаемых инструментов (топ-N)
        if top_count is not None and top_count > 0:
            scores = scores[:top_count]
            top_info = f", возвращаем топ-{top_count}"
        else:
            top_info = ""
        
        logger.info("=" * 60)
        logger.info(f"📊 РЕЗУЛЬТАТЫ СКРИНИНГА")
        logger.info("=" * 60)
        logger.info(f"Всего инструментов для анализа: {max_instruments}")
        logger.info(f"Успешно проанализировано: {analyzed} инструментов")
        logger.info(f"  - Всего проанализировано: {analyzed}")
        if min_score > 0:
            logger.info(f"  - С рейтингом ≥ {min_score}: {len(scores)}{top_info}")
            logger.info(f"  - С рейтингом < {min_score}: {low_score_count}")
        else:
            logger.info(f"  - Всего с рейтингом: {len(scores)}{top_info}")
        logger.info(f"  - Без данных/ошибки: {no_data_count}")
        logger.info(f"Возвращаем {len(scores)} инструментов{filter_info}")
        logger.info(f"Сортировка: по объему торгов (приоритет), затем по рейтингу")
        
        if analyzed < max_instruments * 0.3:
            logger.warning("⚠️  ВНИМАНИЕ: Проанализировано менее 30% инструментов!")
            logger.warning("   Возможны проблемы с сетью, VPN или API Tinkoff. Проверьте подключение.")
        elif errors_count > analyzed * 0.5:
            logger.warning("⚠️  ВНИМАНИЕ: Более 50% инструментов не удалось проанализировать!")
            logger.warning("   Возможны проблемы с сетью, VPN или API Tinkoff.")
        
        if scores:
            logger.info("\nТОП-10 инструментов (сортировка по объему торгов):")
            for i, score in enumerate(scores[:10], 1):
                avg_atr_pct = (score.avg_atr / score.price * 100) if score.price > 0 else 0.0
                logger.info(f"{i:2d}. {score.ticker:8s} | {score.name[:40]:40s} | "
                          f"Объем: {score.avg_volume/1000000:6.1f}М руб | "
                          f"Рейтинг: {score.score:5.1f} | "
                          f"ATR: {avg_atr_pct:5.2f}% | "
                          f"Спред: {score.avg_spread_pct:5.2f}%")
                if score.issues:
                    logger.info(f"    ⚠️ Проблемы: {', '.join(score.issues)}")
        
        return scores


def screen_instruments_for_strategy(
    token: str,
    max_instruments: int = 50,
    min_score: float = 0.0,  # Минимальный рейтинг для фильтра (0 = без фильтра)
    top_count: Optional[int] = None,  # Количество топ инструментов для возврата (None = все)
    days: int = 30,
    interval: CandleInterval = CandleInterval.CANDLE_INTERVAL_HOUR,
) -> List[Dict[str, Any]]:
    """
    Удобная функция для скрининга инструментов
    
    Args:
        token: токен Tinkoff API
        max_instruments: максимальное количество инструментов для анализа
        min_score: минимальный рейтинг для фильтра (0 = без фильтра)
        top_count: количество топ инструментов для возврата (None = все подходящие)
        days: количество дней истории
        interval: интервал свечей
    
    Returns:
        список словарей с результатами скрининга (отсортированы по убыванию рейтинга)
    """
    screener = InstrumentScreener(token)
    scores = screener.screen_instruments(
        max_instruments=max_instruments,
        min_score=min_score,
        top_count=top_count,
        days=days,
        interval=interval,
    )
    
    # Конвертируем в словари для удобства
    return [
        {
            'figi': s.figi,
            'ticker': s.ticker,
            'name': s.name,
            'score': s.score,
            'liquidity_score': s.liquidity_score,
            'volatility_score': s.volatility_score,
            'spread_score': s.spread_score,
            'suitability_score': s.suitability_score,
            'avg_volume_rub': s.avg_volume,
            'avg_atr': s.avg_atr,
            'avg_atr_pct': (s.avg_atr / s.price * 100) if s.price > 0 else 0.0,
            'avg_spread_pct': s.avg_spread_pct,
            'price': s.price,
            'issues': s.issues,
        }
        for s in scores
    ]


if __name__ == "__main__":
    # Пример использования
    import os
    token = os.getenv("INVEST_TOKEN")
    if not token:
        print("Установите переменную окружения INVEST_TOKEN")
        sys.exit(1)
    
    logging.basicConfig(level=logging.INFO)
    
    results = screen_instruments_for_strategy(
        token=token,
        max_instruments=20,
        min_score=60.0,
        days=30,
    )
    
    print(f"\nНайдено {len(results)} подходящих инструментов:")
    for result in results[:10]:
        print(f"{result['ticker']:8s} | {result['name'][:40]:40s} | Рейтинг: {result['score']:.1f}")

