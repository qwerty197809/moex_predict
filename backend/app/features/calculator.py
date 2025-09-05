import pandas as pd
import numpy as np
import pandas_ta as ta
import logging

# Настройка логирования
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def prepare_advanced_features(df_ohlcv: pd.DataFrame, window_size: int = 60) -> pd.DataFrame:
    """
    Готовит расширенный набор признаков.
    df_ohlcv должен содержать колонки: 'time', 'open', 'high', 'low', 'close', 'volume'.
    'time' колонка должна быть datetime-типа.
    Возвращает DataFrame с одной строкой признаков для ПОСЛЕДНЕГО момента времени в df_ohlcv.
    """
    if not isinstance(df_ohlcv, pd.DataFrame):
        logger.error(f"Входные данные не являются DataFrame. Получен тип: {type(df_ohlcv)}")
        return pd.DataFrame()

    if df_ohlcv.empty or len(df_ohlcv) < window_size + 1:
        logger.warning(
            f"Недостаточно данных для расширенных признаков. Требуется {window_size + 1} строк, получено {len(df_ohlcv)}.")
        return pd.DataFrame()

    # Убедимся, что колонка 'time' существует и имеет правильный тип
    if "time" not in df_ohlcv.columns:
        logger.error("Колонка 'time' отсутствует во входном DataFrame.")
        return pd.DataFrame()
    try:
        # Приводим к datetime на всякий случай, хотя это должно быть сделано раньше
        df_ohlcv['time'] = pd.to_datetime(df_ohlcv['time'])
    except Exception as e:
        logger.error(f"Ошибка при преобразовании колонки 'time' в datetime: {e}")
        return pd.DataFrame()

    # Данные для расчета индикаторов (окно): window_size строк, предшествующих последней
    window_data_orig = df_ohlcv.iloc[-(window_size + 1): -1].copy()
    # Текущий момент (последний бар в переданном df_ohlcv)
    current_moment_data = df_ohlcv.iloc[-1].copy()

    if window_data_orig.empty:
        logger.warning(f"Окно для индикаторов пустое. Window size: {window_size}, df_ohlcv len: {len(df_ohlcv)}")
        return pd.DataFrame()

    # <<<--- КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: Устанавливаем 'time' как индекс для окна индикаторов --->>>
    try:
        # window_data_orig['time'] уже должен быть datetime
        window_for_indicators = window_data_orig.set_index('time', drop=True)
        window_for_indicators = window_for_indicators.sort_index()  # Дополнительная сортировка
    except Exception as e:
        logger.error(f"Ошибка при установке 'time' как индекса для window_for_indicators: {e}")
        return pd.DataFrame()
    # <<<--- КОНЕЦ КЛЮЧЕВОГО ИЗМЕНЕНИЯ --->>>

    required_cols = ['high', 'low', 'close', 'volume', 'open']
    for col in required_cols:
        if col not in window_for_indicators.columns:
            logger.error(f"Отсутствует колонка '{col}' в window_for_indicators.")
            return pd.DataFrame()

    features = {}
    features["time"] = current_moment_data["time"]  # Это Timestamp текущего бара
    features["current_open"] = current_moment_data["open"]
    features["current_high"] = current_moment_data["high"]
    features["current_low"] = current_moment_data["low"]
    features["current_close"] = current_moment_data["close"]
    features["current_volume"] = current_moment_data["volume"]

    # === Базовые признаки ===
    if len(window_for_indicators) >= 2:
        first_close = window_for_indicators["close"].iloc[0]
        last_close_in_window = window_for_indicators["close"].iloc[-1]
        features["price_ret_window"] = (last_close_in_window - first_close) / (first_close + 1e-9)
    else:
        features["price_ret_window"] = 0.0

    rsi_val = ta.rsi(window_for_indicators["close"], length=14)
    features["rsi"] = rsi_val.iloc[-1] if rsi_val is not None and not rsi_val.empty else 0.0

    sma_val = ta.sma(window_for_indicators["close"], length=20)
    features["sma20"] = sma_val.iloc[-1] if sma_val is not None and not sma_val.empty else current_moment_data["close"]

    macd_df = ta.macd(window_for_indicators["close"], fast=12, slow=26, signal=9)
    if macd_df is not None and not macd_df.empty:
        features["macd"] = macd_df.get(f"MACD_12_26_9", pd.Series([0.0])).iloc[-1]
        features["macd_signal"] = macd_df.get(f"MACDs_12_26_9", pd.Series([0.0])).iloc[-1]
        features["macd_hist"] = macd_df.get(f"MACDh_12_26_9", pd.Series([0.0])).iloc[-1]
    else:
        features["macd"] = 0.0
        features["macd_signal"] = 0.0
        features["macd_hist"] = 0.0

    features["std_close_window"] = window_for_indicators["close"].std(
        ddof=0) if not window_for_indicators.empty else 0.0  # ddof=0 для согласованности с numpy.std

    # === Продвинутые признаки ===
    stoch_df = ta.stoch(high=window_for_indicators["high"], low=window_for_indicators["low"],
                        close=window_for_indicators["close"], k=14, d=3, smooth_k=3)
    if stoch_df is not None and not stoch_df.empty:
        features["stoch_k"] = stoch_df.get("STOCHk_14_3_3", pd.Series([0.0])).iloc[-1]
        features["stoch_d"] = stoch_df.get("STOCHd_14_3_3", pd.Series([0.0])).iloc[-1]
    else:
        features["stoch_k"] = 0.0
        features["stoch_d"] = 0.0

    adx_df = ta.adx(window_for_indicators["high"], window_for_indicators["low"], window_for_indicators["close"],
                    length=14)
    if adx_df is not None and not adx_df.empty:
        features["adx"] = adx_df.get("ADX_14", pd.Series([0.0])).iloc[-1]
        features["dmp"] = adx_df.get("DMP_14", pd.Series([0.0])).iloc[-1]
        features["dmn"] = adx_df.get("DMN_14", pd.Series([0.0])).iloc[-1]
    else:
        features["adx"] = 0.0
        features["dmp"] = 0.0
        features["dmn"] = 0.0

    # VWAP - теперь window_for_indicators имеет DatetimeIndex
    vwap_val = ta.vwap(high=window_for_indicators["high"], low=window_for_indicators["low"],
                       close=window_for_indicators["close"], volume=window_for_indicators["volume"])
    features["vwap_window"] = vwap_val.iloc[-1] if vwap_val is not None and not vwap_val.empty else 0.0

    bb_df = ta.bbands(window_for_indicators["close"], length=20, std=2.0)
    if bb_df is not None and not bb_df.empty:
        features["bb_lower"] = bb_df.get("BBL_20_2.0", pd.Series([0.0])).iloc[-1]
        features["bb_middle"] = bb_df.get("BBM_20_2.0", pd.Series([0.0])).iloc[-1]
        features["bb_upper"] = bb_df.get("BBU_20_2.0", pd.Series([0.0])).iloc[-1]
        features["bb_bandwidth"] = bb_df.get("BBB_20_2.0", pd.Series([0.0])).iloc[-1]
        features["bb_percent"] = bb_df.get("BBP_20_2.0", pd.Series([0.0])).iloc[-1]
    else:
        features["bb_lower"] = 0.0
        features["bb_middle"] = 0.0
        features["bb_upper"] = 0.0
        features["bb_bandwidth"] = 0.0
        features["bb_percent"] = 0.0

    # Ichimoku Cloud - также ожидает DatetimeIndex для корректной работы с периодами
    ichi_df, _ = ta.ichimoku(high=window_for_indicators["high"], low=window_for_indicators["low"],
                             close=window_for_indicators["close"],
                             tenkan=9, kijun=26, senkou=52)
    if ichi_df is not None and not ichi_df.empty:
        features["ichimoku_span_a"] = ichi_df.get("ISA_9_26_52", pd.Series([0.0])).iloc[-1]
        features["ichimoku_span_b"] = ichi_df.get("ISB_9_26_52", pd.Series([0.0])).iloc[-1]
        features["ichimoku_tenkan"] = ichi_df.get("ITS_9", pd.Series([0.0])).iloc[-1]
        features["ichimoku_kijun"] = ichi_df.get("IKS_26", pd.Series([0.0])).iloc[-1]
    else:
        features["ichimoku_span_a"] = 0.0
        features["ichimoku_span_b"] = 0.0
        features["ichimoku_tenkan"] = 0.0
        features["ichimoku_kijun"] = 0.0

    if not window_for_indicators.empty:
        last_bar_in_window = window_for_indicators.iloc[-1]
        H = last_bar_in_window["high"]
        L = last_bar_in_window["low"]
        C = last_bar_in_window["close"]
        pivot = (H + L + C) / 3.0
        features["pivot"] = pivot
        features["pivot_r1"] = 2 * pivot - L
        features["pivot_s1"] = 2 * pivot - H
    else:
        features["pivot"] = 0.0
        features["pivot_r1"] = 0.0
        features["pivot_s1"] = 0.0

    features_df = pd.DataFrame([features])
    if "time" in features_df.columns:
        features_df['time'] = pd.to_datetime(features_df['time'])
        features_df = features_df.set_index("time")

    return features_df


if __name__ == "__main__":
    sample_data = {
        'time': pd.to_datetime([
            '2023-01-01 09:50:00', '2023-01-01 10:00:00', '2023-01-01 10:10:00',
            '2023-01-01 10:20:00', '2023-01-01 10:30:00', '2023-01-01 10:40:00',  # 6 строк для окна + 1 текущий
            '2023-01-01 10:50:00'
        ]),
        'open': [100, 101, 102, 103, 104, 105, 106],
        'high': [101, 102, 103, 104, 105, 106, 107],
        'low': [99, 100, 101, 102, 103, 104, 105],
        'close': [101, 102, 103, 104, 105, 106, 107],
        'volume': [1000, 1100, 1200, 1300, 1400, 1500, 1600]
    }
    sample_df_ohlcv = pd.DataFrame(sample_data)

    test_window_size = 5
    # Для window_size = 5, нам нужно 5+1 = 6 строк для prepare_advanced_features
    # Первая строка из этих 6 будет current_moment_data, а 5 предыдущих - окно.
    # Нет, наоборот: последняя строка из 6 - current_moment_data, а 5 предыдущих - окно.
    # Значит, df_ohlcv должен иметь 6 строк.

    # Если мы передаем 7 строк, а window_size=5:
    # df_ohlcv.iloc[-(5+1) : -1] -> это строки с индексами 1,2,3,4,5 (5 штук) -> window_data_orig
    # df_ohlcv.iloc[-1] -> это строка с индексом 6 -> current_moment_data

    # Передаем 6 строк, чтобы окно было 5, а текущий момент - последняя из 6.
    input_df_for_calc = sample_df_ohlcv.iloc[-(test_window_size + 1):].copy()  # Берем последние 6 строк

    logger.info(
        f"Тестирование prepare_advanced_features с window_size = {test_window_size} на {len(input_df_for_calc)} строках.")
    if len(input_df_for_calc) == test_window_size + 1:
        features_adv = prepare_advanced_features(input_df_for_calc, window_size=test_window_size)
        if not features_adv.empty:
            print("\nРассчитанные продвинутые признаки:")
            print(features_adv.to_string())
            print(f"\nИндекс DataFrame признаков: {features_adv.index}")
        else:
            print("Продвинутые признаки не рассчитаны.")
    else:
        print(f"Недостаточно данных для теста. Нужно {test_window_size + 1}, есть {len(input_df_for_calc)}")

    logger.info(f"\nТестирование с недостаточным количеством данных (3 строки, window_size=5):")
    short_df = sample_df_ohlcv.head(3)
    features_short = prepare_advanced_features(short_df, window_size=test_window_size)  # window_size=5
    if features_short.empty:
        print("Продвинутые признаки не рассчитаны (недостаточно данных) - это ожидаемо.")
    else:
        print("Ошибка: признаки рассчитаны на недостаточном количестве данных.")
