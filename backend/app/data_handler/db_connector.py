import sqlite3
from datetime import datetime, timedelta

import pandas as pd
import logging
from fastapi import HTTPException

# Импортируем наш объект настроек
from app.core.config import settings

# Настройка логирования
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def get_db_connection():
    """Устанавливает соединение с базой данных SQLite."""
    db_path = settings.DATA_PATH
    if not db_path.exists():
        logger.error(f"Файл базы данных не найден: {db_path}")
        # Это критическая ошибка, если БД должна существовать.
        raise FileNotFoundError(f"Файл базы данных не найден: {db_path}")
    try:
        conn = sqlite3.connect(db_path, check_same_thread=False)  # check_same_thread=False для FastAPI
        conn.row_factory = sqlite3.Row  # Позволяет обращаться к колонкам по имени
        logger.info(f"Установлено соединение с БД: {db_path}")
        return conn
    except sqlite3.Error as e:
        logger.error(f"Ошибка подключения к БД {db_path}: {e}")
        raise HTTPException(status_code=503, detail=f"Ошибка подключения к базе данных: {e}")


def fetch_ohlcv_data(
        conn: sqlite3.Connection,
        ticker: str,
        timeframe: str,
        start_datetime: str | None = None,  # Ожидаем "YYYY-MM-DD HH:MM:SS"
        end_datetime: str | None = None  # Ожидаем "YYYY-MM-DD HH:MM:SS"
) -> pd.DataFrame:
    """
    Извлекает OHLCV данные из таблицы SBER_10min за указанный период времени.
    Колонка 'begin' в БД используется для фильтрации.
    """

    table_name = "SBER_10min"  # Имя таблицы фиксировано для SBER 10min

    # Проверка существования таблицы
    cursor = conn.cursor()
    cursor.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table_name}';")
    if cursor.fetchone() is None:
        cursor.close()
        logger.error(f"Таблица '{table_name}' не найдена в базе данных {settings.DATA_PATH}")
        raise HTTPException(status_code=404, detail=f"Таблица '{table_name}' не найдена.")
    cursor.close()

    query = f"SELECT begin, open, high, low, close, volume, value, end FROM {table_name}"

    conditions = []
    params = {}

    if start_datetime:
        conditions.append("begin >= :start_datetime_param")
        params["start_datetime_param"] = start_datetime  # Используем строку напрямую
    if end_datetime:
        # Фильтруем по времени НАЧАЛА бара. Чтобы включить бар, который НАЧАЛСЯ в end_datetime,
        # используем begin <= end_datetime.
        conditions.append("begin <= :end_datetime_param")
        params["end_datetime_param"] = end_datetime  # Используем строку напрямую

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY begin ASC"

    logger.info(f"Выполнение SQL запроса: {query} с параметрами: {params}")

    try:
        df = pd.read_sql_query(query, conn, params=params)
        if "begin" in df.columns:
            df.rename(columns={"begin": "time"}, inplace=True)
            df["time"] = pd.to_datetime(df["time"])  # Преобразуем в datetime объекты Pandas

        # Проверка наличия основных колонок (опционально, для отладки)
        expected_cols = ["time", "open", "high", "low", "close", "volume"]
        for col in expected_cols:
            if col not in df.columns:
                logger.warning(f"Ожидаемая колонка '{col}' отсутствует в загруженных данных из '{table_name}'.")

        logger.info(f"Загружено {len(df)} строк из таблицы '{table_name}'.")
        if df.empty and (start_datetime or end_datetime):
            logger.warning(f"Нет данных для запроса: {query} с параметрами: {params}")
        return df
    except Exception as e:
        logger.error(f"Ошибка при выполнении запроса к БД или обработке данных: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ошибка при извлечении данных из БД: {str(e)}")


if __name__ == "__main__":
    # Пример для локального теста db_connector.py
    # Убедитесь, что config.py доступен и пути корректны
    # Запускать из папки backend: python -m app.data_handler.db_connector

    # Для этого теста нужно, чтобы settings.DATA_PATH указывал на вашу БД
    # from app.core.config import settings # Уже импортирован выше

    if not settings.DATA_PATH.exists():
        print(f"Файл БД не найден по пути: {settings.DATA_PATH}")
    else:
        print(f"Используется БД: {settings.DATA_PATH}")
        test_conn = None
        try:
            test_conn = get_db_connection()
            print("\nТест 1: Загрузка последних нескольких баров до конца датасета")
            # Твой последний бар начинается 2025-04-03 23:40:00
            test_end_dt = "2025-04-03 23:40:00"
            # Возьмем данные за час до этого
            end_dt_obj = datetime.strptime(test_end_dt, "%Y-%m-%d %H:%M:%S")
            test_start_dt = (end_dt_obj - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")

            df_test1 = fetch_ohlcv_data(test_conn, "SBER", "10min", start_datetime=test_start_dt,
                                        end_datetime=test_end_dt)
            print(f"Загружено {len(df_test1)} строк для диапазона {test_start_dt} - {test_end_dt}")
            if not df_test1.empty:
                print("Последние 5 загруженных строк:")
                print(df_test1.tail())

            print("\nТест 2: Загрузка данных за один конкретный бар (по времени начала)")
            specific_bar_start_time = "2025-04-03 22:30:00"
            df_test2 = fetch_ohlcv_data(test_conn, "SBER", "10min", start_datetime=specific_bar_start_time,
                                        end_datetime=specific_bar_start_time)
            print(f"Загружено {len(df_test2)} строк для времени {specific_bar_start_time}")
            if not df_test2.empty:
                print(df_test2)

        except Exception as e_test:
            print(f"Ошибка во время теста: {e_test}")
        finally:
            if test_conn:
                test_conn.close()
