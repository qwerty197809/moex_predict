import sqlite3
import logging
import pandas as pd
from moexalgo import Ticker, session
from datetime import datetime, timedelta

def fetch_data_sber_in_chunks(token, start_date, end_date, timeframe):
    """
    Шаговый запрос истор. данных SBER через moexalgo, обход ~10000-лимитов.
    Если есть уже таблица, не вызывать — load_existing_or_fetch сам разберётся.
    """
    session.TOKEN = token
    sber = Ticker("SBER")
    df_all = pd.DataFrame()

    dt_format = "%Y-%m-%d"
    dt_start = datetime.strptime(start_date, dt_format)
    dt_end   = datetime.strptime(end_date,   dt_format)
    if dt_start> dt_end:
        logging.warning("start_date> end_date => empty df.")
        return df_all

    step_delta = timedelta(days=31)
    current_dt = dt_start
    while current_dt<= dt_end:
        chunk_end= current_dt+ step_delta
        if chunk_end> dt_end:
            chunk_end= dt_end
        str_start= current_dt.strftime(dt_format)
        str_end  = chunk_end.strftime(dt_format)
        logging.info(f"[data_acquisition] chunk: {str_start}..{str_end}, tf={timeframe}")
        df_part= sber.candles(start=str_start, end=str_end, period=timeframe)
        if df_part is not None and not df_part.empty:
            logging.info(f"Fetched {len(df_part)} rows.")
            df_all= pd.concat([df_all, df_part], ignore_index=True)
        else:
            logging.info("No data chunk.")
        current_dt= chunk_end+ timedelta(days=1)
        if current_dt>dt_end:
            break

    df_all.drop_duplicates(subset=["begin","end","close"],keep="last", inplace=True)
    df_all.sort_values("begin", inplace=True)
    df_all.reset_index(drop=True, inplace=True)
    logging.info(f"Final fetched rows: {len(df_all)} for {timeframe}.")
    return df_all

def save_df_to_db(df, db_path, table_name):
    if df.empty:
        logging.warning(f"DataFrame empty => skip saving '{table_name}'.")
        return
    import sqlite3
    conn= sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()
    logging.info(f"Saved {len(df)} rows to '{table_name}' in {db_path}.")
