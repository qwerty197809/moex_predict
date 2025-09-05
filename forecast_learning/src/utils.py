import os
import logging
import sqlite3
import pandas as pd
import numpy as np

from .data_acquisition import fetch_data_sber_in_chunks, save_df_to_db

def db_connect(db_path):
    return sqlite3.connect(db_path)

def load_existing_or_fetch(ticker, timeframe, start_date, end_date, db_path):
    table_name= f"{ticker}_{timeframe}"
    conn= db_connect(db_path)
    try:
        df= pd.read_sql(f"SELECT * FROM {table_name}", conn, parse_dates=["begin","end"])
        conn.close()
        logging.info(f"Found existing table '{table_name}' => {len(df)} rows.")
        if "begin" in df.columns:
            df.rename(columns={"begin":"time"}, inplace=True)
        return df
    except:
        conn.close()
        logging.info(f"No table '{table_name}', fetching from MOEX..")
        dfnew= fetch_data_sber_in_chunks("", start_date, end_date, timeframe)
        if dfnew.empty:
            logging.warning("Fetched empty dataset!")
            return dfnew
        save_df_to_db(dfnew, db_path, table_name)
        # reread
        conn2= db_connect(db_path)
        df= pd.read_sql(f"SELECT * FROM {table_name}", conn2, parse_dates=["begin","end"])
        conn2.close()
        if "begin" in df.columns:
            df.rename(columns={"begin":"time"}, inplace=True)
        return df

def split_data(df, train_size=0.7, val_size=0.15):
    df= df.sort_values("time").reset_index(drop=True)
    n= len(df)
    t_end= int(n*train_size)
    v_end= t_end+ int(n*val_size)
    train_df= df.iloc[:t_end]
    val_df= df.iloc[t_end:v_end]
    test_df= df.iloc[v_end:]
    return train_df, val_df, test_df

def build_XY(df):
    drop_cols= ["time","close","cluster"]
    X= df.drop(columns=drop_cols, errors="ignore").copy()
    if X.shape[1]==0:
        X["dummy"]= np.arange(len(X), dtype=float)
    y= df["close"].values
    return X.values, y
