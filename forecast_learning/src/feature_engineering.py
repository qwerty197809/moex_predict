import logging
import pandas as pd
import numpy as np
import pandas_ta as ta

def prepare_intra_features(window, row):
    """
    Stoch, ADX, VWAP, Bollinger, Ichimoku, Pivot
    """
    if "time" in window.columns:
        window.set_index("time", inplace=True)
    window.sort_index(inplace=True)

    # Stochastic
    stoch_df= ta.stoch(high=window["high"],low=window["low"],close=window["close"],k=14,d=3)
    if stoch_df is not None and not stoch_df.empty:
        row["stochK"]= stoch_df.get("STOCHk_14_3_3",pd.Series([0])).iloc[-1]
        row["stochD"]= stoch_df.get("STOCHd_14_3_3",pd.Series([0])).iloc[-1]
    else:
        row["stochK"]=0
        row["stochD"]=0

    # ADX
    adx_df= ta.adx(window["high"], window["low"], window["close"], length=14)
    if adx_df is not None and not adx_df.empty:
        row["adx"]= adx_df.get("ADX_14",pd.Series([0])).iloc[-1]
        row["dmp"]= adx_df.get("DMP_14",pd.Series([0])).iloc[-1]
        row["dmn"]= adx_df.get("DMN_14",pd.Series([0])).iloc[-1]
    else:
        row["adx"]=0
        row["dmp"]=0
        row["dmn"]=0

    # VWAP
    vwap= ta.vwap(window["high"], window["low"], window["close"], window["volume"])
    row["vwap"]= vwap.iloc[-1] if (vwap is not None and not vwap.empty) else 0

    # Bollinger
    bb= ta.bbands(window["close"], length=20, std=2.0)
    if bb is not None and not bb.empty:
        row["bb_lower"]= bb.get("BBL_20_2.0",pd.Series([0])).iloc[-1]
        row["bb_middle"]=bb.get("BBM_20_2.0",pd.Series([0])).iloc[-1]
        row["bb_upper"]= bb.get("BBU_20_2.0",pd.Series([0])).iloc[-1]
    else:
        row["bb_lower"]=0
        row["bb_middle"]=0
        row["bb_upper"]=0

    # Ichimoku
    ichi= ta.ichimoku(window["high"], window["low"], window["close"])
    if isinstance(ichi, tuple) and len(ichi)==4:
        conv, base, spanA, spanB= ichi
        row["ichimoku_conv"]= conv.iloc[-1,0] if not conv.empty else 0
        row["ichimoku_base"]= base.iloc[-1,0] if not base.empty else 0
        row["ichimoku_spanA"]= spanA.iloc[-1,0] if not spanA.empty else 0
        row["ichimoku_spanB"]= spanB.iloc[-1,0] if not spanB.empty else 0
    else:
        row["ichimoku_conv"]=0
        row["ichimoku_base"]=0
        row["ichimoku_spanA"]=0
        row["ichimoku_spanB"]=0

    # Pivot
    H= window["high"].iloc[-1]
    L= window["low"].iloc[-1]
    C= window["close"].iloc[-1]
    pivot= (H+L+C)/3.0
    row["pivot"]= pivot
    row["r1"]= 2*pivot - L
    row["s1"]= 2*pivot - H

def prepare_dataset(df, window_size=60, use_intra=False):
    needed= {"time","open","high","low","close","volume"}
    missing= needed - set(df.columns)
    if missing:
        logging.warning(f"Missing columns => {missing}")

    df= df.dropna(subset=["time","close","volume"])
    df= df.sort_values("time").reset_index(drop=True)

    feats=[]
    for i in range(window_size, len(df)):
        window= df.iloc[i-window_size : i].copy()
        row={}
        row["time"]=   df.loc[i,"time"]
        row["close"]=  df.loc[i,"close"]
        row["volume"]= df.loc[i,"volume"]

        first_close= window["close"].iloc[0]
        last_close=  window["close"].iloc[-1]
        ret= (last_close - first_close)/(first_close+1e-9)
        row["price_ret"]= ret

        rsi_val= ta.rsi(window["close"], length=14)
        row["rsi"]= rsi_val.iloc[-1] if (rsi_val is not None and not rsi_val.empty) else 0

        sma_val= ta.sma(window["close"], length=20)
        row["sma20"]= sma_val.iloc[-1] if (sma_val is not None and not sma_val.empty) else df.loc[i,"close"]

        macd_df= ta.macd(window["close"])
        if macd_df is not None and not macd_df.empty:
            row["macd"]= macd_df.get("MACD_12_26_9",pd.Series([0])).iloc[-1]
            row["macd_signal"]= macd_df.get("MACDs_12_26_9",pd.Series([0])).iloc[-1]
        else:
            row["macd"]=0
            row["macd_signal"]=0

        row["std_close"]= window["close"].std()

        if use_intra:
            prepare_intra_features(window, row)

        feats.append(row)

    feat_df= pd.DataFrame(feats).dropna().reset_index(drop=True)
    return feat_df
