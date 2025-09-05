import logging
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd

from src import feature_engineering

def evaluate_regression_ext(y_true, y_pred, prefix=""):
    mae= mean_absolute_error(y_true, y_pred)
    mse= mean_squared_error(y_true, y_pred)
    rmse= mse**0.5
    mape= np.mean(np.abs((y_true - y_pred)/(y_true+1e-9)))*100
    logging.info(f"{prefix} => MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}%")
    with open("output/metrics.txt","a",encoding="utf-8") as f:
        f.write(f"{prefix} => MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}%\n")

def analyze_shap(model, X_df, out_path="output/shap_summary.png"):
    try:
        import shap
        explainer= shap.TreeExplainer(model)
        shap_values= explainer.shap_values(X_df)
        plt.figure(figsize=(14,8), dpi=150)
        shap.summary_plot(shap_values, X_df, show=False)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logging.info(f"SHAP summary => {out_path}")
    except Exception as e:
        logging.warning(f"SHAP analysis failed: {e}")

def plot_val_prediction(y_true, y_pred, out_path="output/val_prediction.png"):
    plt.figure(figsize=(14,7), dpi=150)
    plt.plot(y_true, label="Actual", color="blue")
    plt.plot(y_pred, label="Predicted", color="red", linestyle="--")
    plt.title("Val: Actual vs Predicted")
    plt.legend()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.info(f"Val chart => {out_path}")

def forward_test_inference_walk(
    df,
    xgb_model,
    gmm_model=None,  # если хотим GMM
    window_size=60,
    initial_capital=6_000_000.0,
    step=1,
    shares_per_trade=1
):
    """
    Форвард-тест с позиц. логикой:
      - если pred>curr_price => signal= +1 (LONG)
      - else => -1 (SHORT)
      - при смене сигнала => закрываем старую позу, открываем новую
    Если gmm_model != None, добавляем 'cluster' = gmm.predict(...)
      => feats.

    shares_per_trade=1 => покупаем/шортим ровно 1 акцию
    """
    if df.empty:
        logging.warning("Forward DF empty => skip forward.")
        return 0.0
    if "time" not in df.columns:
        raise KeyError("Need 'time' column => rename 'begin'->'time' first")

    os.makedirs("output/inference", exist_ok=True)
    df= df.sort_values("time").reset_index(drop=True)
    n= len(df)

    capital= initial_capital
    pos_side= 0  # +1 => long, -1 => short, 0 => no position
    pos_entry_price=0.0

    trades=[]
    eq_curve=[]
    eq_time=[]
    for i in range(window_size, n-step):
        # Сформ. окно
        window= df.iloc[i-window_size : i].copy()
        mini= pd.concat([window, df.iloc[[i]]], ignore_index=True)

        # Фичи
        use_intra=True
        feats_base= feature_engineering.prepare_dataset(mini, window_size=window_size, use_intra=use_intra)
        if feats_base.empty:
            continue

        # GMM?
        if gmm_model is not None:
            drop_cols= ["time","close","cluster"]
            use_cols= [c for c in feats_base.columns if c not in drop_cols]
            X_gmm= feats_base[use_cols].values
            labels= gmm_model.predict(X_gmm)
            feats_full= feats_base.copy()
            feats_full["cluster"]= labels
        else:
            feats_full= feats_base

        row_i= feats_full.iloc[-1:]
        drop_cols= ["time","close","cluster"]
        rowX= row_i.drop(columns=drop_cols, errors="ignore").values
        pred= xgb_model.predict(rowX)[0]

        curr_price= df["close"].iloc[i]
        next_price= df["close"].iloc[i+step]

        # Сигнал
        new_side= +1 if (pred> curr_price) else -1

        # если сигнал меняется => закрыть старую, открыть новую
        if new_side!= pos_side:
            # закрываем старую
            if pos_side!=0:
                if pos_side>0:
                    trade_pnl= (curr_price - pos_entry_price)* shares_per_trade
                else:
                    trade_pnl= (pos_entry_price - curr_price)* shares_per_trade
                capital+= trade_pnl
                trades.append((df["time"].iloc[i], i, "CLOSE", pos_side, pos_entry_price, curr_price, capital))
            # открываем новую
            pos_side= new_side
            pos_entry_price= curr_price
            trades.append((df["time"].iloc[i], i, "OPEN", pos_side, pos_entry_price, curr_price, capital))

        # mark-to-market
        if pos_side>0:
            eq_now= capital + (next_price - pos_entry_price)*shares_per_trade
        elif pos_side<0:
            eq_now= capital + (pos_entry_price - next_price)*shares_per_trade
        else:
            eq_now= capital
        eq_curve.append(eq_now)
        eq_time.append(df["time"].iloc[i])

    # по окончании, если pos_side!=0 => закрываем
    if pos_side!=0:
        final_price= df["close"].iloc[-1]
        if pos_side>0:
            trade_pnl= (final_price - pos_entry_price)* shares_per_trade
        else:
            trade_pnl= (pos_entry_price - final_price)* shares_per_trade
        capital+= trade_pnl
        trades.append((df["time"].iloc[-1], n-1, "CLOSE", pos_side, pos_entry_price, final_price, capital))
        pos_side=0

    roi= (capital/initial_capital)-1.0

    trades_csv= os.path.join("output","inference","trades.csv")
    with open(trades_csv,"w",encoding="utf-8") as f:
        f.write("time,i,action,pos_side,entry_price,last_price,capital\n")
        for t in trades:
            f.write(f"{t[0]},{t[1]},{t[2]},{t[3]},{t[4]:.4f},{t[5]:.4f},{t[6]:.4f}\n")
    logging.info(f"Saved {len(trades)} trades => {trades_csv}")

    if len(eq_time)>1:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14,7), dpi=150)
        plt.plot(eq_time, eq_curve, label="Equity", color="green")
        plt.title("Forward position-based ROI")
        plt.xlabel("Time")
        plt.ylabel("Capital")
        plt.legend()
        out_fig= os.path.join("output","inference","roi_curve.png")
        plt.savefig(out_fig, dpi=150, bbox_inches="tight")
        plt.close()
        logging.info(f"Equity curve => {out_fig}")

    logging.info(f"ForwardTest => final capital={capital:.2f}, ROI={roi:.4f}, trades={len(trades)}")
    return roi
