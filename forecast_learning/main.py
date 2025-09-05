import os
import logging
import argparse
import time
import joblib
import pandas as pd

from src import utils
from src import data_acquisition
from src import feature_engineering
from src import clustering
from src import model_training
from src import model_evaluation

def main():
    parser= argparse.ArgumentParser()
    parser.add_argument("--start_date", type=str, default="2010-01-01")
    parser.add_argument("--end_date",   type=str, default="2025-04-04")
    parser.add_argument("--timeframe",  type=str, default="10min")
    parser.add_argument("--db_path",    type=str, default="sber_data.db")
    parser.add_argument("--optuna_trials", type=int, default=20)
    parser.add_argument("--window_size", type=int, default=60)
    args= parser.parse_args()

    os.makedirs("output", exist_ok=True)
    log_path= os.path.join("output","train.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8")
        ]
    )
    logging.info("=== START TRAINING PIPELINE ===")
    t0= time.time()

    # 1) load DF from DB or fetch
    df= utils.load_existing_or_fetch("SBER", args.timeframe, args.start_date, args.end_date, args.db_path)
    logging.info(f"Loaded DF shape={df.shape}. Columns={list(df.columns)}")

    # 2) отделяем training_data = всё, что <= 2024-12-31
    train_cutoff= pd.Timestamp("2024-12-31")
    df_train_val= df[df["time"]<= train_cutoff].copy()
    if df_train_val.empty:
        logging.warning("No training data <=2024-12-31 => exit.")
        return
    df_train_val= df_train_val.sort_values("time").reset_index(drop=True)
    logging.info(f"Train/Val shape={df_train_val.shape}, from {df_train_val['time'].min()} to {df_train_val['time'].max()}")

    # 3) Feature Engineering
    use_intra= (args.timeframe in ["1min","10min","1h"])
    feats_df= feature_engineering.prepare_dataset(df_train_val, window_size=args.window_size, use_intra=use_intra)
    logging.info(f"feats_df shape={feats_df.shape}")

    # 4) GMM => add cluster
    feats_gmm, gmm_model= clustering.apply_gmm(feats_df)

    # 5) train/val split
    from src.utils import split_data, build_XY
    train_df, val_df, _= split_data(feats_gmm, train_size=0.8, val_size=0.2)
    logging.info(f"Train size={len(train_df)}, Val size={len(val_df)}")
    if len(train_df)<50 or len(val_df)<10:
        logging.warning("Train or val too small => exit.")
        return
    X_train,y_train= build_XY(train_df)
    X_val,  y_val=  build_XY(val_df)

    # 6) XGBoost + Optuna
    best_params= model_training.optimize_xgb(X_train,y_train,X_val,y_val, n_trials=args.optuna_trials)
    xgb_model=   model_training.train_xgb(X_train,y_train,X_val,y_val,best_params)
    joblib.dump(xgb_model, "output/sber_xgb.pkl")
    joblib.dump(gmm_model, "output/sber_gmm.pkl")
    logging.info("Models saved => output/")

    # 7) Evaluate on val
    y_val_pred= xgb_model.predict(X_val)
    model_evaluation.evaluate_regression_ext(y_val, y_val_pred, prefix="Val")

    X_val_df= val_df.drop(columns=["time","close","cluster"], errors="ignore")
    if len(X_val_df)>20:
        sample= X_val_df.iloc[:200]
        model_evaluation.analyze_shap(xgb_model, sample, "output/shap_summary.png")
    model_evaluation.plot_val_prediction(y_val, y_val_pred, "output/val_prediction.png")

    # 8) Forward test => rows >=2025-01-01
    forward_df= df[df["time"]>= pd.Timestamp("2025-01-01")].copy()
    logging.info(f"Forward set shape={forward_df.shape}, from {forward_df['time'].min()} to {forward_df['time'].max()}")
    if len(forward_df)< (args.window_size+5):
        logging.warning("Forward set < window_size => skip forward.")
    else:
        # Прогон forward
        roi= model_evaluation.forward_test_inference_walk(
            forward_df,
            xgb_model,
            gmm_model=gmm_model,     # хотим GMM? => cluster
            window_size=args.window_size,
            initial_capital=6_000_000.0,
            step=1,
            shares_per_trade=1
        )
        logging.info(f"ForwardTest ROI={roi:.4f}")
        with open("output/metrics.txt","a", encoding="utf-8") as f:
            f.write(f"ForwardTest ROI={roi:.4f}\n")

    # Optuna visuals
    try:
        import optuna
        from optuna.visualization import plot_optimization_history, plot_param_importances
        summs= optuna.get_all_study_summaries()
        if summs:
            study= summs[0]
            fig_hist= plot_optimization_history(study)
            fig_hist.write_html("output/optuna_history.html")
            fig_param= plot_param_importances(study)
            fig_param.write_html("output/optuna_params.html")
            logging.info("Optuna plots => output/optuna_*.html")
    except Exception as e:
        logging.warning(f"Optuna Visualization not available: {e}")

    total_time= time.time()-t0
    logging.info(f"Done. total time={total_time:.1f}s.")
    logging.info("=== END TRAINING PIPELINE ===")

if __name__=="__main__":
    main()
