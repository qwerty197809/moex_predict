import logging
import optuna
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

def objective(trial, X_train, y_train, X_val, y_val):
    params={
        "n_estimators":   trial.suggest_int("n_estimators",50,500),
        "max_depth":      trial.suggest_int("max_depth",2,12),
        "learning_rate":  trial.suggest_float("learning_rate",1e-3,0.3,log=True),
        "subsample":      trial.suggest_float("subsample",0.5,1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree",0.5,1.0),
        "reg_alpha":      trial.suggest_float("reg_alpha",1e-8,10.0,log=True),
        "reg_lambda":     trial.suggest_float("reg_lambda",1e-8,10.0,log=True),
        "random_state":42,
        "objective":"reg:squarederror",
        "tree_method":"auto"
    }
    model= XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred_val= model.predict(X_val)
    mse= mean_squared_error(y_val, pred_val)
    rmse= mse**0.5
    logging.info(f"Trial {trial.number}: {params}, rmse={rmse:.4f}")
    return rmse

def optimize_xgb(X_train, y_train, X_val, y_val, n_trials=20):
    def func(trial):
        return objective(trial, X_train, y_train, X_val, y_val)
    def cb(study, trial):
        logging.info(f"[OptunaCallback] trial={trial.number}, value={trial.value}, params={trial.params}")

    import optuna
    study= optuna.create_study(direction="minimize")
    study.optimize(func, n_trials=n_trials, callbacks=[cb])
    logging.info(f"Best params={study.best_params}, best_value={study.best_value:.4f}")
    return study.best_trial.params

def train_xgb(X_train, y_train, X_val, y_val, best_params):
    model= XGBRegressor(**best_params)
    model.fit(X_train,y_train, eval_set=[(X_val,y_val)], verbose=False)
    return model
