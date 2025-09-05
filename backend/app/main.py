import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.data_handler.db_connector import fetch_ohlcv_data, get_db_connection
from app.features.calculator import prepare_advanced_features
from app.models_loader.loader import get_gmm_model, get_xgb_model, startup_load_models

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

FIXED_TICKER = "SBER"
FIXED_TIMEFRAME = "10min"
FIXED_MINUTES_PER_BAR = 10
DATASET_START_DATETIME_STR = "2015-01-05 10:00:00"
DATASET_END_DATETIME_STR = "2025-04-03 23:40:00"
DEFAULT_PREDICT_UP_TO_DATETIME_STR = "2025-04-03 23:40:00"

DATETIME_FORMAT_DESC = "YYYY-MM-DD HH:MM:SS"
DATETIME_REGEX = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"


def validate_datetime_str_format(value: Optional[str]) -> Optional[str]:
    if value is None: return value
    try:
        datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError(f"Неверный формат datetime: '{value}'. Ожидается '{DATETIME_FORMAT_DESC}'")
    return value


class BaseDatetimeValidationModel(BaseModel):
    @field_validator("start_datetime", "end_datetime", "simulate_predict_up_to_datetime", mode='before',
                     check_fields=False)
    @classmethod
    def _validate_dt_format(cls, value: Optional[str]) -> Optional[str]:
        return validate_datetime_str_format(value) if value is not None else None


class EquityPoint(BaseModel):
    time: datetime
    capital: float


class BacktestRequest(BaseDatetimeValidationModel):
    start_datetime: str = Field(default=DATASET_START_DATETIME_STR,
                                description=f"Начальная дата ({DATETIME_FORMAT_DESC}).")
    end_datetime: str = Field(default=DATASET_END_DATETIME_STR, description=f"Конечная дата ({DATETIME_FORMAT_DESC}).")
    initial_capital: float = Field(default=1_000_000.0, gt=0)
    window_size: int = Field(default=60, gt=0)
    signal_threshold_percentage: float = Field(default=0.25, ge=0.0)
    capital_per_trade_percentage: float = Field(default=100.0, ge=0.1, le=100.0)
    use_stop_loss: bool = Field(default=False)
    stop_loss_percentage: Optional[float] = Field(default=1.0, ge=0.01)
    use_take_profit: bool = Field(default=False)
    take_profit_percentage: Optional[float] = Field(default=2.0, ge=0.01)
    hold_until_opposite_signal: bool = Field(default=False)


class TradeLog(BaseModel):
    time: datetime
    action: str
    position_side: int
    entry_price: float
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    capital: float
    shares: Optional[int] = None
    exit_reason: Optional[str] = None


class BacktestResponse(BaseModel):
    initial_capital: float
    final_capital: float
    roi_percentage: float
    total_trades: int
    equity_curve: List[EquityPoint]
    trades_log: List[TradeLog]
    parameters: BacktestRequest
    message: Optional[str] = None


class SinglePredictionPoint(BaseModel):
    time: datetime
    predicted_close: float


class MultiStepPredictionResponse(BaseModel):
    features_calculation_time: datetime
    actual_close_at_features_time: Optional[float] = None  # <--- ДОБАВЛЕНО ПОЛЕ
    requested_num_steps: int
    actual_num_steps: int
    predictions: List[SinglePredictionPoint]
    message: Optional[str] = None


class HistoricalInferencePoint(BaseModel):
    time: datetime
    predicted_close: float


@asynccontextmanager
async def lifespan(app_lifespan: FastAPI):
    logger.info("FastAPI приложение запускается...")
    startup_load_models()
    yield
    logger.info("FastAPI приложение останавливается...")


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan, version="0.3.9")  # Версия обновлена
origins = ["http://localhost", "http://localhost:5173", "http://127.0.0.1:5173"]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"],
                   allow_headers=["*"])


@app.get("/")
async def read_root():
    xgb, gmm = get_xgb_model(), get_gmm_model()
    model_status = f"XGB: {'Loaded' if xgb else 'Not Loaded'}, GMM: {'Loaded' if gmm else 'Not Loaded/Optional'}"
    return {"message": f"Welcome to {settings.APP_NAME}! Working with {FIXED_TICKER} {FIXED_TIMEFRAME}.",
            "model_status": model_status}


@app.get("/health")
async def health_check(): return {"status": "OK", "timestamp": datetime.utcnow()}


@app.get("/api/v1/ohlcv/", response_model=List[Dict[str, Any]], summary="Получить исторические OHLCV данные",
         tags=["OHLCV Data"])
async def get_ohlcv_data_endpoint(
        start_datetime: Optional[str] = Query(None,
                                              description=f"Начало ({DATETIME_FORMAT_DESC}). По умолчанию: {DATASET_START_DATETIME_STR}",
                                              regex=DATETIME_REGEX),
        end_datetime: Optional[str] = Query(None,
                                            description=f"Конец ({DATETIME_FORMAT_DESC}). По умолчанию: {DATASET_END_DATETIME_STR}",
                                            regex=DATETIME_REGEX),
):
    eff_start = start_datetime or DATASET_START_DATETIME_STR
    eff_end = end_datetime or DATASET_END_DATETIME_STR
    try:
        if start_datetime: validate_datetime_str_format(eff_start)
        if end_datetime: validate_datetime_str_format(eff_end)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    logger.info(f"Запрос OHLCV: start={eff_start}, end={eff_end}")
    conn = None
    try:
        conn = get_db_connection()
        df_ohlcv = fetch_ohlcv_data(conn, ticker=FIXED_TICKER, timeframe=FIXED_TIMEFRAME, start_datetime=eff_start,
                                    end_datetime=eff_end)
    except Exception as e:
        logger.error(f"Ошибка при получении OHLCV: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")
    finally:
        if conn: conn.close()
    if df_ohlcv.empty: return []
    if 'time' in df_ohlcv.columns and pd.api.types.is_datetime64_any_dtype(df_ohlcv['time']):
        df_ohlcv['time'] = df_ohlcv['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
    if 'end' in df_ohlcv.columns and pd.api.types.is_datetime64_any_dtype(df_ohlcv['end']):
        df_ohlcv['end'] = df_ohlcv['end'].dt.strftime('%Y-%m-%d %H:%M:%S')

    df_ohlcv = df_ohlcv.replace({pd.NaT: None, np.nan: None})
    return df_ohlcv.to_dict(orient="records")


@app.post("/api/v1/predict/", response_model=MultiStepPredictionResponse,
          summary="Предсказать цену закрытия для следующих N баров", tags=["Predictions"])
async def predict_future_bars(
        window_size: int = Query(60, description="Окно для признаков", ge=10),
        simulate_predict_up_to_datetime: Optional[str] = Query(None,
                                                               description=f"Время последнего известного бара ({DATETIME_FORMAT_DESC}). По умолчанию: {DEFAULT_PREDICT_UP_TO_DATETIME_STR}",
                                                               regex=DATETIME_REGEX),
        num_steps: int = Query(1, description="Количество шагов предсказания (1-3).", ge=1, le=3)
):
    xgb_model = get_xgb_model()

    data_selection_end_dt_str = simulate_predict_up_to_datetime or DEFAULT_PREDICT_UP_TO_DATETIME_STR
    logger.info(
        f"Запрос на предсказание ({num_steps} шагов): окно={window_size}, данные до={data_selection_end_dt_str}")
    try:
        validate_datetime_str_format(data_selection_end_dt_str)
        data_selection_end_dt_obj = datetime.strptime(data_selection_end_dt_str, "%Y-%m-%d %H:%M:%S")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Формат simulate_predict_up_to_datetime: {ve}")

    conn = None
    all_predictions: List[SinglePredictionPoint] = []
    actual_last_bar_time_for_features: Optional[datetime] = None
    actual_close_price_at_features_time: Optional[float] = None  # <--- ПЕРЕМЕННАЯ ДЛЯ ЦЕНЫ ЗАКРЫТИЯ
    api_message: Optional[str] = None

    try:
        conn = get_db_connection()
        min_history_needed_for_features = data_selection_end_dt_obj - timedelta(
            minutes=(window_size + 5) * FIXED_MINUTES_PER_BAR)
        fetch_start_dt_str = max(DATASET_START_DATETIME_STR,
                                 min_history_needed_for_features.strftime("%Y-%m-%d %H:%M:%S"))

        historical_ohlcv_df = fetch_ohlcv_data(conn, FIXED_TICKER, FIXED_TIMEFRAME,
                                               start_datetime=fetch_start_dt_str,
                                               end_datetime=data_selection_end_dt_str)

        if historical_ohlcv_df.empty:
            raise HTTPException(status_code=400,
                                detail=f"Нет исторических данных до {data_selection_end_dt_str} для начала предсказания.")

        if 'time' not in historical_ohlcv_df.columns or 'close' not in historical_ohlcv_df.columns:
            raise HTTPException(status_code=500, detail="Колонки 'time' или 'close' отсутствуют в данных OHLCV.")

        historical_ohlcv_df['time_dt'] = pd.to_datetime(historical_ohlcv_df['time'])
        historical_ohlcv_df = historical_ohlcv_df[historical_ohlcv_df['time_dt'] <= data_selection_end_dt_obj].copy()

        if historical_ohlcv_df.empty:
            raise HTTPException(status_code=400,
                                detail=f"Нет исторических данных точно до или ранее {data_selection_end_dt_str} после фильтрации.")

        actual_last_bar_time_for_features = historical_ohlcv_df['time_dt'].iloc[-1]
        actual_close_price_at_features_time = float(
            historical_ohlcv_df['close'].iloc[-1])  # <--- ПОЛУЧАЕМ ЦЕНУ ЗАКРЫТИЯ

        logger.info(
            f"Последний бар для признаков: {actual_last_bar_time_for_features.strftime('%Y-%m-%d %H:%M:%S')}, Close: {actual_close_price_at_features_time}")

        if actual_last_bar_time_for_features < data_selection_end_dt_obj:
            api_message = f"Внимание: Данные для предсказания взяты до {actual_last_bar_time_for_features.strftime('%Y-%m-%d %H:%M:%S')}, что раньше запрошенного {data_selection_end_dt_str}."
            logger.warning(api_message)

        current_window_df = historical_ohlcv_df.iloc[-(window_size + 1):].copy() if len(
            historical_ohlcv_df) >= window_size + 1 else historical_ohlcv_df.copy()

        if len(current_window_df) < window_size + 1:
            raise HTTPException(status_code=400,
                                detail=f"Недостаточно данных ({len(current_window_df)}) для окна {window_size} на основе {actual_last_bar_time_for_features.strftime('%Y-%m-%d %H:%M:%S')}.")

        current_window_df['time'] = pd.to_datetime(current_window_df['time'])

        for step in range(num_steps):
            if len(current_window_df) < window_size + 1: break

            features_df = prepare_advanced_features(current_window_df.copy(), window_size=window_size)
            if features_df.empty:
                logger.warning(f"Шаг {step + 1}: Не удалось рассчитать признаки. Прерывание предсказаний.")
                break

            rename_map = {"current_volume": "volume", "price_ret_window": "price_ret", "std_close_window": "std_close",
                          "stoch_k": "stochK", "stoch_d": "stochD", "vwap_window": "vwap",
                          "ichimoku_tenkan": "ichimoku_conv", "ichimoku_kijun": "ichimoku_base",
                          "ichimoku_span_a": "ichimoku_spanA", "ichimoku_span_b": "ichimoku_spanB", "pivot_r1": "r1",
                          "pivot_s1": "s1"}
            X_predict_df_renamed = features_df.rename(columns=rename_map)
            expected_training_features = ['volume', 'price_ret', 'rsi', 'sma20', 'macd', 'macd_signal', 'std_close',
                                          'stochK', 'stochD', 'adx', 'dmp', 'dmn', 'vwap', 'bb_lower', 'bb_middle',
                                          'bb_upper', 'ichimoku_conv', 'ichimoku_base', 'ichimoku_spanA',
                                          'ichimoku_spanB', 'pivot', 'r1', 's1']
            try:
                X_predict_df_final = X_predict_df_renamed[expected_training_features]
            except KeyError as e:
                logger.error(
                    f"Шаг {step + 1}: Ошибка выбора колонок XGB: {e}. Отсутствуют: {set(expected_training_features) - set(X_predict_df_renamed.columns)}");
                break

            for col_name in X_predict_df_final.columns:
                if X_predict_df_final[col_name].dtype == 'bool':
                    X_predict_df_final[col_name] = X_predict_df_final[col_name].astype(int)
                elif pd.api.types.is_object_dtype(X_predict_df_final[col_name].dtype):
                    try:
                        X_predict_df_final[col_name] = pd.to_numeric(X_predict_df_final[col_name])
                    except ValueError:
                        pass
            if X_predict_df_final.isnull().values.any(): X_predict_df_final = X_predict_df_final.fillna(0)
            X_predict_df_final = X_predict_df_final.replace([np.inf, -np.inf], 0)

            prediction = xgb_model.predict(X_predict_df_final)
            predicted_value = float(prediction[0])

            last_known_bar_time_in_window = current_window_df['time_dt'].iloc[-1]
            predicted_bar_time_for_this_step = last_known_bar_time_in_window + timedelta(minutes=FIXED_MINUTES_PER_BAR)

            all_predictions.append(
                SinglePredictionPoint(time=predicted_bar_time_for_this_step, predicted_close=predicted_value))

            if step < num_steps - 1:
                synthetic_bar_data = {
                    'time': predicted_bar_time_for_this_step,
                    'open': predicted_value, 'high': predicted_value, 'low': predicted_value, 'close': predicted_value,
                    'volume': current_window_df['volume'].iloc[-1],
                    'value': current_window_df['value'].iloc[-1],
                    'end': (predicted_bar_time_for_this_step + timedelta(minutes=FIXED_MINUTES_PER_BAR - 1))
                }
                synthetic_bar_df = pd.DataFrame([synthetic_bar_data])
                synthetic_bar_df['time_dt'] = synthetic_bar_df['time']
                synthetic_bar_df['time'] = synthetic_bar_df['time_dt'].dt.strftime('%Y-%m-%d %H:%M:%S')
                current_window_df = pd.concat([current_window_df.iloc[1:], synthetic_bar_df], ignore_index=True)

        return MultiStepPredictionResponse(
            features_calculation_time=actual_last_bar_time_for_features or datetime.utcnow(),
            actual_close_at_features_time=actual_close_price_at_features_time,  # <--- ПЕРЕДАЕМ ЦЕНУ
            requested_num_steps=num_steps,
            actual_num_steps=len(all_predictions),
            predictions=all_predictions,
            message=api_message
        )
    except Exception as e:
        logger.error(f"Ошибка в /predict/: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")
    finally:
        if conn: conn.close()


@app.get("/api/v1/model_historical_performance/", response_model=List[HistoricalInferencePoint],
         summary="Получить историю предсказаний модели (1-шаг вперед)", tags=["Analysis"])
async def get_model_historical_performance(
        start_datetime: str = Query(..., description=f"Начало ({DATETIME_FORMAT_DESC})", regex=DATETIME_REGEX),
        end_datetime: str = Query(..., description=f"Конец ({DATETIME_FORMAT_DESC})", regex=DATETIME_REGEX),
        window_size: int = Query(60, description="Окно для признаков", ge=10)
):
    logger.info(f"Запрос на истор. производительность: с {start_datetime} по {end_datetime}, окно {window_size}")
    xgb_model = get_xgb_model()

    conn = None
    historical_predictions_raw: List[HistoricalInferencePoint] = []
    try:
        start_datetime_dt = datetime.strptime(start_datetime, "%Y-%m-%d %H:%M:%S")
        end_datetime_dt = datetime.strptime(end_datetime, "%Y-%m-%d %H:%M:%S")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Неверный формат datetime: {ve}.")

    try:
        conn = get_db_connection()
        db_query_start_dt = start_datetime_dt - timedelta(minutes=(window_size + 5) * FIXED_MINUTES_PER_BAR)

        df_historical_full = fetch_ohlcv_data(conn, FIXED_TICKER, FIXED_TIMEFRAME,
                                              start_datetime=db_query_start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                                              end_datetime=end_datetime)

        if df_historical_full.empty or len(df_historical_full) < window_size + 1:
            logger.warning("Недостаточно данных для расчета исторических предсказаний.")
            return []

        if 'time' not in df_historical_full.columns:
            raise HTTPException(status_code=500, detail="Колонка 'time' отсутствует в исторических данных OHLCV.")

        df_historical_full['time_dt'] = pd.to_datetime(df_historical_full['time'])

        for i in range(window_size, len(df_historical_full)):
            current_window_df = df_historical_full.iloc[i - window_size: i + 1].copy()
            current_window_df['time'] = pd.to_datetime(current_window_df['time'])

            bar_T_time = current_window_df['time_dt'].iloc[-1]
            predicted_target_bar_time = bar_T_time + timedelta(minutes=FIXED_MINUTES_PER_BAR)

            if predicted_target_bar_time < start_datetime_dt:
                continue

            features_df = prepare_advanced_features(current_window_df.copy(), window_size=window_size)
            if features_df.empty: continue

            rename_map = {"current_volume": "volume", "price_ret_window": "price_ret", "std_close_window": "std_close",
                          "stoch_k": "stochK", "stoch_d": "stochD", "vwap_window": "vwap",
                          "ichimoku_tenkan": "ichimoku_conv", "ichimoku_kijun": "ichimoku_base",
                          "ichimoku_span_a": "ichimoku_spanA", "ichimoku_span_b": "ichimoku_spanB", "pivot_r1": "r1",
                          "pivot_s1": "s1"}
            X_predict_df_renamed = features_df.rename(columns=rename_map)
            expected_training_features = ['volume', 'price_ret', 'rsi', 'sma20', 'macd', 'macd_signal', 'std_close',
                                          'stochK', 'stochD', 'adx', 'dmp', 'dmn', 'vwap', 'bb_lower', 'bb_middle',
                                          'bb_upper', 'ichimoku_conv', 'ichimoku_base', 'ichimoku_spanA',
                                          'ichimoku_spanB', 'pivot', 'r1', 's1']
            try:
                X_predict_df_final = X_predict_df_renamed[expected_training_features]
            except KeyError as e:
                logger.error(f"Истор. предсказание для {bar_T_time}: Ошибка выбора колонок XGB: {e}.");
                continue

            for col_name in X_predict_df_final.columns:
                if X_predict_df_final[col_name].dtype == 'bool':
                    X_predict_df_final[col_name] = X_predict_df_final[col_name].astype(int)
                elif pd.api.types.is_object_dtype(X_predict_df_final[col_name].dtype):
                    try:
                        X_predict_df_final[col_name] = pd.to_numeric(X_predict_df_final[col_name])
                    except ValueError:
                        pass
            if X_predict_df_final.isnull().values.any(): X_predict_df_final = X_predict_df_final.fillna(0)
            X_predict_df_final = X_predict_df_final.replace([np.inf, -np.inf], 0)

            prediction = xgb_model.predict(X_predict_df_final)
            predicted_value = float(prediction[0])

            historical_predictions_raw.append(
                HistoricalInferencePoint(time=predicted_target_bar_time, predicted_close=predicted_value))

        final_predictions = [
            p for p in historical_predictions_raw
            if start_datetime_dt <= p.time <= end_datetime_dt
        ]
        logger.info(
            f"Сформировано {len(final_predictions)} исторических предсказаний (из {len(historical_predictions_raw)} необработанных).")
        return final_predictions
    except Exception as e:
        logger.error(f"Ошибка в /model_historical_performance/: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")
    finally:
        if conn: conn.close()

@app.post(
    "/api/v1/backtest/",
    response_model=BacktestResponse,
    summary="Запустить бэктест торговой стратегии",
    description=f"Выполняет побарный бэктест на исторических данных {FIXED_TICKER} ({FIXED_TIMEFRAME}) с использованием XGBoost модели и расширенными параметрами.",
    tags=["Backtesting"]
)
async def run_backtest(request_body: BacktestRequest):
    logger.info(f"Запрос на бэктест (v4): {request_body.model_dump()}")
    xgb_model = get_xgb_model()
    if xgb_model is None: raise HTTPException(status_code=503, detail="XGB модель не загружена.")

    conn = None
    try:
        conn = get_db_connection()

        df_backtest_full = fetch_ohlcv_data(conn, FIXED_TICKER, FIXED_TIMEFRAME,
                                            start_datetime=request_body.start_datetime,
                                            end_datetime=request_body.end_datetime)

        if len(df_backtest_full) < request_body.window_size + 1:
            return BacktestResponse(initial_capital=request_body.initial_capital,
                                    final_capital=request_body.initial_capital, roi_percentage=0.0, total_trades=0,
                                    equity_curve=[], trades_log=[], parameters=request_body,
                                    message=f"Недостаточно данных для бэктеста (нужно {request_body.window_size + 1}, есть {len(df_backtest_full)}).")

        capital = request_body.initial_capital
        position_side = 0
        position_entry_price = 0.0
        current_shares_in_position = 0

        trades_log: List[TradeLog] = []
        equity_curve: List[EquityPoint] = []

        if len(df_backtest_full) >= request_body.window_size:
            time_before_first_decision = pd.to_datetime(df_backtest_full.iloc[request_body.window_size - 1]["time"])
            equity_curve.append(EquityPoint(time=time_before_first_decision, capital=round(capital, 2)))

        for i in range(request_body.window_size, len(df_backtest_full)):
            current_price = float(df_backtest_full.iloc[i]["close"])
            current_bar_time = pd.to_datetime(df_backtest_full.iloc[i]["time"])

            input_df_for_features = df_backtest_full.iloc[i - request_body.window_size: i + 1].copy()

            if len(input_df_for_features) < request_body.window_size + 1:
                logger.warning(
                    f"Пропуск бара {current_bar_time}: недостаточно данных для окна признаков ({len(input_df_for_features)}/{request_body.window_size + 1}).")
                eod_capital_no_calc = capital
                if position_side > 0:
                    eod_capital_no_calc += (current_price - position_entry_price) * current_shares_in_position
                elif position_side < 0:
                    eod_capital_no_calc += (position_entry_price - current_price) * current_shares_in_position
                equity_curve.append(EquityPoint(time=current_bar_time, capital=round(eod_capital_no_calc, 2)))
                continue

            features_df = prepare_advanced_features(input_df_for_features, window_size=request_body.window_size)
            if features_df.empty:
                logger.warning(f"Пропуск бара {current_bar_time}: не удалось рассчитать признаки.")
                eod_capital_no_calc = capital
                if position_side > 0:
                    eod_capital_no_calc += (current_price - position_entry_price) * current_shares_in_position
                elif position_side < 0:
                    eod_capital_no_calc += (position_entry_price - current_price) * current_shares_in_position
                equity_curve.append(EquityPoint(time=current_bar_time, capital=round(eod_capital_no_calc, 2)))
                continue

            rename_map = {"current_volume": "volume", "price_ret_window": "price_ret", "std_close_window": "std_close",
                          "stoch_k": "stochK", "stoch_d": "stochD", "vwap_window": "vwap",
                          "ichimoku_tenkan": "ichimoku_conv", "ichimoku_kijun": "ichimoku_base",
                          "ichimoku_span_a": "ichimoku_spanA", "ichimoku_span_b": "ichimoku_spanB", "pivot_r1": "r1",
                          "pivot_s1": "s1"}
            X_predict_df_renamed = features_df.rename(columns=rename_map)
            expected_training_features = ['volume', 'price_ret', 'rsi', 'sma20', 'macd', 'macd_signal', 'std_close',
                                          'stochK', 'stochD', 'adx', 'dmp', 'dmn', 'vwap', 'bb_lower', 'bb_middle',
                                          'bb_upper', 'ichimoku_conv', 'ichimoku_base', 'ichimoku_spanA',
                                          'ichimoku_spanB', 'pivot', 'r1', 's1']
            try:
                X_predict_df_final = X_predict_df_renamed[expected_training_features]
            except KeyError as e:
                missing_features = set(expected_training_features) - set(X_predict_df_renamed.columns)
                logger.error(
                    f"Бэктест: Ошибка выбора колонок XGB для {current_bar_time}: {e}. Отсутствуют: {missing_features}")
                eod_capital_no_calc = capital
                if position_side > 0:
                    eod_capital_no_calc += (current_price - position_entry_price) * current_shares_in_position
                elif position_side < 0:
                    eod_capital_no_calc += (position_entry_price - current_price) * current_shares_in_position
                equity_curve.append(EquityPoint(time=current_bar_time, capital=round(eod_capital_no_calc, 2)))
                continue

            for col in X_predict_df_final.columns:
                if X_predict_df_final[col].dtype == 'bool':
                    X_predict_df_final[col] = X_predict_df_final[col].astype(int)
                elif pd.api.types.is_object_dtype(X_predict_df_final[col].dtype):
                    try:
                        X_predict_df_final[col] = pd.to_numeric(X_predict_df_final[col])
                    except ValueError:
                        pass
            if X_predict_df_final.isnull().values.any(): X_predict_df_final = X_predict_df_final.fillna(0)
            X_predict_df_final = X_predict_df_final.replace([np.inf, -np.inf], 0)

            prediction = xgb_model.predict(X_predict_df_final)
            predicted_value = float(prediction[0])

            model_signal = 0
            threshold = request_body.signal_threshold_percentage / 100.0
            if predicted_value > current_price * (1 + threshold):
                model_signal = 1
            elif predicted_value < current_price * (1 - threshold):
                model_signal = -1

            if position_side != 0:
                exit_reason_sl_tp = None
                pnl_sl_tp = 0.0

                if request_body.use_stop_loss and request_body.stop_loss_percentage is not None:
                    sl_price = 0.0
                    if position_side > 0:
                        sl_price = position_entry_price * (1 - request_body.stop_loss_percentage / 100.0)
                        if current_price <= sl_price: exit_reason_sl_tp = "STOP_LOSS"
                    elif position_side < 0:
                        sl_price = position_entry_price * (1 + request_body.stop_loss_percentage / 100.0)
                        if current_price >= sl_price: exit_reason_sl_tp = "STOP_LOSS"

                if exit_reason_sl_tp is None and request_body.use_take_profit and request_body.take_profit_percentage is not None:
                    tp_price = 0.0
                    if position_side > 0:
                        tp_price = position_entry_price * (1 + request_body.take_profit_percentage / 100.0)
                        if current_price >= tp_price: exit_reason_sl_tp = "TAKE_PROFIT"
                    elif position_side < 0:
                        tp_price = position_entry_price * (1 - request_body.take_profit_percentage / 100.0)
                        if current_price <= tp_price: exit_reason_sl_tp = "TAKE_PROFIT"

                if exit_reason_sl_tp:
                    pnl_sl_tp = (
                                            current_price - position_entry_price) * current_shares_in_position if position_side > 0 else \
                        (position_entry_price - current_price) * current_shares_in_position
                    capital += pnl_sl_tp
                    trades_log.append(TradeLog(time=current_bar_time, action="CLOSE", position_side=position_side,
                                               entry_price=position_entry_price, exit_price=current_price,
                                               pnl=round(pnl_sl_tp, 2), capital=round(capital, 2),
                                               shares=current_shares_in_position, exit_reason=exit_reason_sl_tp))
                    logger.info(
                        f"Бэктест: {exit_reason_sl_tp} сработал для позиции {position_side} ({current_shares_in_position} акций) на {current_bar_time}. Цена входа: {position_entry_price:.2f}, Цена выхода: {current_price:.2f}, PnL: {pnl_sl_tp:.2f}")
                    position_side = 0
                    current_shares_in_position = 0

            if position_side != 0:  # Check again, position might have been closed by SL/TP
                close_due_to_signal = False
                if request_body.hold_until_opposite_signal:
                    if model_signal != 0 and model_signal != position_side:
                        close_due_to_signal = True
                else:
                    if model_signal != position_side:
                        close_due_to_signal = True

                if close_due_to_signal:
                    pnl_signal = (
                                             current_price - position_entry_price) * current_shares_in_position if position_side > 0 else \
                        (position_entry_price - current_price) * current_shares_in_position
                    capital += pnl_signal
                    trades_log.append(TradeLog(time=current_bar_time, action="CLOSE", position_side=position_side,
                                               entry_price=position_entry_price, exit_price=current_price,
                                               pnl=round(pnl_signal, 2), capital=round(capital, 2),
                                               shares=current_shares_in_position, exit_reason="SIGNAL"))
                    logger.info(
                        f"Бэктест: Позиция {position_side} ({current_shares_in_position} акций) закрыта по сигналу на {current_bar_time}. Цена входа: {position_entry_price:.2f}, Цена выхода: {current_price:.2f}, PnL: {pnl_signal:.2f}")
                    position_side = 0
                    current_shares_in_position = 0

            if position_side == 0 and model_signal != 0:  # Check again, position might have been closed
                trade_value_target = capital * (request_body.capital_per_trade_percentage / 100.0)
                shares_to_trade = 0
                if current_price > 0:
                    shares_to_trade = int(trade_value_target / current_price)

                if shares_to_trade == 0 and capital >= current_price:
                    shares_to_trade = 1  # Ensure at least 1 share if affordable

                if shares_to_trade > 0:
                    cost_of_trade = shares_to_trade * current_price
                    if capital >= cost_of_trade:
                        position_side = model_signal
                        position_entry_price = current_price
                        current_shares_in_position = shares_to_trade
                        # Log capital *before* this trade's potential PnL is realized (it's an OPEN trade)
                        trades_log.append(TradeLog(time=current_bar_time, action="OPEN", position_side=position_side,
                                                   entry_price=position_entry_price, capital=round(capital, 2),
                                                   shares=current_shares_in_position))
                        logger.info(
                            f"Бэктест: Открыта позиция {position_side} ({current_shares_in_position} акций) на {current_bar_time} по цене {current_price:.2f}. Капитал до сделки: {capital:.2f}")
                    else:
                        logger.warning(
                            f"Бэктест: Недостаточно капитала ({capital:.2f}) для открытия позиции {shares_to_trade} акций по {current_price:.2f} (требуется {cost_of_trade:.2f}) на {current_bar_time}")
                else:
                    logger.info(
                        f"Бэктест: Расчетное кол-во акций 0 для открытия позиции на {current_bar_time} (цена: {current_price:.2f}, капитал: {capital:.2f})")

            portfolio_value_at_eod = capital  # Start with realized capital
            if position_side > 0:  # Add unrealized PnL for open long position
                portfolio_value_at_eod += (current_price - position_entry_price) * current_shares_in_position
            elif position_side < 0:  # Add unrealized PnL for open short position
                portfolio_value_at_eod += (position_entry_price - current_price) * current_shares_in_position
            equity_curve.append(EquityPoint(time=current_bar_time, capital=round(portfolio_value_at_eod, 2)))

        final_capital_value = equity_curve[-1].capital if equity_curve else request_body.initial_capital

        if position_side != 0:  # If a position is still open at the end of the data
            last_available_price = float(df_backtest_full.iloc[-1]["close"])
            last_available_time = pd.to_datetime(df_backtest_full.iloc[-1]["time"])

            logger.info(
                f"Бэктест: Принудительное закрытие позиции {position_side} ({current_shares_in_position} акций) в конце периода на {last_available_time}. Цена входа: {position_entry_price:.2f}, Цена закрытия: {last_available_price:.2f}")

            pnl_final_close = (
                                          last_available_price - position_entry_price) * current_shares_in_position if position_side > 0 else \
                (position_entry_price - last_available_price) * current_shares_in_position
            capital += pnl_final_close

            trades_log.append(TradeLog(time=last_available_time, action="CLOSE", position_side=position_side,
                                       entry_price=position_entry_price, exit_price=last_available_price,
                                       pnl=round(pnl_final_close, 2), capital=round(capital, 2),
                                       shares=current_shares_in_position, exit_reason="END_OF_BACKTEST"))
            logger.info(
                f"Бэктест: PnL принудительного закрытия: {pnl_final_close:.2f}. Итоговый капитал: {capital:.2f}")

            final_capital_value = capital  # This is the true final capital

            # Update the last equity curve point if it's for the same bar, or add a new one
            if equity_curve and equity_curve[-1].time == last_available_time:
                equity_curve[-1].capital = round(final_capital_value, 2)
            # It's possible the loop finished and the last equity point is already for the last bar.
            # If the last equity point is for the bar *before* the forced close, add a new one.
            elif equity_curve and equity_curve[-1].time < last_available_time:
                equity_curve.append(EquityPoint(time=last_available_time, capital=round(final_capital_value, 2)))
            elif not equity_curve:  # Should not happen if data was present
                equity_curve.append(EquityPoint(time=last_available_time, capital=round(final_capital_value, 2)))

        roi_percentage = ((
                                      final_capital_value / request_body.initial_capital) - 1.0) * 100 if request_body.initial_capital > 0 else 0.0
        total_trades = sum(1 for trade in trades_log if trade.action == "OPEN")

        return BacktestResponse(initial_capital=request_body.initial_capital,
                                final_capital=round(final_capital_value, 2),
                                roi_percentage=round(roi_percentage, 4),
                                total_trades=total_trades,
                                equity_curve=equity_curve,
                                trades_log=trades_log,
                                parameters=request_body)
    except Exception as e:
        logger.error(f"Бэктест: Неизвестная ошибка: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")
    finally:
        if conn: conn.close()

