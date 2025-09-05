#app/schemas.py
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class BacktestRequest(BaseModel):
    start_date: str = Field(DATASET_START_DATE_STR, description=f"Начальная дата бэктеста (YYYY-MM-DD). По умолчанию: {DATASET_START_DATE_STR}")
    end_date: str = Field(DATASET_END_DATE_STR, description=f"Конечная дата бэктеста (YYYY-MM-DD). По умолчанию: {DATASET_END_DATE_STR}")
    initial_capital: float = Field(1_000_000.0, description="Начальный капитал", gt=0)
    window_size: int = Field(60, description="Размер окна для расчета признаков", gt=0)
    shares_per_trade: int = Field(1, description="Количество акций в одной сделке", gt=0)

class TradeLog(BaseModel):
    time: datetime
    action: str # "OPEN" или "CLOSE"
    position_side: int # +1 for LONG, -1 for SHORT
    entry_price: float
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    capital: float

class BacktestResponse(BaseModel):
    initial_capital: float
    final_capital: float
    roi_percentage: float
    total_trades: int
    # equity_curve: List[Dict[str, Any]] # Список точек {time: "YYYY-MM-DDTHH:MM:SS", capital: float}
    trades_log: List[TradeLog]
    parameters: BacktestRequest
    message: Optional[str] = None