# Sberbank Model Training (GMM, EMD, OSP-TSP)

Этот проект **обучает** XGBoost-модель для прогноза свечей Сбербанка с учётом:
- Кластеризации (GMM),
- Декомпозиции (EMD),
- Метода OSP-TSP (Optimal Starting Point) для устранения устаревших данных.

## Установка
```bash
pip install -r requirements.txt
```

```bash
python main.py \
    --start_date 2020-01-01 \
    --end_date   2025-04-01 \
    --timeframe  10min \
    --window     20 \
    --horizon    5 \
    --optuna_trials 20
```
