import logging
import pandas as pd
from sklearn.mixture import GaussianMixture

def apply_gmm(df, max_clusters=3):
    """
    Применяем GMM, добавляем признак 'cluster'.
    """
    if df.empty:
        return df, None
    use_cols= [c for c in df.columns if c not in ["time","close","cluster"]]
    X= df[use_cols].values

    best_model= None
    best_bic= 1e15
    best_k=1
    for k in range(2, max_clusters+1):
        gmm= GaussianMixture(n_components=k, covariance_type="full", random_state=42)
        gmm.fit(X)
        bic_val= gmm.bic(X)
        if bic_val<best_bic:
            best_bic= bic_val
            best_k= k
            best_model= gmm
    logging.info(f"GMM: best_k={best_k}, BIC={best_bic:.2f}")
    labels= best_model.predict(X)
    out_df= df.copy()
    out_df["cluster"]= labels
    return out_df, best_model
