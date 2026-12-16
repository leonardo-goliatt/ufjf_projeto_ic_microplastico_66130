"""Modelos e referências de comparação do projeto.

Modelos: XGBoost, Random Forest e TabPFN (opcional).
Hiperparâmetros são ajustados só na Base A. Bases B e C servem apenas
para avaliação de transferência e curva de adaptação.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .config import SEMENTE


def criar_modelos() -> dict:
    modelos = {
        "random_forest": RandomForestRegressor(
            n_estimators=500, random_state=SEMENTE, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBRegressor

        modelos["xgboost"] = XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9, random_state=SEMENTE,
        )
    except ImportError:
        print("xgboost não instalado, seguindo sem ele.")
    try:
        from tabpfn import TabPFNRegressor

        modelos["tabpfn"] = TabPFNRegressor(random_state=SEMENTE)
    except ImportError:
        print("tabpfn não instalado, seguindo sem ele.")
    return modelos


class ReferenciaMediaGlobal:
    """Prevê a média da Base A para todo ponto novo."""

    def fit(self, X, y):
        self.media_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.media_)


class ReferenciaRecalibracaoIntercepto:
    """Modelo da Base A com intercepto recalibrado nos pontos locais.

    É a referência forte do projeto: se a transferência não vencer a
    recalibração simples, o ganho do modelo completo é pequeno.
    """

    def __init__(self, modelo_base):
        self.modelo_base = modelo_base
        self.correcao_ = 0.0

    def fit(self, X_local, y_local):
        previsto = self.modelo_base.predict(X_local)
        self.correcao_ = float(np.mean(y_local - previsto))
        return self

    def predict(self, X):
        return self.modelo_base.predict(X) + self.correcao_
