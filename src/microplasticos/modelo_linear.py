"""Modelo linear inicial, ponto de partida da metodologia.

Regressão linear (Ridge) sobre preditoras disponíveis nas três bases:
latitude, longitude, ano e malha de coleta em escala log. São
preditoras provisórias, para o pipeline rodar de ponta a ponta antes
da extração das variáveis territoriais. A troca por Random Forest,
XGBoost e TabPFN acontece em modelos.criar_modelos(), sem mudar o
restante do pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PREDITORAS = ["latitude", "longitude", "ano", "log_malha_um"]


def preparar_preditoras(dados: pd.DataFrame) -> pd.DataFrame:
    """Monta a matriz de preditoras a partir das bases harmonizadas."""
    X = dados[["latitude", "longitude", "ano"]].copy()
    malha = pd.to_numeric(dados["malha_um"], errors="coerce")
    X["log_malha_um"] = np.log10(malha.where(malha > 0))
    return X[PREDITORAS]


def criar_modelo_linear(alpha: float = 1.0) -> Pipeline:
    """Ridge com imputação pela mediana e padronização.

    A imputação usa só estatísticas do treino, porque o pipeline é
    ajustado na Base A e aplicado às Bases B e C sem reajuste.
    """
    return Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("escala", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def coeficientes(modelo: Pipeline) -> pd.Series:
    """Coeficientes do Ridge, para leitura direta da metodologia."""
    ridge = modelo.named_steps["ridge"]
    return pd.Series(ridge.coef_, index=PREDITORAS, name="coeficiente")
