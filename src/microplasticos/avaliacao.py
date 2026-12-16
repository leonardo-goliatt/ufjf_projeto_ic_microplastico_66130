"""Avaliação de transferência e curva de adaptação.

Desfecho primário: erro na escala log nas Bases B e C, transferência
zero-shot e com 5, 10 e 20 pontos locais de adaptação. Critério
pré-declarado: redução mínima de 10% do erro contra a melhor
referência, com bootstrap por sítio excluindo os 10% extremos.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import LIMIAR_TRANSFERENCIA, PONTOS_ADAPTACAO, SEMENTE


def metricas(y_verdadeiro, y_previsto) -> dict:
    return {
        "mae_log": float(mean_absolute_error(y_verdadeiro, y_previsto)),
        "rmse_log": float(np.sqrt(mean_squared_error(y_verdadeiro, y_previsto))),
        "n": int(len(y_verdadeiro)),
    }


def curva_adaptacao(modelo_treinado, X, y, repeticoes: int = 50) -> pd.DataFrame:
    """Erro médio ao adaptar com k pontos locais sorteados.

    A adaptação aqui é a recalibração de intercepto. O sorteio repetido
    mostra a variabilidade da curva, e não um único sorteio favorável.
    """
    from .modelos import ReferenciaRecalibracaoIntercepto

    rng = np.random.default_rng(SEMENTE)
    linhas = []
    if hasattr(X, "iloc"):
        X = X.reset_index(drop=True)
    y = np.asarray(y)
    for k in PONTOS_ADAPTACAO:
        erros = []
        for _ in range(repeticoes if k > 0 else 1):
            if k == 0:
                previsto = modelo_treinado.predict(X)
                erros.append(metricas(y, previsto)["mae_log"])
                continue
            indices = rng.choice(len(y), size=k, replace=False)
            mascara = np.ones(len(y), dtype=bool)
            mascara[indices] = False
            adaptado = ReferenciaRecalibracaoIntercepto(modelo_treinado)
            adaptado.fit(X.iloc[indices] if hasattr(X, "iloc") else X[indices], y[indices])
            previsto = adaptado.predict(X.iloc[mascara] if hasattr(X, "iloc") else X[mascara])
            erros.append(metricas(y[mascara], previsto)["mae_log"])
        linhas.append({
            "pontos_locais": k,
            "mae_log_medio": float(np.mean(erros)),
            "mae_log_desvio": float(np.std(erros)),
        })
    return pd.DataFrame(linhas)


def transferencia_util(erro_modelo: float, erro_referencia: float) -> bool:
    """Critério do projeto: redução mínima de 10% do erro."""
    if erro_referencia <= 0:
        return False
    reducao = (erro_referencia - erro_modelo) / erro_referencia
    return reducao >= LIMIAR_TRANSFERENCIA
