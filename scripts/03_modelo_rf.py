"""Passo 3: Random Forest treinado na Base A, transferência para B e C.

Mesma metodologia do modelo linear: treino na Base A, transferência
zero-shot, referência de média global, curva de adaptação por
recalibração de intercepto e critério de 10%. A comparação direta com
o linear fica em results/modelo_rf_resumo.csv.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microplasticos.avaliacao import curva_adaptacao, metricas, transferencia_util
from microplasticos.config import COLUNA_RESPOSTA_LOG, DATA_PROCESSED, RESULTS, SEMENTE
from microplasticos.harmonizacao import harmonizar
from microplasticos.modelo_linear import PREDITORAS, preparar_preditoras
from microplasticos.modelos import ReferenciaMediaGlobal


def criar_modelo_rf() -> Pipeline:
    """Random Forest com imputação pela mediana ajustada no treino."""
    return Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(
            n_estimators=500, random_state=SEMENTE, n_jobs=-1
        )),
    ])


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    dados = harmonizar()
    dados.to_csv(DATA_PROCESSED / "bases_harmonizadas.csv", index=False)
    print(dados.groupby("base").size().rename("observacoes"))

    X = preparar_preditoras(dados)
    y = dados[COLUNA_RESPOSTA_LOG]
    treino = dados["base"] == "A"

    modelo = criar_modelo_rf()
    modelo.fit(X[treino], y[treino])
    importancias = pd.Series(
        modelo.named_steps["rf"].feature_importances_,
        index=PREDITORAS, name="importancia",
    ).sort_values(ascending=False)
    print("\nImportância das preditoras (Random Forest):")
    print(importancias.round(3).to_string())

    referencia = ReferenciaMediaGlobal().fit(X[treino], y[treino])
    linhas = []
    for base in ["A", "B", "C"]:
        mascara = dados["base"] == base
        erro = metricas(y[mascara], modelo.predict(X[mascara]))
        erro_ref = metricas(y[mascara], referencia.predict(X[mascara]))
        linhas.append({
            "base": base, **erro,
            "mae_referencia_media": erro_ref["mae_log"],
            "transferencia_util": transferencia_util(
                erro["mae_log"], erro_ref["mae_log"]
            ) if base != "A" else None,
        })
        if base != "A":
            curva = curva_adaptacao(modelo, X[mascara], y[mascara])
            curva.insert(0, "base", base)
            curva.to_csv(RESULTS / f"curva_adaptacao_rf_base{base}.csv",
                         index=False)
            print(f"\nCurva de adaptação, base {base}:")
            print(curva.round(3).to_string(index=False))

    resumo = pd.DataFrame(linhas)
    resumo.to_csv(RESULTS / "modelo_rf_resumo.csv", index=False)
    print("\nResumo transferência zero-shot:")
    print(resumo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
