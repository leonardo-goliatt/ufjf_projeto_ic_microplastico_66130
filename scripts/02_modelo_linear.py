"""Passo 2: modelo linear treinado na Base A, transferência para B e C.

Roda a metodologia completa com o modelo mais simples: treino na
Base A, transferência zero-shot, referências de média global e
recalibração de intercepto, curva de adaptação e critério de 10%.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microplasticos.avaliacao import curva_adaptacao, metricas, transferencia_util
from microplasticos.config import COLUNA_RESPOSTA_LOG, DATA_PROCESSED, RESULTS
from microplasticos.harmonizacao import harmonizar
from microplasticos.modelo_linear import coeficientes, criar_modelo_linear, preparar_preditoras
from microplasticos.modelos import ReferenciaMediaGlobal


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    dados = harmonizar()
    dados.to_csv(DATA_PROCESSED / "bases_harmonizadas.csv", index=False)
    print(dados.groupby("base").size().rename("observacoes"))

    X = preparar_preditoras(dados)
    y = dados[COLUNA_RESPOSTA_LOG]
    treino = dados["base"] == "A"

    modelo = criar_modelo_linear()
    modelo.fit(X[treino], y[treino])
    print("\nCoeficientes (Ridge, preditoras padronizadas):")
    print(coeficientes(modelo).round(3).to_string())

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
            curva.to_csv(RESULTS / f"curva_adaptacao_linear_base{base}.csv",
                         index=False)
            print(f"\nCurva de adaptação, base {base}:")
            print(curva.round(3).to_string(index=False))

    resumo = pd.DataFrame(linhas)
    resumo.to_csv(RESULTS / "modelo_linear_resumo.csv", index=False)
    print("\nResumo transferência zero-shot:")
    print(resumo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
