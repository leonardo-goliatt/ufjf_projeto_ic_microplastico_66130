"""Passo 2: treinar na Base A e avaliar transferência para B e C.

Pré-requisito: variáveis territoriais extraídas por coordenada e
salvas junto às bases harmonizadas. A extração é a próxima etapa do
bolsista, com fontes públicas globais idênticas para as três bases.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microplasticos.avaliacao import curva_adaptacao, metricas, transferencia_util
from microplasticos.config import COLUNA_RESPOSTA_LOG, DATA_PROCESSED, RESULTS
from microplasticos.modelos import ReferenciaMediaGlobal, criar_modelos

COLUNAS_ID = ["base", "estudo", "sitio", "latitude", "longitude", "ano",
              "itens_m3", COLUNA_RESPOSTA_LOG]


def main():
    dados = pd.read_csv(DATA_PROCESSED / "bases_harmonizadas.csv")
    preditoras = [c for c in dados.columns if c not in COLUNAS_ID]
    if not preditoras:
        raise SystemExit(
            "Sem variáveis preditoras. Extraia as variáveis territoriais "
            "por coordenada antes deste passo."
        )
    treino = dados[dados["base"] == "A"]
    X_treino, y_treino = treino[preditoras], treino[COLUNA_RESPOSTA_LOG]

    referencia = ReferenciaMediaGlobal().fit(X_treino, y_treino)
    RESULTS.mkdir(parents=True, exist_ok=True)
    linhas = []
    for nome, modelo in criar_modelos().items():
        modelo.fit(X_treino, y_treino)
        for base in ["B", "C"]:
            teste = dados[dados["base"] == base]
            X_teste, y_teste = teste[preditoras], teste[COLUNA_RESPOSTA_LOG]
            erro = metricas(y_teste, modelo.predict(X_teste))
            erro_ref = metricas(y_teste, referencia.predict(X_teste))
            linhas.append({
                "modelo": nome, "base": base, **erro,
                "mae_referencia": erro_ref["mae_log"],
                "transferencia_util": transferencia_util(
                    erro["mae_log"], erro_ref["mae_log"]
                ),
            })
            curva = curva_adaptacao(modelo, X_teste, y_teste)
            curva.insert(0, "base", base)
            curva.insert(0, "modelo", nome)
            curva.to_csv(RESULTS / f"curva_adaptacao_{nome}_base{base}.csv",
                         index=False)
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(RESULTS / "transferencia_resumo.csv", index=False)
    print(resumo)


if __name__ == "__main__":
    main()
