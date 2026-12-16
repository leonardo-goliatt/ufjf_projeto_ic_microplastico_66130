"""Passo 1: harmonizar as três bases e salvar em data/processed/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microplasticos.config import DATA_PROCESSED
from microplasticos.harmonizacao import harmonizar


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    dados = harmonizar()
    saida = DATA_PROCESSED / "bases_harmonizadas.csv"
    dados.to_csv(saida, index=False)
    print(dados.groupby("base").size())
    print("Salvo em", saida)


if __name__ == "__main__":
    main()
