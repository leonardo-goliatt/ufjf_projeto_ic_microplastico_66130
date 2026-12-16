from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
RESULTS = RAIZ / "results"

ARQUIVOS = {
    "A": DATA_RAW / "base_a_mendeley.xlsx",
    "B": DATA_RAW / "base_b_durum.xlsx",
    "C": DATA_RAW / "base_c_hartz.csv",
}

# Resposta do projeto: concentração em itens/m3, modelada em escala log.
COLUNA_RESPOSTA = "itens_m3"
COLUNA_RESPOSTA_LOG = "log_itens_m3"

# Critério pré-declarado no projeto: transferência útil exige redução
# mínima de 10% do erro em relação à melhor referência.
LIMIAR_TRANSFERENCIA = 0.10

# Curva de adaptação: pontos locais usados para adaptar o modelo.
PONTOS_ADAPTACAO = [0, 5, 10, 20]

SEMENTE = 42
