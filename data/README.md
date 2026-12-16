# Dados

Arquivos esperados em `data/raw/`, sem edição, com a fonte de cada um:

| Arquivo | Base | Fonte |
|---|---|---|
| `base_a_pooled_283.csv` e demais abas em CSV | A, treino | Mendeley Data, DOI 10.17632/42knjyprjz.2. Planilha obtida da versão 1, 8 abas, aba principal com 509 linhas. A versão 2 lista só o código. |
| `base_b_durum.csv` | B, avaliação | DURUM, Urban Runoff MP Database 2018-2024, 180 registros em partículas/L. |
| `base_c_hartz.csv` | C, avaliação | Hartz et al. 2025, suplemento, DOI 10.3389/fenvs.2025.1600570, licença CC BY. 1.538 linhas, 355 de água doce utilizáveis. |

Regras:

1. Nada em `data/raw/` é editado à mão. Toda limpeza acontece em código e gera arquivo em `data/processed/`.
2. Cada exclusão de observação é registrada com motivo no relatório de harmonização.
3. Auditoria de sobreposição entre as Bases A e C: 37 de 355 pontos da Base C têm vizinho próximo na Base A. O bolsista cruza os estudos primários e exclui os repetidos, registrando a decisão aqui.
4. Coordenadas: Base A tem coordenadas em 400 de 509 observações. Sem coordenada, sem variável territorial, e a observação fica fora do treino com preditores territoriais.

As planilhas originais em xlsx ficam na cópia local do projeto. No GitHub os dados entram em CSV, uma aba por arquivo, porque a integração só aceita arquivos de texto.
