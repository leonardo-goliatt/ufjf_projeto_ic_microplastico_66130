# UFJF Projeto IC Microplásticos 66130

Transferência de aprendizado para previsão de microplásticos em águas superficiais.
Projeto PIBIC/FAPEMIG, Edital PROPP/Pesquisa 05/2026, coordenação de Leonardo Goliatt (UFJF), com Francisco Ricardo Dias Neto e bolsista de iniciação científica.

## Pergunta

Quanto um modelo treinado numa base pública de microplásticos transfere para outra base independente, e quantos pontos locais são necessários para adaptar o modelo a uma bacia sem monitoramento?

## Bases

- Base A, treino: meta-análise global de rios, Mendeley Data, DOI 10.17632/42knjyprjz.2, 509 observações harmonizadas, 283 agrupáveis em itens/m³.
- Base B, avaliação: DURUM, escoamento urbano, 180 registros, 2018 a 2024, partículas/L convertidas para itens/m³.
- Base C, avaliação: Hartz et al. 2025, Frontiers in Environmental Science, DOI 10.3389/fenvs.2025.1600570, 355 pontos de água doce utilizáveis de 19 estudos.

A sobreposição entre as Bases A e C foi medida em 37 de 355 pontos próximos. A auditoria de estudos repetidos entre as bases é tarefa do bolsista, registrada em `data/README.md`.

## Metodologia em código

1. Harmonização das três bases para itens/m³ e escala logarítmica, com dicionário de variáveis e registro de exclusões.
2. Variáveis territoriais idênticas por coordenada, em quatro grupos, extraídas de fontes públicas globais.
3. Modelos: XGBoost, Random Forest e TabPFN, hiperparâmetros ajustados só na Base A, com validação por estudo e por bacia.
4. Transferência zero-shot para as Bases B e C e curva de adaptação com 5, 10 e 20 pontos locais.
5. Quatro referências de comparação, incluindo recalibração de intercepto. Critério pré-declarado: redução mínima de 10% do erro para declarar transferência útil, com bootstrap por sítio.
6. SHAP por grupo de variáveis, deslocamento de distribuição e área de aplicabilidade.
7. Aplicação demonstrativa ao Rio Paraibuna, bacia sem monitoramento de microplásticos, com mapa e pontos prioritários de coleta.

## Estrutura

- `data/raw/`: arquivos originais das três bases, sem edição.
- `data/processed/`: bases harmonizadas geradas pelo código.
- `src/microplasticos/`: pacote Python do projeto.
- `scripts/`: pontos de entrada executáveis.
- `notebooks/`: exploração do bolsista.
- `results/`: métricas, figuras e relatórios gerados.

## Como rodar

```bash
pip install -r requirements.txt
python scripts/01_harmonizar_bases.py
python scripts/02_modelo_linear.py
```

## Estado

Estrutura criada em 16/12/2026. As três bases foram copiadas para `data/raw/` com hashes SHA-256 registrados no commit inicial. O modelo linear (Ridge) já rodou de ponta a ponta em `scripts/02_modelo_linear.py`: harmonização com 188 observações na Base A, 172 na B e 353 na C; transferência zero-shot abaixo do critério de 10% nas Bases B e C (MAE log 2,52 e 1,39); com recalibração de intercepto usando 5 pontos locais, MAE log 1,05 na B e 0,90 na C. Resultados em `results/modelo_linear_resumo.csv` e `results/curva_adaptacao_linear_base*.csv`. Próximo passo: trocar o modelo linear por Random Forest, XGBoost e TabPFN mantendo o mesmo protocolo. Repositório GitHub privado `ufjf_projeto_ic_microplastico_66130` pendente de criação na conta leonardo-goliatt e de inclusão na seleção do app; o push fica pronto assim que o repositório existir.
