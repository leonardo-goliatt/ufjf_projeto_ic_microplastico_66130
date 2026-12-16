"""Harmonização das três bases para um esquema comum.

Esquema de saída, uma linha por observação:
    base, estudo, sitio, latitude, longitude, ano, itens_m3, log_itens_m3,
    malha_um, metodo_coleta

Cada leitura registra exclusões com motivo. Nada é excluído em silêncio.
Colunas conferidas nos arquivos em 16/12/2026.
"""

import numpy as np
import pandas as pd

from .config import ARQUIVOS

COLUNAS = ["base", "estudo", "sitio", "latitude", "longitude", "ano",
           "itens_m3", "log_itens_m3", "malha_um", "metodo_coleta"]


def _finalizar(df: pd.DataFrame, base: str, exclusoes: list) -> pd.DataFrame:
    df = df.copy()
    df["base"] = base
    for coluna in ["latitude", "longitude", "ano", "itens_m3", "malha_um"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    sem_resposta = df["itens_m3"].isna() | (df["itens_m3"] <= 0)
    exclusoes.append((base, "sem concentração positiva em itens/m3",
                      int(sem_resposta.sum())))
    df = df[~sem_resposta]
    df["log_itens_m3"] = np.log10(df["itens_m3"])
    return df[COLUNAS].reset_index(drop=True)


def ler_base_a(exclusoes: list) -> pd.DataFrame:
    """Base A: meta-análise global de rios (Mendeley Data).

    Usa a aba Pooled_283, observações já harmonizadas em itens/m3.
    Concentração: coluna 'Mean Conc'. Malha: 'mesh_um'.
    """
    bruto = pd.read_excel(ARQUIVOS["A"], sheet_name="Pooled_283")
    df = pd.DataFrame({
        "estudo": bruto["Article"],
        "sitio": bruto["River"].astype(str) + " | " + bruto["Sites"].astype(str),
        "latitude": bruto["Latitude"],
        "longitude": bruto["Longitude"],
        "ano": bruto["sample_year"],
        "itens_m3": bruto["Mean Conc"],
        "malha_um": bruto["mesh_um"],
        "metodo_coleta": bruto.get("Sampling method", np.nan),
    })
    return _finalizar(df, "A", exclusoes)


def ler_base_b(exclusoes: list) -> pd.DataFrame:
    """Base B: DURUM, escoamento urbano.

    Concentração padronizada em partículas/L, convertida para itens/m3
    multiplicando por 1000. Malha: limite inferior 'x1M_um'.
    """
    bruto = pd.read_excel(ARQUIVOS["B"], sheet_name="Urban Runoff MP Database")
    df = pd.DataFrame({
        "estudo": bruto["Author (s) and Publication Year"],
        "sitio": bruto["Sampling location"],
        "latitude": bruto["Decimal Latitude"],
        "longitude": bruto["Decimal Longitude"],
        "ano": pd.to_datetime(bruto["Date"], errors="coerce", format="mixed").dt.year,
        "itens_m3": pd.to_numeric(
            bruto["Standardized Concentration (particles/L)"], errors="coerce"
        ) * 1000,
        "malha_um": bruto["x1M_um"],
        "metodo_coleta": bruto["Sampling method (standardized)"],
    })
    return _finalizar(df, "B", exclusoes)


def ler_base_c(exclusoes: list) -> pd.DataFrame:
    """Base C: Hartz et al. 2025, suplemento em CSV.

    Filtra água doce (Flowing, Standing, Standing Water, Estuary) e usa
    'avg. conc / items/m^3'. Malha: 'Mesh Size /mikrometer'.
    """
    bruto = pd.read_csv(ARQUIVOS["C"])
    doce = bruto[bruto["Water Body Type"] != "Ocean"].copy()
    exclusoes.append(("C", "oceano, fora do escopo de água doce",
                      int((bruto["Water Body Type"] == "Ocean").sum())))
    df = pd.DataFrame({
        "estudo": doce["Author"] + " " + doce["Publication Year"].astype(str),
        "sitio": doce["Water Body"],
        "latitude": doce["Latitude"],
        "longitude": doce["Longitude"],
        "ano": doce["Sampling Year"],
        "itens_m3": doce["avg. conc / items/m^3"],
        "malha_um": doce["Mesh Size /mikrometer"],
        "metodo_coleta": doce["Sampling Method"],
    })
    return _finalizar(df, "C", exclusoes)


def harmonizar() -> pd.DataFrame:
    exclusoes = []
    partes = [ler_base_a(exclusoes), ler_base_b(exclusoes), ler_base_c(exclusoes)]
    for base, motivo, n in exclusoes:
        print(f"Exclusões base {base}: {n} por {motivo}")
    return pd.concat(partes, ignore_index=True)
