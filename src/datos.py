"""Carga y preparación del dataset "Distributed Transformer Monitoring" (Kaggle).

Los CSV no se incluyen en el repositorio: descárgalos de Kaggle y ponlos en data/.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OBJETIVO = "MOG_A"  # alarma del indicador magnético de nivel de aceite

DESCRIPCION = {
    "OTI": "Temperatura del aceite",
    "WTI": "Indicador de temperatura del devanado",
    "ATI": "Temperatura ambiente",
    "OLI": "Nivel de aceite (%)",
    "OTI_A": "Alarma de temperatura del aceite",
    "OTI_T": "Disparo por temperatura del aceite",
    "MOG_A": "Alarma del indicador magnético de nivel de aceite",
    "VL1": "Voltaje fase 1", "VL2": "Voltaje fase 2", "VL3": "Voltaje fase 3",
    "IL1": "Corriente fase 1", "IL2": "Corriente fase 2", "IL3": "Corriente fase 3",
    "VL12": "Voltaje línea 1-2", "VL23": "Voltaje línea 2-3", "VL31": "Voltaje línea 3-1",
    "INUT": "Corriente del neutro",
}


def leer(nombre, data_dir=DATA_DIR):
    ruta = Path(data_dir) / f"{nombre}.csv"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encuentro {ruta}. Descarga el dataset 'Distributed Transformer Monitoring' "
            "de Kaggle y copia Overview.csv y CurrentVoltage.csv en la carpeta data/.")
    return pd.read_csv(ruta, parse_dates=["DeviceTimeStamp"])


def cargar_como_tesis(data_dir=DATA_DIR):
    """Unión tal como se hizo en 2025: sin quitar marcas de tiempo repetidas."""
    return leer("Overview", data_dir).merge(leer("CurrentVoltage", data_dir), on="DeviceTimeStamp")


def cargar(data_dir=DATA_DIR):
    """Unión corregida: una fila por marca de tiempo, ordenada en el tiempo."""
    ov = leer("Overview", data_dir).drop_duplicates("DeviceTimeStamp")
    cv = leer("CurrentVoltage", data_dir).drop_duplicates("DeviceTimeStamp")
    df = ov.merge(cv, on="DeviceTimeStamp").sort_values("DeviceTimeStamp")
    df[OBJETIVO] = df[OBJETIVO].astype(int)
    return df.reset_index(drop=True)


def separar(df, quitar=()):
    """Devuelve X, y sin la marca de tiempo ni las columnas indicadas."""
    X = df.drop(columns=["DeviceTimeStamp", OBJETIVO, *quitar])
    return X, df[OBJETIVO].astype(int)
