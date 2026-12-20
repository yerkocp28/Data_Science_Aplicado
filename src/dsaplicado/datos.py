"""Descarga y caché de datos públicos: precios de acciones e indicadores de Chile.

Cada función de carga guarda una copia en CSV. Así los notebooks son
reproducibles aunque la fuente cambie o no haya conexión.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import requests

# Acciones del IPSA con historia completa desde 2019 en Yahoo Finance.
# Se excluye LATAM (LTM.SN) porque su quiebra y reestructuración de 2020-2022
# distorsiona cualquier estimación de retorno y covarianza.
ACCIONES_IPSA = {
    "BCI.SN": "BCI",
    "BSANTANDER.SN": "Santander",
    "CHILE.SN": "Banco de Chile",
    "CENCOSUD.SN": "Cencosud",
    "CMPC.SN": "CMPC",
    "COPEC.SN": "Copec",
    "ENELCHILE.SN": "Enel Chile",
    "FALABELLA.SN": "Falabella",
    "SQM-B.SN": "SQM-B",
}

# ETF It Now IPSA: replica el índice IPSA y cotiza en pesos chilenos.
BENCHMARK_IPSA = {"CFMITNIPSA.SN": "ETF IPSA"}

URL_MINDICADOR = "https://mindicador.cl/api/{codigo}/{anio}"


def raiz_repositorio(desde: str | Path | None = None) -> Path:
    """Busca hacia arriba la carpeta que contiene pyproject.toml.

    Permite que los notebooks usen rutas relativas al repositorio sin importar
    desde qué carpeta se ejecutan.
    """
    actual = Path(desde or Path.cwd()).resolve()
    for carpeta in (actual, *actual.parents):
        if (carpeta / "pyproject.toml").exists():
            return carpeta
    raise FileNotFoundError("No se encontró la raíz del repositorio (pyproject.toml).")


def descargar_precios(tickers: dict[str, str], inicio: str, fin: str) -> pd.DataFrame:
    """Descarga precios de cierre ajustados desde Yahoo Finance.

    Parameters
    ----------
    tickers : dict
        Mapa de ticker de Yahoo a nombre legible, que se usa como columna.
    inicio, fin : str
        Fechas en formato AAAA-MM-DD. El día final no se incluye.
    """
    import yfinance as yf

    precios = yf.download(
        list(tickers), start=inicio, end=fin, auto_adjust=True, progress=False
    )["Close"]
    precios = precios.rename(columns=tickers)[list(tickers.values())]
    precios.index = pd.to_datetime(precios.index).tz_localize(None)
    precios.index.name = "fecha"
    return precios


def cargar_precios(
    ruta: str | Path,
    tickers: dict[str, str],
    inicio: str,
    fin: str,
    actualizar: bool = False,
) -> pd.DataFrame:
    """Lee precios desde el CSV en caché o los descarga si no existe."""
    ruta = Path(ruta)
    if ruta.exists() and not actualizar:
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)
    precios = descargar_precios(tickers, inicio, fin)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    precios.to_csv(ruta, float_format="%.6f")
    return precios


def parsear_mindicador(respuesta: dict) -> pd.Series:
    """Convierte la respuesta JSON de mindicador.cl en una serie ordenada por fecha."""
    serie = respuesta.get("serie", [])
    if not serie:
        return pd.Series(dtype=float, name=respuesta.get("codigo"))
    df = pd.DataFrame(serie)
    # Las fechas vienen en UTC a las 03:00 o 04:00, que es medianoche en Chile.
    fechas = pd.to_datetime(df["fecha"], utc=True).dt.tz_convert("America/Santiago")
    df["fecha"] = fechas.dt.tz_localize(None).dt.normalize()
    return (
        df.drop_duplicates("fecha")
        .set_index("fecha")["valor"]
        .astype(float)
        .sort_index()
        .rename(respuesta.get("codigo"))
    )


def descargar_indicador(codigo: str, anios: range | list[int]) -> pd.Series:
    """Descarga un indicador de mindicador.cl, por ejemplo tpm, dolar, ipc o imacec."""
    partes = []
    for anio in anios:
        resp = requests.get(URL_MINDICADOR.format(codigo=codigo, anio=anio), timeout=60)
        resp.raise_for_status()
        partes.append(parsear_mindicador(resp.json()))
    serie = pd.concat(partes).sort_index()
    serie = serie[~serie.index.duplicated()]
    serie.index.name = "fecha"
    return serie.rename(codigo)


def cargar_indicador(
    ruta: str | Path, codigo: str, anios: range | list[int], actualizar: bool = False
) -> pd.Series:
    """Lee un indicador desde el CSV en caché o lo descarga si no existe."""
    ruta = Path(ruta)
    if ruta.exists() and not actualizar:
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)[codigo]
    serie = descargar_indicador(codigo, anios)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    serie.to_csv(ruta)
    return serie


URL_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"
URL_FRED_API = "https://api.stlouisfed.org/fred/series/observations"


class ErrorFRED(RuntimeError):
    """Error al descargar una serie de FRED. El mensaje nunca incluye la clave."""


def leer_clave_fred(raiz: str | Path | None = None) -> str | None:
    """Clave gratuita de la API de FRED, o None si no hay.

    Se lee desde la variable de entorno FRED_API_KEY o desde la línea
    FRED_API_KEY de un archivo .env, buscado desde ``raiz`` (por defecto, la
    carpeta actual) hacia arriba hasta la raíz del repositorio. Se solicita en
    fredaccount.stlouisfed.org.
    """
    if os.environ.get("FRED_API_KEY"):
        return os.environ["FRED_API_KEY"].strip()
    actual = Path(raiz or Path.cwd()).resolve()
    for carpeta in (actual, *actual.parents):
        ruta = carpeta / ".env"
        if ruta.exists():
            coincidencia = re.search(r"^\s*FRED_API_KEY\s*=\s*(\S+)", ruta.read_text(encoding="utf-8-sig"), re.M)
            if coincidencia:
                return coincidencia.group(1).strip("\"'")
        if (carpeta / "pyproject.toml").exists():
            break
    return None


def parsear_fred_api(respuesta: dict, serie: str) -> pd.Series:
    """Convierte la respuesta JSON de la API de FRED en una serie, sin los días sin dato («.»)."""
    observaciones = pd.DataFrame(respuesta.get("observations") or [], columns=["date", "value"])
    valores = pd.to_numeric(observaciones["value"], errors="coerce")
    fechas = pd.DatetimeIndex(pd.to_datetime(observaciones["date"]), name="fecha")
    return pd.Series(valores.to_numpy(dtype=float), index=fechas, name=serie).dropna().sort_index()


def _descargar_fred_api(serie: str, clave: str) -> pd.Series:
    parametros = {"series_id": serie, "api_key": clave, "file_type": "json"}
    try:
        resp = requests.get(URL_FRED_API, params=parametros, timeout=60)
    except requests.RequestException as error:
        raise ErrorFRED(f"Falló la conexión con la API de FRED al pedir {serie}: {type(error).__name__}") from None
    try:
        respuesta = resp.json()
    except ValueError:
        respuesta = {}
    if resp.status_code != 200:
        detalle = str(respuesta.get("error_message", "")).replace(clave, "***")
        raise ErrorFRED(f"La API de FRED respondió {resp.status_code} al pedir {serie}. {detalle}".strip())
    return parsear_fred_api(respuesta, serie)


def _descargar_fred_csv(serie: str) -> pd.Series:
    import io

    try:
        resp = requests.get(URL_FRED.format(serie=serie), timeout=60)
        resp.raise_for_status()
    except requests.RequestException as error:
        raise ErrorFRED(
            f"FRED rechazó la descarga directa de {serie} ({type(error).__name__}). "
            "Agrega la clave gratuita FRED_API_KEY, que se pide en fredaccount.stlouisfed.org."
        ) from None
    tabla = pd.read_csv(io.StringIO(resp.text), na_values=".")
    tabla.columns = ["fecha", serie]
    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    return tabla.set_index("fecha")[serie].dropna()


def cargar_fred(serie: str, carpeta: str | Path, actualizar: bool = False) -> pd.Series:
    """Serie de la base FRED de la Reserva Federal de St. Louis, con caché en CSV.

    Con la clave FRED_API_KEY usa la API oficial. Sin clave intenta la descarga
    directa en CSV, que FRED rechazaba a los programas en diciembre de 2026.
    """
    ruta = Path(carpeta) / f"fred_{serie}.csv"
    if ruta.exists() and not actualizar:
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)[serie]
    clave = leer_clave_fred()
    serie_limpia = _descargar_fred_api(serie, clave) if clave else _descargar_fred_csv(serie)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    serie_limpia.to_csv(ruta)
    return serie_limpia
