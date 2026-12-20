from dsaplicado.datos import parsear_mindicador


def test_parsear_mindicador_ordena_y_convierte_fechas_a_hora_chilena():
    respuesta = {
        "codigo": "tpm",
        "serie": [
            {"fecha": "2024-12-30T03:00:00.000Z", "valor": 5},
            {"fecha": "2024-07-01T04:00:00.000Z", "valor": 5.75},
        ],
    }
    serie = parsear_mindicador(respuesta)
    assert serie.name == "tpm"
    assert [str(f.date()) for f in serie.index] == ["2024-07-01", "2024-12-30"]
    assert serie.iloc[0] == 5.75


def test_parsear_mindicador_vacio():
    assert parsear_mindicador({"codigo": "ipc", "serie": []}).empty


def test_raiz_repositorio_desde_subcarpeta(tmp_path):
    from dsaplicado.datos import raiz_repositorio

    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "finanzas" / "figuras"
    sub.mkdir(parents=True)
    assert raiz_repositorio(sub) == tmp_path.resolve()


def test_separar_etiquetas_respeta_distancia_minima():
    from dsaplicado.graficos import separar_etiquetas

    res = separar_etiquetas({"a": 1.0, "b": 1.01, "c": 1.02, "d": 5.0}, 0.1)
    valores = sorted(res.values())
    assert all(b - a >= 0.1 - 1e-12 for a, b in zip(valores, valores[1:]))


class _RespuestaFalsa:
    def __init__(self, estado, datos=None, texto=""):
        self.status_code = estado
        self._datos = datos
        self.text = texto

    def json(self):
        if self._datos is None:
            raise ValueError("sin JSON")
        return self._datos

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} Client Error")


def test_leer_clave_fred_prefiere_el_entorno_y_busca_el_env_hacia_arriba(tmp_path, monkeypatch):
    from dsaplicado.datos import leer_clave_fred

    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / ".env").write_text("CMF_API_KEY=x\nFRED_API_KEY=\"desde_archivo\"\n", encoding="utf-8")
    sub = tmp_path / "notebooks"
    sub.mkdir()
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert leer_clave_fred(sub) == "desde_archivo"
    monkeypatch.setenv("FRED_API_KEY", "desde_entorno")
    assert leer_clave_fred(sub) == "desde_entorno"


def test_leer_clave_fred_sin_clave_devuelve_none(tmp_path, monkeypatch):
    from dsaplicado.datos import leer_clave_fred

    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert leer_clave_fred(tmp_path) is None


def test_parsear_fred_api_descarta_dias_sin_dato_y_ordena():
    from dsaplicado.datos import parsear_fred_api

    respuesta = {"observations": [
        {"date": "2026-12-17", "value": "4.31"},
        {"date": "2026-12-15", "value": "4.3"},
        {"date": "2026-12-16", "value": "."},
    ]}
    serie = parsear_fred_api(respuesta, "DGS1MO")
    assert serie.name == "DGS1MO" and serie.index.name == "fecha"
    assert [str(f.date()) for f in serie.index] == ["2026-12-15", "2026-12-17"]
    assert serie.iloc[-1] == 4.31
    assert parsear_fred_api({"observations": []}, "DGS1MO").empty


def test_cargar_fred_con_clave_usa_la_api_y_guarda_el_csv(tmp_path, monkeypatch):
    import pandas as pd

    from dsaplicado import datos

    pedidos = []

    def get_falso(url, params=None, timeout=None):
        pedidos.append((url, params))
        return _RespuestaFalsa(200, {"observations": [{"date": "2026-12-17", "value": "4.31"}]})

    monkeypatch.setenv("FRED_API_KEY", "clave-secreta")
    monkeypatch.setattr(datos.requests, "get", get_falso)
    serie = datos.cargar_fred("DGS1MO", tmp_path, actualizar=True)
    assert pedidos[0][0] == datos.URL_FRED_API and pedidos[0][1]["series_id"] == "DGS1MO"
    assert serie.iloc[0] == 4.31
    guardada = pd.read_csv(tmp_path / "fred_DGS1MO.csv", index_col="fecha", parse_dates=True)["DGS1MO"]
    assert guardada.iloc[0] == 4.31


def test_cargar_fred_no_muestra_la_clave_en_los_errores(tmp_path, monkeypatch):
    import pytest

    from dsaplicado import datos

    def get_falso(url, params=None, timeout=None):
        return _RespuestaFalsa(400, {"error_message": "Bad Request. The value clave-secreta is not registered."})

    monkeypatch.setenv("FRED_API_KEY", "clave-secreta")
    monkeypatch.setattr(datos.requests, "get", get_falso)
    with pytest.raises(datos.ErrorFRED) as error:
        datos.cargar_fred("DGS1MO", tmp_path, actualizar=True)
    assert "clave-secreta" not in str(error.value) and "400" in str(error.value)


def test_cargar_fred_sin_clave_explica_como_obtenerla(tmp_path, monkeypatch):
    import pytest

    from dsaplicado import datos

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(datos, "leer_clave_fred", lambda raiz=None: None)
    monkeypatch.setattr(datos.requests, "get", lambda url, timeout=None: _RespuestaFalsa(403))
    with pytest.raises(datos.ErrorFRED, match="FRED_API_KEY"):
        datos.cargar_fred("DGS1MO", tmp_path, actualizar=True)
