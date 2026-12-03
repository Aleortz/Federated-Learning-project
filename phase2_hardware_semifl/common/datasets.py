"""
Registro de datasets del examen final: adult (CenFL), bank, diabetes y agnews.

    from common import datasets
    ds = datasets.cargar("bank", seed=42)          # -> common.data.Dataset (X, y, splits, clases, huella)

Los CSV van en data/ (raiz del repositorio) con estos nombres:

    bank      bank-additional-full.csv                     UCI Bank Marketing (carpeta bank-additional)
    diabetes  diabetes_012_health_indicators_BRFSS2015.csv  Kaggle "Diabetes Health Indicators" (BRFSS 2015)
    agnews    agnews_train.csv                             AG News, train (120 000 noticias, 4 clases)
    adult     adult.csv                                    UCI Census Income (CenFL)

Todo es DETERMINISTA para (archivo, seed, val_frac, test_frac, hash_dim, max_rows): cada PC
reconstruye la misma matriz sin intercambiar datos y la huella coincide. Splits estratificados
(common/data.separar); la estandarizacion usa estadisticas del split de ENTRENAMIENTO (misma
simplificacion documentada que Adult).

AG News: texto -> hashing de unigramas y bigramas a `hash_dim` columnas con zlib.crc32 (NO
hash() de Python, que cambia entre procesos), log(1 + tf) y norma L2. Sin vocabulario que
ajustar: identico en todas las maquinas. Para que quepa en la RAM de una laptop se toma una
submuestra estratificada de `max_rows` noticias (0 = todas) y X se guarda en float32.
"""
import csv
import os
import re
import zlib

import numpy as np

from common import data
from common.data import Dataset, DatasetError, separar

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("SFL_DATA_DIR", os.path.join(_BASE, "data"))

ARCHIVOS = {
    "adult": "adult.csv",
    "bank": "bank-additional-full.csv",
    "diabetes": "diabetes_012_health_indicators_BRFSS2015.csv",
    "agnews": "agnews_train.csv",
}
NOMBRES = tuple(ARCHIVOS)
CLASES = {
    "adult": data.CLASES,
    "bank": ("no", "yes"),
    "diabetes": ("sin_diabetes", "prediabetes", "diabetes"),
    "agnews": ("World", "Sports", "Business", "Sci/Tech"),
}
FUENTES = {
    "bank": "https://archive.ics.uci.edu/dataset/222/bank+marketing (bank-additional.zip)",
    "diabetes": "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset",
    "agnews": "https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset (train.csv)",
    "adult": "https://archive.ics.uci.edu/dataset/2/adult",
}
HASH_DIM = 2048
MAX_ROWS_AGNEWS = 30000

# Tasa de aprendizaje recomendada por dataset (barrido centralizado, 10 epocas, test):
#   bank lr 0.1 -> acc 0.901 / AUC 0.78 ; diabetes lr 0.1 -> acc 0.847 / AUC 0.78 ;
#   agnews lr 1.0 (hash 2048) -> acc 0.76 / AUC 0.93. Los rasgos de texto tienen norma 1 y
#   necesitan pasos mas grandes. La usan scripts/grilla.py y scripts/baseline_tradicional.py.
LR_RECOMENDADO = {"adult": 0.1, "bank": 0.1, "diabetes": 0.1, "agnews": 1.0}


def ruta_por_defecto(nombre):
    if nombre == "adult":
        return data.ADULT_CSV                     # respeta SFL_DATA_CSV, como el CenFL
    return os.path.join(DATA_DIR, ARCHIVOS[nombre])


def cargar(nombre="adult", csv_path=None, val_frac=0.10, test_frac=0.20, seed=42, hash_dim=HASH_DIM,
           max_rows=None):
    """Devuelve un common.data.Dataset con X, y, splits, clases y huella()."""
    if nombre not in ARCHIVOS:
        raise ValueError(f"dataset desconocido {nombre!r}; usa uno de {NOMBRES}")
    ruta = csv_path or ruta_por_defecto(nombre)
    if not os.path.exists(ruta):
        raise DatasetError(f"no existe '{ruta}'. Descarga {nombre} de {FUENTES[nombre]} y guardalo como "
                           f"data/{ARCHIVOS[nombre]}")
    if nombre == "adult":
        ds = data.cargar(ruta, val_frac, test_frac, seed)
        ds.nombre = "adult"
        return ds
    if nombre == "bank":
        return _bank(ruta, val_frac, test_frac, seed)
    if nombre == "diabetes":
        return _diabetes(ruta, val_frac, test_frac, seed)
    return _agnews(ruta, val_frac, test_frac, seed, hash_dim,
                   MAX_ROWS_AGNEWS if max_rows is None else max_rows)


def etiquetas(nombre, csv_path=None, **kw):
    return cargar(nombre, csv_path, **kw).y


# ---------------------------------------------------------------------------- utilidades
def _estandarizar(M, train_idx):
    media, desv = M[train_idx].mean(0), M[train_idx].std(0)
    desv[desv == 0] = 1.0
    return (M - media) / desv


def _one_hot(valores, prefijo):
    cats = sorted(set(valores))
    v = np.asarray(valores)
    return np.stack([(v == k).astype(np.float64) for k in cats], axis=1), [f"{prefijo}={k}" for k in cats]


# ---------------------------------------------------------------------------- Bank Marketing
BANK_NUM = ("age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
            "euribor3m", "nr.employed")
BANK_CAT = ("job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week",
            "poutcome")


def _bank(ruta, val_frac, test_frac, seed):
    """
    41 188 llamadas, etiqueta y (yes = suscribio). Se QUITA `duration`: solo se conoce despues de
    la llamada y filtraria la etiqueta. pdays = 999 significa "sin contacto previo": se agrega el
    indicador sin_contacto_previo y pdays pasa a 0 en esos casos antes de estandarizar.
    """
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f, delimiter=";"))
    faltan = [c for c in BANK_NUM + BANK_CAT + ("y",) if not filas or c not in filas[0]]
    if faltan:
        raise DatasetError(f"{ruta}: vacio o sin columnas {faltan} (¿es bank-additional-full.csv, separado por ';'?)")
    y = np.array([1 if f["y"].strip() == "yes" else 0 for f in filas], dtype=np.int64)
    tr, va, te = separar(y, val_frac, test_frac, seed)
    num = np.array([[float(f[c]) for c in BANK_NUM] for f in filas])
    j = BANK_NUM.index("pdays")
    sin_contacto = (num[:, j] == 999).astype(np.float64)
    num[sin_contacto == 1, j] = 0.0
    columnas, nombres = [_estandarizar(num, tr), sin_contacto[:, None]], list(BANK_NUM) + ["sin_contacto_previo"]
    for c in BANK_CAT:
        m, n = _one_hot([f[c].strip() for f in filas], c)
        columnas.append(m)
        nombres += n
    return Dataset(np.concatenate(columnas, axis=1), y, tr, va, te, nombres, seed, CLASES["bank"], "bank")


# ---------------------------------------------------------------------------- Diabetes 012
DIAB_NO_BINARIAS = ("BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income")


def _diabetes(ruta, val_frac, test_frac, seed):
    """253 680 respuestas BRFSS 2015, etiqueta Diabetes_012 (0 sin, 1 prediabetes, 2 diabetes)."""
    with open(ruta, newline="", encoding="utf-8") as f:
        lector = csv.reader(f)
        cab = next(lector, None)
        filas = np.array([[float(v) for v in fila] for fila in lector if fila])
    if not cab or "Diabetes_012" not in cab or filas.size == 0:
        raise DatasetError(f"{ruta}: vacio o sin la columna Diabetes_012 (¿es la version 012?)")
    iy = cab.index("Diabetes_012")
    y = filas[:, iy].astype(np.int64)
    tr, va, te = separar(y, val_frac, test_frac, seed)
    cols = [c for c in cab if c != "Diabetes_012"]
    X = filas[:, [cab.index(c) for c in cols]]
    idx = [cols.index(c) for c in DIAB_NO_BINARIAS]
    X[:, idx] = _estandarizar(X[:, idx], tr)
    return Dataset(X, y, tr, va, te, cols, seed, CLASES["diabetes"], "diabetes")


# ---------------------------------------------------------------------------- AG News
_TOKEN = re.compile(r"[a-z0-9']+")


def _rasgos_texto(texto, hash_dim):
    toks = _TOKEN.findall(texto.lower())
    vec = np.zeros(hash_dim, dtype=np.float64)
    for t in toks + [a + " " + b for a, b in zip(toks, toks[1:])]:
        vec[zlib.crc32(t.encode("utf-8")) % hash_dim] += 1.0
    np.log1p(vec, out=vec)
    nrm = np.linalg.norm(vec)
    return vec / nrm if nrm > 0 else vec


def _agnews(ruta, val_frac, test_frac, seed, hash_dim, max_rows):
    """
    Acepta el CSV sin cabecera (formato original: clase 1-4, titulo, descripcion) o con cabecera
    "Class Index,Title,Description" (Kaggle). Texto = titulo + descripcion.
    """
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = [fila for fila in csv.reader(f) if fila]
    if filas and not filas[0][0].strip().isdigit():
        filas = filas[1:]                                     # cabecera de Kaggle
    if not filas or len(filas[0]) < 3:
        raise DatasetError(f"{ruta}: se esperaban columnas clase, titulo, descripcion")
    y_full = np.array([int(f[0]) - 1 for f in filas], dtype=np.int64)
    if y_full.min() < 0 or y_full.max() > 3:
        raise DatasetError(f"{ruta}: las clases deben ser 1-4")
    sel = np.arange(len(filas))
    if max_rows and max_rows < len(filas):                    # submuestra estratificada y reproducible
        rng = np.random.default_rng(seed)
        por_clase = []
        for c in range(4):
            idx = np.flatnonzero(y_full == c)
            k = int(round(max_rows * len(idx) / len(filas)))
            por_clase.append(rng.choice(idx, size=k, replace=False))
        sel = np.sort(np.concatenate(por_clase))
    y = y_full[sel]
    X = np.empty((len(sel), hash_dim), dtype=np.float32)
    for i, j in enumerate(sel):
        X[i] = _rasgos_texto(filas[j][1].replace("\\", " ") + " " + filas[j][2].replace("\\", " "), hash_dim)
    tr, va, te = separar(y, val_frac, test_frac, seed)
    return Dataset(X, y, tr, va, te, [f"h{k}" for k in range(hash_dim)], seed, CLASES["agnews"], "agnews")
