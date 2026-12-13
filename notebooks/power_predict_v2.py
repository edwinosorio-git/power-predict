# %% [markdown]
# # Power-Predict 2.0: revisión crítica de un modelo de fallas en transformadores
#
# **Edwin Osorio** · Especialización en Analítica de Datos (CUN)
#
# En mayo de 2025 presenté, junto con William Paredes y Santiago Fierro, el trabajo de grado
# *Power Predict: Modelo de predicción para fallas en transformadores*. El modelo Random Forest
# alcanzó un **accuracy de 98,9 %** y una sensibilidad de 95,6 %.
#
# Este notebook vuelve sobre ese trabajo con una pregunta incómoda: **¿ese 98,9 % se sostendría
# con un transformador real, en días que el modelo nunca vio?**
#
# 1. Reproduzco el resultado de la tesis.
# 2. Reviso los datos y encuentro por qué el resultado está inflado.
# 3. Evalúo de nuevo con un esquema que imita el uso real.
# 4. Propongo qué haría falta para un modelo útil.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import datos, evaluacion as ev, graficas as g

warnings.filterwarnings("ignore")
g.estilo()
IMG = Path.cwd().parent / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.precision", 3)

# %% [markdown]
# ## 1. Los datos
#
# El dataset público **Distributed Transformer Monitoring** (Kaggle) contiene lecturas de sensores
# IoT de **un transformador** de distribución, cada 15 minutos aproximadamente, entre junio de 2019
# y abril de 2020. Igual que en la tesis, uno las tablas `Overview` (temperaturas, nivel de aceite
# y alarmas) y `CurrentVoltage` (voltajes y corrientes por fase).
#
# La variable objetivo es `MOG_A`: la **alarma del indicador magnético de nivel de aceite**.

# %%
tesis = datos.cargar_como_tesis()
df = datos.cargar()
print(f"Unión como en la tesis: {len(tesis):,} filas")
print(f"Marcas de tiempo repetidas en Overview: "
      f"{datos.leer('Overview').DeviceTimeStamp.duplicated().sum():,}")
print(f"Unión corregida (una fila por momento): {len(df):,} filas")
print(f"Periodo: {df.DeviceTimeStamp.min():%d/%m/%Y} a {df.DeviceTimeStamp.max():%d/%m/%Y}")
print(f"Registros con alarma MOG_A: {df.MOG_A.sum():,} ({df.MOG_A.mean():.1%})")

# %% [markdown]
# **Primer hallazgo:** las marcas de tiempo repetidas hacían que la unión de la tesis duplicara
# registros (unas 1.700 filas de más). Desde aquí uso la unión corregida.
#
# ## 2. ¿Cuántas fallas hay realmente?

# %%
ov = df.set_index("DeviceTimeStamp")
alarma = ov[ov.MOG_A == 1].index
print(f"Primera alarma: {alarma.min():%d/%m/%Y %H:%M}")
print(f"Última alarma:  {alarma.max():%d/%m/%Y %H:%M}")
dias = pd.Series(alarma.date).nunique()
print(f"Días con alarma: {dias} — todos dentro de un mismo periodo continuo")

diario = ov.resample("D").agg({"OLI": "mean", "MOG_A": "max"})
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(diario.index, diario.OLI, color=g.AZUL, lw=2)
ax.axvspan(alarma.min(), alarma.max(), color=g.NARANJA, alpha=0.18, lw=0)
ax.text(alarma.min(), 104, " Único episodio de alarma", color=g.TEXTO, fontsize=9.5, va="bottom")
ax.set_ylim(30, 115)
ax.set_ylabel("Nivel de aceite (%)")
ax.set_title("Diez meses de datos, una sola alarma")
g.nota(ax, "Nivel de aceite promedio por día; la franja marca el periodo con la alarma MOG_A activa")
fig.savefig(IMG / "01-linea-de-tiempo.png")
plt.show()

# %% [markdown]
# **Segundo hallazgo:** en diez meses de datos, la "falla" ocurre en **un único episodio**, entre
# el 13 de julio y el 10 de agosto de 2019. Los ~2.000 registros con alarma no son 2.000
# fallas: son **la misma falla vista cada 15 minutos durante cuatro semanas**.
#
# ## 3. Reproducción de la tesis
#
# Partición aleatoria 80/20, los mismos tres modelos y el mismo umbral de 0,5.

# %%
X_t, y_t = datos.separar(tesis)
X_t = X_t.astype(float)
filas = []
for nombre, modelo in ev.modelos().items():
    if nombre == "Regresión logística":
        continue
    filas.append({"Modelo": nombre, **ev.evaluar_aleatorio(modelo, X_t, y_t)})
repro = pd.DataFrame(filas).set_index("Modelo")
tesis_reportado = pd.DataFrame(
    {"Accuracy": [0.989, 0.952, 0.987], "Sensibilidad (recall)": [0.956, 0.626, 0.958],
     "Especificidad": [0.992, 0.988, 0.990]},
    index=["Random Forest", "SVM", "XGBoost"])
comparacion = repro[["Accuracy", "Sensibilidad (recall)", "Especificidad"]].join(
    tesis_reportado, rsuffix=" (tesis)")
comparacion.round(3)

# %% [markdown]
# Los resultados se reproducen de cerca en Python: Random Forest da 98,3 % de accuracy frente al
# 98,9 % de la tesis, y XGBoost 98,2 % frente a 98,7 %. Las diferencias vienen de pasar de R a
# Python y del azar de la partición. El SVM sale mejor que en la tesis (85 % de sensibilidad frente
# a 63 %), probablemente por parámetros distintos entre librerías. La conclusión no cambia: **con
# partición aleatoria, todo parece excelente.** El problema no está en el código del modelo, sino
# en **cómo se evaluó**.
#
# ## 4. Por qué el 98,9 % está inflado
#
# ### 4.1 Un modelo que siempre dice "no hay falla" ya acierta casi el 90 %

# %%
print(f"Accuracy de predecir siempre 'sin falla': {1 - df.MOG_A.mean():.1%}")

# %% [markdown]
# Con clases tan desbalanceadas, el accuracy dice poco. Las métricas que importan para
# mantenimiento son la **sensibilidad** (¿cuántas fallas detecto?) y la **precisión** (¿cuántas
# alertas son reales?), resumidas en el **PR-AUC**.
#
# ### 4.2 El examen tenía las respuestas a 15 minutos de distancia

# %%
X, y = datos.separar(df)
X = X.astype(float)
ts = df.DeviceTimeStamp
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2,
                                  random_state=ev.SEMILLA, stratify=y)
gap = ev.minutos_al_vecino(ts.iloc[idx_tr], ts.iloc[idx_te])
print(f"Mediana de minutos entre un registro de prueba y el de entrenamiento más cercano: "
      f"{np.median(gap):.0f}")
print(f"Registros de prueba con un vecino de entrenamiento a 30 minutos o menos: "
      f"{(gap <= 30).mean():.0%}")

# %% [markdown]
# Con una partición aleatoria, casi todo registro de prueba tiene "un gemelo" en el entrenamiento
# tomado minutos antes o después, con lecturas casi idénticas. El modelo no necesita aprender qué
# causa una falla: le basta con **recordar en qué semanas estuvo la alarma activa**. Esto se
# conoce como **fuga de información** (*data leakage*).
#
# ### 4.3 El modelo lee el mismo sensor que dispara la alarma

# %%
print(df.groupby("MOG_A").OLI.describe()[["mean", "min", "50%", "max"]].round(1))

rf = ev.modelos()["Random Forest"].fit(X.iloc[idx_tr], y.iloc[idx_tr])
imp = pd.Series(rf.feature_importances_, X.columns).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
colores = [g.NARANJA if c == "OLI" else g.AZUL for c in imp.index]
ax.barh([f"{c} · {datos.DESCRIPCION[c]}" for c in imp.index], imp.values, color=colores,
        height=0.6)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Importancia en el Random Forest")
ax.set_title("El nivel de aceite explica casi todo")
g.nota(ax, "La alarma MOG_A es del indicador de nivel de aceite: el modelo lee su propio sensor")
ax.text(imp["OLI"] + 0.005, list(imp.index).index("OLI"), f"{imp['OLI']:.0%}", va="center",
        color=g.TEXTO, fontsize=9.5)
fig.savefig(IMG / "02-importancia.png")
plt.show()

# %% [markdown]
# Mientras la alarma está activa, el nivel de aceite (`OLI`) siempre está entre 38 % y 41 %. Es
# la variable más importante del modelo por mucho. Eso no es "predecir" una falla: es
# **leer el mismo sensor que la produce**, en el mismo instante.
#
# ## 5. Evaluación que imita el uso real
#
# En la práctica, el modelo se entrena con el pasado y se usa en días que nunca vio. Para imitarlo
# uso **validación cruzada por bloques de tiempo**: un día (o una semana) completo nunca está a la
# vez en entrenamiento y en prueba. Comparo también el modelo sin `OLI`, para ver si las demás
# variables (temperaturas, voltajes y corrientes) anticipan la alarma por sí solas.

# %%
dia = df.DeviceTimeStamp.dt.date.astype(str)
semana = df.DeviceTimeStamp.dt.to_period("W").astype(str)
X_sin_oli = X.drop(columns="OLI")
esquemas = [
    ("Aleatoria (como la tesis)", X, None),
    ("Por días completos", X, dia),
    ("Por semanas completas", X, semana),
    ("Por semanas, sin nivel de aceite", X_sin_oli, semana),
]
filas = []
for nombre_modelo in ["Random Forest", "XGBoost", "Regresión logística"]:
    for esquema, XX, grupos in esquemas:
        modelo = ev.modelos(incluir_svm=False)[nombre_modelo]
        res = (ev.evaluar_aleatorio(modelo, XX, y) if grupos is None
               else ev.evaluar_por_bloques(modelo, XX, y, grupos))
        filas.append({"Modelo": nombre_modelo, "Evaluación": esquema, **res})
resultados = pd.DataFrame(filas).set_index(["Modelo", "Evaluación"])
resultados[["Sensibilidad (recall)", "Precisión", "PR-AUC", "Accuracy"]].round(3)

# %%
rf_res = resultados.loc["Random Forest"].reindex([e[0] for e in esquemas])
fig, ax = plt.subplots(figsize=(9, 4.4))
pos = np.arange(len(rf_res))
ancho = 0.36
for i, (col, color, etiqueta) in enumerate([("Sensibilidad (recall)", g.AZUL, "Fallas detectadas (sensibilidad)"),
                                            ("Precisión", g.NARANJA, "Alertas que eran reales (precisión)")]):
    barras = ax.bar(pos + (i - 0.5) * (ancho + 0.03), rf_res[col], width=ancho, color=color,
                    label=etiqueta)
    for b, v in zip(barras, rf_res[col]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=9,
                color=g.TEXTO)
ax.set_xticks(pos, [e.replace(", ", ",\n") for e in rf_res.index])
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncols=2, bbox_to_anchor=(1, 1.02))
ax.set_title("Mismo modelo, otra forma de evaluarlo")
g.nota(ax, "Random Forest. Cuanto más se parece la evaluación al uso real, peor detecta la falla")
fig.savefig(IMG / "03-evaluacion.png")
plt.show()

# %% [markdown]
# ### Lectura de los resultados
#
# - Con partición aleatoria se reproduce el ~96 % de sensibilidad de la tesis.
# - Al evaluar por **semanas que el modelo no vio**, la detección cae a cerca del 80 %, y eso
#   todavía con la ayuda del nivel de aceite.
# - **Sin el nivel de aceite**, Random Forest y XGBoost detectan menos de un tercio de los
#   registros con alarma, y 6 de cada 10 de sus alertas son falsas. La regresión logística detecta
#   más (84 %) porque compensa el desbalance, pero 7 de cada 10 de sus alertas son falsas.
# - El **PR-AUC**, que resume la calidad sin depender del umbral, cae a cerca de **0,3 en los tres
#   modelos**, frente a 0,11 de un modelo al azar. Temperaturas, voltajes y corrientes tienen algo
#   de señal, pero muy lejos de algo que un equipo de mantenimiento pueda usar.
# - Incluso la evaluación por semanas es optimista: entrena y prueba con partes del **mismo y único
#   episodio**. Con una sola falla en los datos no es posible medir si el modelo detectaría la
#   próxima.
#
# ## 6. Conclusiones
#
# 1. **El 98,9 % de la tesis es real como cálculo, pero no como capacidad predictiva.** Nace de una
#    partición aleatoria sobre una serie de tiempo con un solo episodio de alarma.
# 2. **El modelo no predice la falla: la reconoce mientras ocurre**, a través del mismo sensor de
#    nivel de aceite que activa la alarma.
# 3. **El problema principal es de datos, no de algoritmo.** Cambiar de Random Forest a XGBoost o a
#    una red neuronal no lo resuelve.
#
# ## 7. Qué haría falta para un modelo útil
#
# - **Muchos transformadores y muchas fallas reales**, con fecha y causa registradas por
#   mantenimiento, no solo alarmas de un sensor.
# - **Predecir con anticipación**: la etiqueta debería ser "habrá una falla en los próximos N días",
#   usando solo información disponible antes de ese momento.
# - **Validar en el tiempo y entre equipos**: entrenar con unos transformadores o meses y probar
#   con otros, nunca mezclados.
# - **Medir lo que importa al negocio**: fallas detectadas con anticipación, alertas falsas por mes
#   y costo evitado frente a un mantenimiento preventivo por calendario.
# - Mientras tanto, con un solo equipo, lo honesto es un **sistema de monitoreo con reglas y
#   detección de anomalías** (por ejemplo, alertar cuando el nivel de aceite baja de un umbral o
#   cae más rápido de lo normal), no un clasificador supervisado.
