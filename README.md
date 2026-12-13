# Power-Predict 2.0: revisión crítica de un modelo de fallas en transformadores

Mi trabajo de grado predecía fallas en transformadores eléctricos con **98,9 % de accuracy**. Un año después lo revisé con más experiencia y encontré que ese número no se sostiene. Este repositorio reproduce el resultado original, muestra por qué está inflado y propone cómo hacerlo bien.

**[Ver el análisis completo (notebook)](notebooks/power_predict_v2.ipynb)**

![Diez meses de datos, una sola alarma](docs/img/01-linea-de-tiempo.png)

## Contexto

*Power Predict: Modelo de predicción para fallas en transformadores* fue el trabajo de grado de la Especialización en Analítica de Datos de la CUN (mayo de 2025), elaborado por **Edwin Fabián Osorio Cuestas, William Gerardo Paredes Nocua y Santiago Farid Fierro Betancur**. Lo dirigieron Diego Fernando Batero Manso y José León León.

El proyecto siguió la metodología ASUM-DM y entrenó tres modelos (Random Forest, SVM y XGBoost) sobre datos IoT de un transformador de distribución, para anticipar fallas y apoyar el mantenimiento preventivo. La **versión 2.0** de este repositorio es una revisión individual mía.

## Lo que encontré

**1. Hay una sola falla en los datos.** En diez meses de lecturas cada 15 minutos, la alarma `MOG_A` (indicador magnético de nivel de aceite) aparece en **un único episodio**, del 13 de julio al 10 de agosto de 2019. Los casi 2.000 registros "con falla" son la misma falla vista miles de veces.

**2. El examen tenía las respuestas a 15 minutos.** La partición aleatoria 80/20 dejó cada registro de prueba a una mediana de 15 minutos de uno de entrenamiento, con lecturas casi idénticas. El modelo no aprendía qué causa una falla: recordaba en qué semanas estuvo la alarma. Es un caso clásico de **fuga de información** (*data leakage*).

**3. El modelo lee el mismo sensor que dispara la alarma.** Mientras la alarma está activa, el nivel de aceite siempre está entre 38 % y 41 %. Es, por mucho, la variable más importante del modelo.

![Importancia de variables](docs/img/02-importancia.png)

**4. El accuracy engañaba.** Un modelo que diga siempre "no hay falla" ya acierta el 89,4 %.

**5. Las fechas repetidas duplicaban registros** al unir las tablas: 20.465 filas en lugar de 18.729.

## Qué pasa al evaluar como en la vida real

Para imitar el uso real, el modelo se evalúa con **días o semanas completas que nunca vio** al entrenar (validación cruzada por bloques de tiempo).

![Mismo modelo, otra forma de evaluarlo](docs/img/03-evaluacion.png)

| Random Forest | Fallas detectadas | Alertas reales | PR-AUC |
|---|--:|--:|--:|
| Partición aleatoria (como la tesis) | 96 % | 93 % | 0,98 |
| Por semanas completas | 83 % | 82 % | 0,83 |
| Por semanas, sin el nivel de aceite | 28 % | 40 % | 0,35 |

Sin el nivel de aceite, los tres modelos (Random Forest, XGBoost y regresión logística) quedan con un PR-AUC cercano a **0,3**, frente a **0,11** de un modelo al azar. Las temperaturas, voltajes y corrientes tienen algo de señal, pero muy lejos de algo útil para un equipo de mantenimiento. E incluso la evaluación por semanas es optimista, porque entrena y prueba con partes del mismo episodio.

## Conclusiones

- **El 98,9 % era correcto como cálculo, pero no como capacidad predictiva.**
- **El modelo no predice la falla: la reconoce mientras ocurre.**
- **El límite está en los datos, no en el algoritmo.** Con una sola falla no se puede medir si el modelo detectaría la siguiente, y cambiar de algoritmo no lo arregla.

## Cómo lo haría hoy

1. **Más equipos y más fallas reales**, registradas por mantenimiento con fecha y causa, no solo alarmas de un sensor.
2. **Predecir con anticipación:** la etiqueta sería "habrá una falla en los próximos N días", usando solo información disponible antes.
3. **Validar en el tiempo y entre equipos:** entrenar con unos transformadores o meses y probar con otros.
4. **Medir en términos del negocio:** fallas anticipadas, alertas falsas por mes y costo evitado frente al mantenimiento por calendario.
5. **Con un solo equipo,** empezar por monitoreo con reglas y detección de anomalías (por ejemplo, alertar si el nivel de aceite cae más rápido de lo normal) en lugar de un clasificador supervisado.

## Qué aprendí

Un resultado demasiado bueno es una pregunta, no una respuesta. Antes de confiar en una métrica hay que preguntarse cuántos eventos reales hay detrás, si los datos de prueba son independientes de los de entrenamiento y si el modelo está usando información que no tendría en el momento de predecir.

## Estructura

| Ruta | Contenido |
|---|---|
| `notebooks/power_predict_v2.ipynb` | Análisis completo, ejecutado de principio a fin |
| `notebooks/power_predict_v2.py` | El mismo notebook como script (formato jupytext) |
| `src/datos.py` | Carga y unión de los datos, original y corregida |
| `src/evaluacion.py` | Modelos, partición aleatoria y validación por bloques de tiempo |
| `src/graficas.py` | Estilo de las gráficas |
| `original/power_predict_tesis_2025.Rmd` | Código en R del trabajo de grado (2025) |

## Ejecutar

```bash
pip install -r requirements.txt
# Descarga los datos de Kaggle en data/ (ver data/LEEME.md)
jupyter notebook notebooks/power_predict_v2.ipynb
```

## Datos

[Distributed Transformer Monitoring](https://www.kaggle.com/search?q=distributed+transformer+monitoring) (Putchala, 2020), Kaggle. Los archivos no se incluyen en el repositorio: se descargan desde la fuente.

## Herramientas

Python · pandas · scikit-learn · XGBoost · matplotlib · R (versión original: caret, randomForest, e1071, xgboost)

---

**Edwin Osorio** · Administrador de empresas y especialista en analítica de datos · [LinkedIn](https://www.linkedin.com/in/edwin-osorio-672405288) · [GitHub](https://github.com/edwinosorio-git)
