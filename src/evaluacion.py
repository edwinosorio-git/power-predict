"""Modelos y esquemas de evaluación usados en el análisis."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEMILLA = 123


def modelos(incluir_svm=True):
    """Los tres modelos de la tesis (con escalado 0-1, como en el código original)
    y una regresión logística como referencia simple."""
    m = {
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=SEMILLA, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEMILLA, n_jobs=2),
        "Regresión logística": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    if incluir_svm:
        m["SVM"] = make_pipeline(MinMaxScaler(), SVC(kernel="rbf", probability=True,
                                                     random_state=SEMILLA))
    return m


def metricas(y, pred, prob):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Sensibilidad (recall)": recall_score(y, pred, zero_division=0),
        "Especificidad": recall_score(1 - np.asarray(y), 1 - np.asarray(pred), zero_division=0),
        "Precisión": precision_score(y, pred, zero_division=0),
        "Accuracy balanceada": balanced_accuracy_score(y, pred),
        "PR-AUC": average_precision_score(y, prob),
        "ROC-AUC": roc_auc_score(y, prob),
    }


def evaluar_aleatorio(modelo, X, y, test_size=0.2):
    """Partición aleatoria 80/20, como en la tesis."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=SEMILLA,
                                          stratify=y)
    modelo.fit(Xtr, ytr)
    prob = modelo.predict_proba(Xte)[:, 1]
    return metricas(yte, (prob >= 0.5).astype(int), prob)


def evaluar_por_bloques(modelo, X, y, grupos, n_splits=5):
    """Validación cruzada por bloques de tiempo: un día o una semana completa
    nunca está a la vez en entrenamiento y en prueba."""
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, grupos):
        modelo.fit(X.iloc[tr], y.iloc[tr])
        prob[te] = modelo.predict_proba(X.iloc[te])[:, 1]
    return metricas(y, (prob >= 0.5).astype(int), prob)


def minutos_al_vecino(ts_entrenamiento, ts_prueba):
    """Para cada registro de prueba, minutos al registro de entrenamiento más cercano."""
    tr = np.sort(pd.to_datetime(ts_entrenamiento).values)
    te = pd.to_datetime(ts_prueba).values
    i = np.searchsorted(tr, te).clip(1, len(tr) - 1)
    gap = np.minimum(np.abs(te - tr[i - 1]), np.abs(tr[i] - te))
    return gap.astype("timedelta64[m]").astype(int)
