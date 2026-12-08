"""AeroLife - Reporte final (NASA C-MAPSS FD001).

Estimación de la vida útil restante (RUL) de motores turbofán.

Flujo (cada etapa se imprime y se guarda en --out-dir):
  1. Carga y verificación de train_FD001, test_FD001 y RUL_FD001.
  2. Ingeniería de características CAUSAL (solo usa ciclos pasados de cada motor).
  3. Selección de hiperparámetros con validación cruzada AGRUPADA POR MOTOR (5 pliegues)
     usando únicamente los 100 motores de entrenamiento.
  4. Congelación de la mejor configuración por familia de modelos.
  5. Reajuste con los 100 motores y evaluación ÚNICA sobre el test oficial.

Uso:  python aerolife_final.py --data-dir datos --out-dir resultados
Semilla global: 42.  Requiere: numpy, pandas, matplotlib, scikit-learn >= 1.4, joblib.
"""
import argparse
import json
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

SEMILLA = 42
UMBRAL = 30                 # umbral académico de la clasificación auxiliar
CLIP = 125                  # tope de RUL (RUL lineal por tramos), se compara contra "sin tope"
VENTANA = 10                # ciclos de la ventana causal
N_PLIEGUES = 5
FRACCIONES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]   # puntos de corte en validación
COLS = (["motor", "ciclo"] + [f"ajuste_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)])

AZUL, NARANJA, GRIS, GRIS_CLARO, TEXTO = "#257de0", "#f47230", "#9c9c9c", "#e3e3e3", "#191919"


# ----------------------------------------------------------------------------- datos
def cargar(ruta):
    df = pd.read_csv(ruta, sep=r"\s+", header=None)
    if df.shape[1] != 26:
        raise ValueError(f"{ruta}: se esperaban 26 columnas y hay {df.shape[1]}")
    df.columns = COLS
    if df.isna().any().any():
        raise ValueError(f"{ruta}: hay valores faltantes")
    if df.duplicated(["motor", "ciclo"]).any():
        raise ValueError(f"{ruta}: hay ciclos duplicados por motor")
    return df.sort_values(["motor", "ciclo"]).reset_index(drop=True)


def etiquetar_train(df):
    df = df.copy()
    df["rul"] = df.groupby("motor")["ciclo"].transform("max") - df["ciclo"]
    df["riesgo"] = (df["rul"] <= UMBRAL).astype(int)
    return df


def sensores_informativos(train):
    """Sensores con más de 2 valores distintos EN ENTRENAMIENTO (descarta constantes)."""
    sens = [f"sensor_{i}" for i in range(1, 22)]
    return [s for s in sens if train[s].nunique() > 2]


def caracteristicas(df, sensores):
    """Características causales: valor actual, media móvil y cambio en VENTANA ciclos."""
    df = df.sort_values(["motor", "ciclo"]).copy()
    g = df.groupby("motor")
    nuevas = {}
    for s in sensores:
        nuevas[f"{s}_m{VENTANA}"] = g[s].transform(lambda x: x.rolling(VENTANA, min_periods=1).mean())
        nuevas[f"{s}_d{VENTANA}"] = df[s] - g[s].transform(
            lambda x: x.shift(VENTANA - 1).fillna(x.iloc[0]))
    return pd.concat([df, pd.DataFrame(nuevas, index=df.index)], axis=1)


def conjuntos(sensores):
    inst = ["ciclo"] + sensores
    vent = inst + [f"{s}_m{VENTANA}" for s in sensores] + [f"{s}_d{VENTANA}" for s in sensores]
    return {"instante": inst, "ventana": vent}


def cortes(df, fracciones=FRACCIONES):
    """Una fila por (motor, fracción): imita observar un motor a mitad de su vida."""
    filas = []
    for _, g in df.groupby("motor"):
        n = len(g)
        for f in fracciones:
            filas.append(g.iloc[[int(np.ceil(f * n)) - 1]])
    return pd.concat(filas, ignore_index=True)


# ----------------------------------------------------------------------------- métricas
def nasa_score(y, pred):
    d = np.asarray(pred, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(np.minimum(-d / 13, 100)) - 1,
                                 np.exp(np.minimum(d / 10, 100)) - 1)))


def metricas_reg(y, pred, mape=False):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    out = {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
           "MAE": float(mean_absolute_error(y, pred)),
           "R2": float(r2_score(y, pred)),
           "NASA": nasa_score(y, pred)}
    if mape:
        out["MAPE_%"] = float(np.mean(np.abs(y - pred) / np.maximum(y, 1)) * 100)
    return out


# ----------------------------------------------------------------------------- modelos
def construir(cfg, n_feat):
    fam = cfg["familia"]
    k = min(cfg.get("k", n_feat), n_feat)
    sel = SelectKBest(f_regression, k=k)
    if fam == "Media (base)":
        return DummyRegressor(strategy="mean")
    if fam == "Lineal":
        return make_pipeline(StandardScaler(), sel, LinearRegression())
    if fam == "Polinomial grado 2":
        return make_pipeline(StandardScaler(), sel, PolynomialFeatures(2, include_bias=False),
                             StandardScaler(), Ridge(alpha=cfg["alpha"]))
    if fam == "Splines":
        return make_pipeline(StandardScaler(), sel,
                             SplineTransformer(n_knots=cfg["nudos"], degree=3, extrapolation="linear"),
                             Ridge(alpha=cfg["alpha"]))
    if fam == "KNN":
        return make_pipeline(StandardScaler(), sel, KNeighborsRegressor(n_neighbors=cfg["vecinos"]))
    if fam == "SVR":
        return make_pipeline(StandardScaler(), sel, SVR(C=cfg["C"], epsilon=5.0, gamma="scale"))
    if fam == "Random Forest":
        return RandomForestRegressor(n_estimators=150, max_depth=cfg["prof"],
                                     min_samples_leaf=cfg["hoja"], max_features=0.5,
                                     random_state=SEMILLA, n_jobs=1)
    if fam == "Gradient Boosting":
        return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_depth=cfg["prof"],
                                             min_samples_leaf=50, l2_regularization=1.0,
                                             random_state=SEMILLA)
    raise ValueError(fam)


def rejillas():
    cfgs = [{"familia": "Media (base)", "feat": "instante", "clip": None}]
    base = list(product(["instante", "ventana"], [None, CLIP]))
    for f, c in base:
        for k in (6, 12, 99):
            cfgs.append(dict(familia="Lineal", feat=f, clip=c, k=k))
        for k, a in product((6, 10), (10, 100)):
            cfgs.append(dict(familia="Polinomial grado 2", feat=f, clip=c, k=k, alpha=a))
        for k, nu, a in product((6, 10), (3, 5, 7), (1, 10)):
            cfgs.append(dict(familia="Splines", feat=f, clip=c, k=k, nudos=nu, alpha=a))
        for k, v in product((6, 10), (10, 30)):
            cfgs.append(dict(familia="KNN", feat=f, clip=c, k=k, vecinos=v))
        for C in (10, 100):
            cfgs.append(dict(familia="SVR", feat=f, clip=c, k=10, C=C))
        for pr, h in product((8, None), (5, 20)):
            cfgs.append(dict(familia="Random Forest", feat=f, clip=c, prof=pr, hoja=h))
        for pr in (3, 6):
            cfgs.append(dict(familia="Gradient Boosting", feat=f, clip=c, prof=pr))
    return cfgs


def ajustar_predecir(cfg, tr, va, sets):
    cols = sets[cfg["feat"]]
    y = tr["rul"].clip(upper=cfg["clip"]) if cfg["clip"] else tr["rul"]
    if cfg["familia"] == "SVR":                 # submuestreo (1 de cada 4 filas) por costo de cómputo
        tr, y = tr.iloc[::4], y.iloc[::4]
    m = construir(cfg, len(cols))
    m.fit(tr[cols].values, y.values)
    return m, m.predict(va[cols].values)


def pliegues(motores):
    rng = np.random.RandomState(SEMILLA)
    perm = rng.permutation(motores)
    return [np.sort(p) for p in np.array_split(perm, N_PLIEGUES)]


def tarea_cv(i, cfg, j, ids_val, train, sets):
    va_mask = train["motor"].isin(ids_val)
    tr = train[~va_mask]
    va = cortes(train[va_mask])
    _, pred = ajustar_predecir(cfg, tr, va, sets)
    return i, j, va["motor"].values, va["ciclo"].values, va["rul"].values, pred


def clave(cfg):
    return {k: v for k, v in cfg.items() if v is not None}


# ----------------------------------------------------------------------------- figuras
def estilo():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRIS, "axes.labelcolor": TEXTO, "text.color": TEXTO,
                         "xtick.color": TEXTO, "ytick.color": TEXTO, "axes.grid": True,
                         "grid.color": GRIS_CLARO, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def guardar(fig, ruta):
    fig.savefig(ruta)
    plt.close(fig)


# ----------------------------------------------------------------------------- principal
def main(data_dir, out_dir):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    estilo()

    # 1. Datos ---------------------------------------------------------------------------
    train_raw = cargar(Path(data_dir) / "train_FD001.txt")
    test_raw = cargar(Path(data_dir) / "test_FD001.txt")
    rul_test = pd.read_csv(Path(data_dir) / "RUL_FD001.txt", header=None)[0].values
    assert len(rul_test) == test_raw["motor"].nunique() == 100
    train = etiquetar_train(train_raw)
    sensores = sensores_informativos(train)
    train = caracteristicas(train, sensores)
    test = caracteristicas(test_raw, sensores)
    sets = conjuntos(sensores)
    resumen_datos = {
        "filas_train": len(train_raw), "motores_train": int(train.motor.nunique()),
        "filas_test": len(test_raw), "motores_test": int(test.motor.nunique()),
        "sensores_usados": sensores,
        "sensores_descartados": [f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" not in sensores],
        "ciclos_por_motor_train": train.groupby("motor").size().describe().round(1).to_dict(),
        "ciclos_por_motor_test": test.groupby("motor").size().describe().round(1).to_dict(),
        "RUL_test": pd.Series(rul_test).describe().round(1).to_dict(),
        "test_con_riesgo_30": int((rul_test <= UMBRAL).sum()),
    }
    (out / "resumen_datos.json").write_text(json.dumps(resumen_datos, indent=2, ensure_ascii=False))
    print("DATOS:", json.dumps(resumen_datos, ensure_ascii=False))

    # EDA: figuras 01-03 -----------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ciclos = train_raw.groupby("motor")["ciclo"].max()
    ax[0].hist(ciclos, bins=20, color=AZUL, edgecolor="white")
    ax[0].set(xlabel="Ciclos hasta la falla (por motor)", ylabel="Motores", title="Vida total de los motores de entrenamiento")
    ax[1].hist(train["rul"], bins=40, color=AZUL, edgecolor="white")
    ax[1].axvline(CLIP, color=NARANJA, lw=2)
    ax[1].text(CLIP + 3, ax[1].get_ylim()[1] * 0.9, f"tope = {CLIP}", color=TEXTO)
    ax[1].set(xlabel="RUL (ciclos)", ylabel="Observaciones", title="Distribución de la RUL (todas las filas)")
    fig.tight_layout()
    guardar(fig, out / "01_distribucion_rul.png")

    mostrar = [s for s in ["sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"] if s in sensores]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for ax, s in zip(axs.ravel(), mostrar):
        for mid in (1, 2, 3, 4, 5):
            d = train[train.motor == mid]
            ax.plot(d["rul"], d[s], color=AZUL if mid == 1 else GRIS, lw=1.3 if mid == 1 else 0.8,
                    alpha=1 if mid == 1 else 0.7)
        ax.set_title(s)
    for ax in axs[-1]:
        ax.set_xlabel("RUL (ciclos)")
    axs[0, 0].invert_xaxis()
    fig.suptitle("Sensores vs. RUL en 5 motores (azul: motor 1)", y=1.0)
    fig.tight_layout()
    guardar(fig, out / "02_sensores_vs_rul.png")

    corr = train[sensores].corrwith(train["rul"]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(corr.index, corr.values, color=[AZUL if v < 0 else NARANJA for v in corr.values])
    ax.set(xlabel="Correlación de Pearson con la RUL", title="Correlación sensor-RUL (solo entrenamiento)")
    ax.grid(axis="y", visible=False)
    guardar(fig, out / "03_correlacion_sensores.png")
    corr.rename("corr_RUL").to_csv(out / "correlacion_sensores.csv")

    # 2-3. Validación cruzada agrupada por motor ----------------------------------------
    motores = np.sort(train["motor"].unique())
    folds = pliegues(motores)
    cfgs = rejillas()
    print(f"\nCV: {len(cfgs)} configuraciones x {N_PLIEGUES} pliegues = {len(cfgs) * N_PLIEGUES} ajustes")
    tareas = [(i, c, j, folds[j]) for i, c in enumerate(cfgs) for j in range(N_PLIEGUES)]
    res = Parallel(n_jobs=2, verbose=0)(
        delayed(tarea_cv)(i, c, j, ids, train, sets) for i, c, j, ids in tareas)
    por_cfg = {}
    for i, j, mot, cic, y, p in res:
        por_cfg.setdefault(i, {})[j] = (mot, cic, y, p)
    filas = []
    for i, c in enumerate(cfgs):
        y = np.concatenate([por_cfg[i][j][2] for j in range(N_PLIEGUES)])
        p = np.concatenate([por_cfg[i][j][3] for j in range(N_PLIEGUES)])
        rm_f = [np.sqrt(mean_squared_error(por_cfg[i][j][2], por_cfg[i][j][3])) for j in range(N_PLIEGUES)]
        m = metricas_reg(y, p)
        filas.append({**clave(c), "CV_RMSE": m["RMSE"], "CV_MAE": m["MAE"], "CV_R2": m["R2"],
                      "CV_NASA": m["NASA"], "CV_RMSE_media_pliegues": float(np.mean(rm_f)),
                      "CV_RMSE_sd_pliegues": float(np.std(rm_f, ddof=1)), "idx": i})
    cv = pd.DataFrame(filas)
    cv.to_csv(out / "cv_resultados_completos.csv", index=False)
    mejores_idx = cv.loc[cv.groupby("familia")["CV_RMSE"].idxmin(), "idx"].tolist()
    mejores = cv[cv["idx"].isin(mejores_idx)].sort_values("CV_RMSE").reset_index(drop=True)
    mejores.to_csv(out / "cv_mejores_por_familia.csv", index=False)
    print("\nMEJOR CONFIGURACIÓN POR FAMILIA (CV, 5 pliegues por motor):\n",
          mejores[["familia", "feat", "clip", "CV_RMSE", "CV_MAE", "CV_R2", "CV_NASA",
                   "CV_RMSE_sd_pliegues"]].to_string(index=False))
    # efecto de las decisiones de ingeniería (promedio de la mejor config de cada familia por opción)
    efecto = cv[cv.familia != "Media (base)"].copy()
    efecto["clip"] = efecto["clip"].fillna(0)
    efecto = (efecto.groupby(["familia", "feat", "clip"])["CV_RMSE"].min().unstack(["feat", "clip"]))
    efecto.to_csv(out / "cv_efecto_ventana_y_tope.csv")
    print("\nEFECTO ventana/tope (mejor CV_RMSE por familia):\n", efecto.round(2).to_string())

    # Congelar configuraciones --------------------------------------------------------------
    cfg_final = {cfgs[i]["familia"]: cfgs[i] for i in mejores_idx}
    (out / "configuraciones_congeladas.json").write_text(
        json.dumps({k: clave(v) for k, v in cfg_final.items()}, indent=2, ensure_ascii=False))

    # Figura 04: comparación CV
    ord_ = mejores.sort_values("CV_RMSE", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(ord_["familia"], ord_["CV_RMSE"], xerr=ord_["CV_RMSE_sd_pliegues"],
            color=[NARANJA if f == mejores.iloc[0]["familia"] else AZUL for f in ord_["familia"]],
            error_kw={"ecolor": GRIS, "lw": 1})
    ax.set(xlabel="RMSE en validación cruzada (ciclos; barras = ±1 DE entre pliegues)",
           title="Selección de modelo con CV agrupada por motor")
    ax.grid(axis="y", visible=False)
    guardar(fig, out / "04_comparacion_cv.png")

    # 4-5. Reajuste y evaluación ÚNICA en test ------------------------------------------------
    print("\n=== EVALUACIÓN ÚNICA EN TEST (configuraciones congeladas) ===")
    test_last = test.groupby("motor").tail(1).sort_values("motor").reset_index(drop=True)
    test_last["rul"] = rul_test
    test_last["riesgo"] = (test_last["rul"] <= UMBRAL).astype(int)
    train_cortes = cortes(train)
    filas_test, preds_test, modelos = [], {}, {}
    for fam, cfg in cfg_final.items():
        mdl, p_test = ajustar_predecir(cfg, train, test_last, sets)
        _, p_train = ajustar_predecir(cfg, train, train_cortes, sets)
        mt = metricas_reg(test_last["rul"], p_test, mape=True)
        mtr = metricas_reg(train_cortes["rul"], p_train)
        cv_row = mejores[mejores.familia == fam].iloc[0]
        filas_test.append({"familia": fam, "feat": cfg["feat"], "clip": cfg["clip"] or 0,
                           "RMSE_train": mtr["RMSE"], "RMSE_CV": cv_row["CV_RMSE"],
                           "RMSE_test": mt["RMSE"], "MAE_test": mt["MAE"], "R2_test": mt["R2"],
                           "MAPE_test_%": mt["MAPE_%"], "NASA_test": mt["NASA"]})
        preds_test[fam] = p_test
        modelos[fam] = mdl
    tabla_test = pd.DataFrame(filas_test).sort_values("RMSE_test").reset_index(drop=True)
    tabla_test.to_csv(out / "test_metricas_regresion.csv", index=False)
    print(tabla_test.round(3).to_string(index=False))
    pd.concat([test_last[["motor", "ciclo", "rul", "riesgo"]],
               pd.DataFrame(preds_test)], axis=1).to_csv(out / "test_predicciones.csv", index=False)

    mejor_fam = mejores.iloc[0]["familia"]       # elegido por CV, NO por test
    p_best = preds_test[mejor_fam]
    print(f"\nModelo elegido por CV: {mejor_fam}")

    # Subgrupos por RUL real (modelo elegido por CV)
    bins = [(0, 30), (31, 60), (61, 100), (101, 200)]
    sub = []
    for lo, hi in bins:
        m = (test_last["rul"] >= lo) & (test_last["rul"] <= hi)
        err = p_best[m] - test_last["rul"][m]
        sub.append({"rango_RUL": f"{lo}-{hi}", "n": int(m.sum()), "RMSE": float(np.sqrt(np.mean(err ** 2))),
                    "MAE": float(np.mean(np.abs(err))), "sesgo_medio": float(np.mean(err)),
                    "sobreestima_%": float(np.mean(err > 0) * 100)})
    sub = pd.DataFrame(sub)
    sub.to_csv(out / "test_error_por_subgrupo.csv", index=False)
    print("\nERROR POR SUBGRUPO DE RUL (", mejor_fam, "):\n", sub.round(2).to_string(index=False))

    # Figura 05: real vs predicho / 06: residuos / 07: subgrupos
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(test_last["rul"], p_best, s=26, color=AZUL, edgecolor="white", linewidth=0.6)
    lim = max(test_last["rul"].max(), p_best.max()) + 5
    ax[0].plot([0, lim], [0, lim], "--", color=GRIS, lw=1.2)
    ax[0].set(xlabel="RUL real (ciclos)", ylabel="RUL estimada (ciclos)", xlim=(0, lim), ylim=(0, lim),
              title=f"Test: real vs. estimada ({mejor_fam})")
    resid = p_best - test_last["rul"].values
    ax[1].scatter(p_best, resid, s=26, color=AZUL, edgecolor="white", linewidth=0.6)
    ax[1].axhline(0, color=GRIS, lw=1.2, ls="--")
    ax[1].set(xlabel="RUL estimada (ciclos)", ylabel="Residuo = estimada − real",
              title="Residuos (arriba de 0: sobreestima)")
    fig.tight_layout()
    guardar(fig, out / "05_test_real_vs_estimada_y_residuos.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(sub["rango_RUL"], sub["MAE"], color=AZUL, width=0.6)
    for x, (m, n) in enumerate(zip(sub["MAE"], sub["n"])):
        ax.text(x, m + 0.4, f"{m:.1f}  (n={n})", ha="center", color=TEXTO)
    ax.set(xlabel="RUL real (ciclos)", ylabel="MAE (ciclos)", title=f"Error en test por etapa de vida ({mejor_fam})")
    ax.grid(axis="x", visible=False)
    guardar(fig, out / "06_test_error_por_subgrupo.png")

    # Figura 07: trayectoria de la estimación en 4 motores de test
    cols_best = sets[cfg_final[mejor_fam]["feat"]]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    elegidos = test_last.sort_values("ciclo", ascending=False)["motor"].iloc[[0, 20, 50, 90]].tolist()
    for ax, mid in zip(axs, elegidos):
        d = test[test.motor == mid]
        real = d["ciclo"].max() - d["ciclo"] + rul_test[mid - 1]
        ax.plot(d["ciclo"], real, color=GRIS, lw=1.5, label="RUL real")
        ax.plot(d["ciclo"], modelos[mejor_fam].predict(d[cols_best].values), color=AZUL, lw=1.3, label="Estimada")
        ax.set(title=f"Motor {mid}", xlabel="Ciclo")
    axs[0].set_ylabel("RUL (ciclos)")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    guardar(fig, out / "07_test_trayectorias_estimadas.png")

    # Importancia de variables: permutación en un pliegue de CV (NO en test)
    cfgb = cfg_final[mejor_fam]
    ids = folds[0]
    mask = train["motor"].isin(ids)
    va0 = cortes(train[mask])
    mdl0, _ = ajustar_predecir(cfgb, train[~mask], va0, sets)
    colsb = sets[cfgb["feat"]]
    yv = va0["rul"].values
    imp = permutation_importance(mdl0, va0[colsb].values, yv, n_repeats=30, random_state=SEMILLA,
                                 scoring="neg_root_mean_squared_error")
    imp_df = pd.DataFrame({"variable": colsb, "aumento_RMSE": imp.importances_mean,
                           "sd": imp.importances_std}).sort_values("aumento_RMSE", ascending=False)
    imp_df.to_csv(out / "importancia_permutacion_cv.csv", index=False)
    top = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(top["variable"], top["aumento_RMSE"], xerr=top["sd"], color=AZUL, error_kw={"ecolor": GRIS})
    ax.set(xlabel="Aumento del RMSE al permutar la variable (ciclos)",
           title=f"Importancia por permutación ({mejor_fam}, pliegue 1 de CV)")
    ax.grid(axis="y", visible=False)
    guardar(fig, out / "08_importancia_variables.png")
    print("\nTOP 8 VARIABLES (permutación):\n", imp_df.head(8).round(3).to_string(index=False))

    # 6. Clasificación auxiliar (riesgo = RUL <= 30) --------------------------------------------
    print("\n=== CLASIFICACIÓN AUXILIAR ===")
    cls_cfgs = [dict(feat=f, C=C) for f in ("instante", "ventana") for C in (0.1, 1, 10)]
    cls_cv = []
    for cc in cls_cfgs:
        ys, ps = [], []
        for j in range(N_PLIEGUES):
            m = train["motor"].isin(folds[j])
            va = cortes(train[m])
            cols = sets[cc["feat"]]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=cc["C"], class_weight="balanced",
                                                                     max_iter=2000, random_state=SEMILLA))
            clf.fit(train.loc[~m, cols].values, train.loc[~m, "riesgo"].values)
            ps.append(clf.predict_proba(va[cols].values)[:, 1])
            ys.append(va["riesgo"].values)
        y, p = np.concatenate(ys), np.concatenate(ps)
        cls_cv.append({**cc, "CV_PR_AUC": average_precision_score(y, p), "CV_ROC_AUC": roc_auc_score(y, p),
                       "CV_F1": f1_score(y, p >= 0.5)})
    cls_cv = pd.DataFrame(cls_cv).sort_values("CV_PR_AUC", ascending=False)
    cls_cv.to_csv(out / "cv_clasificacion.csv", index=False)
    print(cls_cv.round(3).to_string(index=False))
    mejor_cls = cls_cv.iloc[0]
    cols = sets[mejor_cls["feat"]]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=mejor_cls["C"], class_weight="balanced",
                                                             max_iter=2000, random_state=SEMILLA))
    clf.fit(train[cols].values, train["riesgo"].values)
    prob = clf.predict_proba(test_last[cols].values)[:, 1]
    yt = test_last["riesgo"].values
    dummy = DummyClassifier(strategy="most_frequent").fit(train[cols].values, train["riesgo"].values)
    candidatos = {
        "Clase mayoritaria (base)": (dummy.predict(test_last[cols].values), np.zeros(len(yt))),
        f"Regresión logística (C={mejor_cls['C']}, {mejor_cls['feat']})": (prob >= 0.5, prob),
        f"Regla: RUL estimada ≤ {UMBRAL} ({mejor_fam})": (p_best <= UMBRAL, -p_best),
    }
    filas_c = []
    for nombre, (pred, score) in candidatos.items():
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        filas_c.append({"modelo": nombre, "precision": precision_score(yt, pred, zero_division=0),
                        "recall": recall_score(yt, pred), "F1": f1_score(yt, pred, zero_division=0),
                        "acc_balanceada": balanced_accuracy_score(yt, pred),
                        "ROC_AUC": roc_auc_score(yt, score) if len(set(score)) > 1 else 0.5,
                        "PR_AUC": average_precision_score(yt, score) if len(set(score)) > 1 else yt.mean(),
                        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
    tabla_c = pd.DataFrame(filas_c)
    tabla_c.to_csv(out / "test_metricas_clasificacion.csv", index=False)
    print(tabla_c.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for (nombre, (pred, score)), color in zip(list(candidatos.items())[1:], (AZUL, NARANJA)):
        fpr, tpr, _ = roc_curve(yt, score)
        pr, rc, _ = precision_recall_curve(yt, score)
        etiqueta = nombre.split(" (")[0]
        ax[0].plot(fpr, tpr, color=color, lw=1.8, label=etiqueta)
        ax[1].plot(rc, pr, color=color, lw=1.8, label=etiqueta)
    ax[0].plot([0, 1], [0, 1], "--", color=GRIS, lw=1)
    ax[0].set(xlabel="Tasa de falsos positivos", ylabel="Sensibilidad", title="Curva ROC (test)")
    ax[1].axhline(yt.mean(), color=GRIS, ls="--", lw=1)
    ax[1].set(xlabel="Sensibilidad (recall)", ylabel="Precisión", title="Curva Precisión-Sensibilidad (test)", ylim=(0, 1.02))
    ax[0].legend(frameon=False, loc="lower right")
    cm = confusion_matrix(yt, prob >= 0.5, labels=[0, 1])
    ax[2].imshow(cm, cmap="Blues")
    for (a, b), v in np.ndenumerate(cm):
        ax[2].text(b, a, str(v), ha="center", va="center", fontsize=14,
                   color="white" if v > cm.max() / 2 else TEXTO)
    ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Sin riesgo", "Riesgo"],
              yticklabels=["Sin riesgo", "Riesgo"], xlabel="Predicho", ylabel="Real",
              title="Matriz de confusión (logística)")
    ax[2].grid(False)
    fig.tight_layout()
    guardar(fig, out / "09_clasificacion_test.png")

    print(f"\nListo en {time.time() - t0:.0f} s. Archivos en {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="datos")
    ap.add_argument("--out-dir", default="resultados")
    a = ap.parse_args()
    main(a.data_dir, a.out_dir)
