# AeroLife: estimación de la vida útil restante (RUL) de motores turbofán

Proyecto final de **Aprendizaje Automático** (UASLP, Facultad de Ingeniería, Área de Ciencias de la Computación).
Autor: Alberto Otoniel López Romero. Profesor: Erick Gómez Martínez.

Predice cuántos ciclos le faltan a un motor para fallar a partir de sus sensores, con datos simulados de
**NASA C-MAPSS, subconjunto FD001**. Compara una línea base y 7 modelos de regresión, y agrega una
clasificación auxiliar de riesgo (RUL ≤ 30 ciclos).

## Resultado principal (test oficial, 100 motores, evaluado una sola vez)

| Modelo | RMSE (ciclos) | MAE | R² |
|---|---|---|---|
| **Gradient Boosting** (elegido en validación) | **18.25** | 13.08 | 0.81 |
| Random Forest | 19.25 | 14.26 | 0.79 |
| Splines | 20.70 | 15.65 | 0.75 |
| KNN | 21.20 | 15.94 | 0.74 |
| Polinomial grado 2 | 22.08 | 17.78 | 0.72 |
| SVR | 22.09 | 16.47 | 0.72 |
| Lineal | 22.12 | 17.18 | 0.72 |
| Media (línea base) | 52.62 | 40.88 | −0.60 |

## Contenido

```
aerolife-rul/
├── README.md                    Este archivo
├── requirements.txt             Dependencias
├── aerolife_final.py            Experimento completo (un solo script)
├── diagnostico_cv_rul145.py     Diagnóstico: por qué el RMSE de validación > RMSE de test
├── AeroLife_Final.ipynb         Cuaderno para Google Colab / Jupyter
├── datos/                       train_FD001.txt, test_FD001.txt, RUL_FD001.txt (NASA)
└── resultados/                  Tablas CSV, predicciones, 9 gráficas y log de la ejecución
```

## Cómo reproducirlo

**Opción A: Google Colab (sin instalar nada)**
1. Abre `AeroLife_Final.ipynb` en Colab (Archivo → Abrir cuaderno → GitHub).
2. En la primera celda de código, cambia `REPO_URL` por la URL de este repositorio.
3. Ejecución → Ejecutar todo. Con `RE_EJECUTAR = False` (por defecto) solo muestra los resultados guardados; con `True` repite el experimento (~12 min).

**Opción B: local**
```bash
pip install -r requirements.txt
python aerolife_final.py --data-dir datos --out-dir resultados
```
Opcional: `python diagnostico_cv_rul145.py`.
Probado con Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2.

## Cómo se evitó la fuga de datos

- Validación **agrupada por motor** (5 pliegues, semilla 42): un motor nunca está en ajuste y validación a la vez.
- Las características con ventana son **causales**: solo usan ciclos pasados del propio motor.
- Escalamiento y selección de variables ocurren **dentro de cada pipeline**, solo con datos de entrenamiento.
- La longitud total de la trayectoria solo se usa para etiquetar, nunca como entrada.
- El **test oficial se evalúa una sola vez**, después de congelar las configuraciones (`resultados/configuraciones_congeladas.json`).

## Dónde está cada cosa que pide la rúbrica

| Criterio | Dónde |
|---|---|
| Datos y preprocesamiento (EDA, limpieza, fuga) | `resultados/01–03_*.png`, `resumen_datos.json`, funciones `cargar`, `caracteristicas` en `aerolife_final.py` |
| Metodología (partición, baseline, hiperparámetros) | `cv_resultados_completos.csv` (125 configuraciones), `cv_mejores_por_familia.csv` |
| Resultados en test y análisis | `test_metricas_regresion.csv`, `test_error_por_subgrupo.csv`, gráficas `04–09` |
| Importancia de variables | `importancia_permutacion_cv.csv`, `08_importancia_variables.png` |
| Clasificación auxiliar | `test_metricas_clasificacion.csv`, `09_clasificacion_test.png` |
| Reproducibilidad | semilla 42, `requirements.txt`, este README, el cuaderno |

## Datos y referencias

- NASA. (s. f.). *CMAPSS jet engine simulated data* [Conjunto de datos]. https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *2008 International Conference on Prognostics and Health Management*. https://doi.org/10.1109/PHM.2008.4711414

Los datos son simulados y se incluyen en `datos/` solo con fines académicos. Los resultados no sirven para decisiones de mantenimiento reales.
