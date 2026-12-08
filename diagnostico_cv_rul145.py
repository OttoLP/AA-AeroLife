"""Diagnostico complementario: por que el RMSE de CV (27.0) es mayor que el de test (18.25).
Recalcula la CV del mejor modelo (Gradient Boosting) y separa los puntos con RUL real > 145
(rango que no existe en el test oficial, cuya RUL maxima es 145).
Uso: python diagnostico_cv_rul145.py   (desde esta carpeta; requiere datos/ y aerolife_final.py)"""
import json
import numpy as np
import pandas as pd
import aerolife_final as A

tr = A.etiquetar_train(A.cargar("datos/train_FD001.txt"))
sens = A.sensores_informativos(tr)
tr = A.caracteristicas(tr, sens)
sets = A.conjuntos(sens)
cfg = dict(familia="Gradient Boosting", feat="ventana", clip=125, prof=3)
folds = A.pliegues(np.sort(tr.motor.unique()))
d = pd.concat([pd.DataFrame({"y": r[4], "p": r[5]})
               for r in (A.tarea_cv(0, cfg, j, folds[j], tr, sets) for j in range(A.N_PLIEGUES))],
              ignore_index=True)
e = d.p - d.y
m = d.y <= 145
out = {"n_total": int(len(d)), "RMSE_total": float(np.sqrt((e ** 2).mean())),
       "n_RUL_hasta_145": int(m.sum()), "RMSE_RUL_hasta_145": float(np.sqrt((e[m] ** 2).mean())),
       "n_RUL_mayor_145": int((~m).sum()), "RMSE_RUL_mayor_145": float(np.sqrt((e[~m] ** 2).mean())),
       "RUL_max_CV": int(d.y.max())}
json.dump(out, open("resultados/cv_diagnostico_rul145.json", "w"), indent=2)
print(out)
