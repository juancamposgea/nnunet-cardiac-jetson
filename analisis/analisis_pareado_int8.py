# %% Analisis pareado de la degradacion INT8 (Colab, a partir de los CSV de calcular_metricas_y_fe.py)
#
# Responde con datos a las preguntas de la revision:
#   1) Cuanto y DONDE pierde calidad INT8 frente a FP32/FP16 (por clase, frame a frame, con
#      intervalo de confianza y contraste pareado), y que parte es "retencion relativa".
#   2) Por que INT8 sobreestima la FE: hay un error sistematico de volumen en telediastole /
#      telesistole, o es un efecto del ruido al coger maximo y minimo sobre TODOS los instantes?
#   3) Genera las cifras que faltan para la tabla estilo "Tabla 5" (AVD del VI) y las de la
#      tabla estilo "Tabla 7" (deltas de DSC).
#
# Entrada (generada por calcular_metricas_y_fe.py y subida a Drive):
#   metricas_calidad_{fp32,fp16,int8}.csv    (paciente, frame, dice_VI, dice_MYO, dice_VD,
#                                             vol_VI_IA_ml, vol_VI_medico_ml)
#   fraccion_eyeccion_{fp32,fp16,int8}.csv   (paciente, FE_medico_%, FE_IA_%, error_absoluto)
# Salida: tablas por pantalla, 4 CSV y una figura PNG en la misma carpeta.
#
# Uso en Colab:   %run analisis_pareado_int8.py        (o  python analisis_pareado_int8.py <carpeta_csv>)
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

try:
    from IPython.display import display
except ImportError:          # fuera de notebook
    display = print

DIR_CSV = "/content/drive/MyDrive/TFG_CORAZON/cosas_que_subo"
if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
    DIR_CSV = sys.argv[1]

PRECISIONES = ["fp32", "fp16", "int8"]
ETIQ = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8"}
CLASES = {"dice_VI": "VI", "dice_MYO": "MYO", "dice_VD": "VD"}
SEMILLA = 42
N_BOOT = 5000
UMBRAL_PEOR_LEVE, UMBRAL_PEOR_FUERTE = 0.01, 0.05

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def leer(prefijo, p):
    ruta = os.path.join(DIR_CSV, f"{prefijo}_{p}.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encuentra {ruta}. Ajusta DIR_CSV al sitio donde subiste los CSV.")
    return pd.read_csv(ruta)


cal = {p: leer("metricas_calidad", p) for p in PRECISIONES}
fe = {p: leer("fraccion_eyeccion", p) for p in PRECISIONES}
for p in PRECISIONES:
    fe[p]["FE_medico_%"] = pd.to_numeric(fe[p]["FE_medico_%"], errors="coerce")

# ---------------------------------------------------------------------------
# Tabla ancha por (paciente, frame), solo frames presentes en las 3 precisiones
# ---------------------------------------------------------------------------
claves = ["paciente", "frame"]
cols_val = list(CLASES) + ["dice_medio", "vol_VI_IA_ml", "vol_VI_medico_ml"]
tablas = {}
for p in PRECISIONES:
    d = cal[p].copy()
    d["dice_medio"] = d[list(CLASES)].mean(axis=1)
    tablas[p] = d.set_index(claves)[cols_val]
ancho = pd.concat(tablas, axis=1, join="inner")
n_frames, n_pac = len(ancho), ancho.index.get_level_values(0).nunique()
print(f"{n_frames} frames anotados de {n_pac} pacientes en las 3 precisiones (CSV en {DIR_CSV})")

# ---------------------------------------------------------------------------
# 1) Dice por clase: nivel, perdida absoluta/relativa y retencion INT8/FP16
# ---------------------------------------------------------------------------
filas = []
for col, nombre in {"dice_medio": "Medio (VI/MYO/VD)", **CLASES}.items():
    f = {"clase": nombre}
    for p in PRECISIONES:
        f[ETIQ[p]] = ancho[(p, col)].mean()
    f["Delta FP32->INT8"] = f["INT8"] - f["FP32"]
    f["Delta rel. (%)"] = 100 * (f["INT8"] - f["FP32"]) / f["FP32"]
    f["Retencion INT8/FP16 (%)"] = 100 * f["INT8"] / f["FP16"]
    filas.append(f)
t_clases = pd.DataFrame(filas).round(4)
print("\n=== 1) DICE POR CLASE (media de los frames anotados) ===")
display(t_clases)


# ---------------------------------------------------------------------------
# 2) Contraste pareado frame a frame (IC95 por bootstrap sobre PACIENTES)
# ---------------------------------------------------------------------------
def pareado(a, b, col):
    d = (ancho[(b, col)] - ancho[(a, col)]).dropna()
    por_pac = d.groupby(level=0).mean().values            # 2 frames/paciente estan correlacionados
    rng = np.random.default_rng(SEMILLA)
    medias = rng.choice(por_pac, size=(N_BOOT, len(por_pac)), replace=True).mean(axis=1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    try:
        p_w = stats.wilcoxon(d.values).pvalue
    except ValueError:                                     # todas las diferencias son 0
        p_w = np.nan
    return {
        "comparacion": f"{ETIQ[a]}->{ETIQ[b]}", "metrica": col.replace("dice_", ""), "n_frames": len(d),
        "delta_medio": d.mean(), "IC95_inf": lo, "IC95_sup": hi, "delta_mediana": d.median(),
        f"% frames peor >{UMBRAL_PEOR_LEVE}": 100 * (d < -UMBRAL_PEOR_LEVE).mean(),
        f"% frames peor >{UMBRAL_PEOR_FUERTE}": 100 * (d < -UMBRAL_PEOR_FUERTE).mean(),
        "peor_caso": d.min(), "p_wilcoxon": p_w,
    }


filas = [pareado(a, b, c) for a, b in [("fp32", "fp16"), ("fp16", "int8"), ("fp32", "int8")]
         for c in ["dice_medio", *CLASES]]
t_par = pd.DataFrame(filas)
for c in t_par.columns[4:]:
    t_par[c] = t_par[c].astype(float).round(4)
print("\n=== 2) CONTRASTE PAREADO (delta = segunda precision - primera) ===")
display(t_par)

# ---------------------------------------------------------------------------
# 3) Volumen del VI en telediastole (ED) y telesistole (ES) frente al medico
# ---------------------------------------------------------------------------
med = cal["fp32"][["paciente", "frame", "vol_VI_medico_ml"]].copy().reset_index(drop=True)
med["fase"] = ""
for pac, g in med.groupby("paciente"):
    if len(g) >= 2:
        med.loc[g["vol_VI_medico_ml"].idxmax(), "fase"] = "ED"
        med.loc[g["vol_VI_medico_ml"].idxmin(), "fase"] = "ES"
med = med[med["fase"] != ""]

vols = med.copy()
for p in PRECISIONES:
    v = cal[p][claves + ["vol_VI_IA_ml"]].rename(columns={"vol_VI_IA_ml": f"vol_{p}"})
    vols = vols.merge(v, on=claves, how="inner")

filas = []
for p in PRECISIONES:
    for fase in ["ED", "ES"]:
        s = vols[vols["fase"] == fase]
        err = s[f"vol_{p}"] - s["vol_VI_medico_ml"]
        filas.append({"precision": ETIQ[p], "fase": fase, "n": len(s),
                      "sesgo_ml": err.mean(), "sesgo_%": (100 * err / s["vol_VI_medico_ml"]).mean(),
                      "AVD_ml (|err| medio)": err.abs().mean()})
t_vol = pd.DataFrame(filas).round(2)
print("\n=== 3) VOLUMEN DEL VI vs MEDICO en los dos frames anotados (IA - medico) ===")
display(t_vol)

avd_vi = {ETIQ[p]: float((vols[f"vol_{p}"] - vols["vol_VI_medico_ml"]).abs().mean()) for p in PRECISIONES}

# ---------------------------------------------------------------------------
# 4) Fraccion de eyeccion: sesgo y limites de acuerdo (Bland-Altman), con DOS definiciones
#    - "todos los instantes": FE_IA con max/min del volumen sobre los ~26 instantes (como en
#      calcular_metricas_y_fe.py; el medico solo tiene 2 instantes anotados)
#    - "2 instantes anotados": FE_IA con el volumen IA en los MISMOS dos instantes que el medico
#    Si el sesgo de INT8 cae mucho al pasar de la primera a la segunda, el error no es de volumen
#    sistematico en ED/ES, sino ruido amplificado por el max/min sobre toda la curva.
# ---------------------------------------------------------------------------
def fe_dos_frames(p):
    ed = vols[vols["fase"] == "ED"].set_index("paciente")[f"vol_{p}"]
    es = vols[vols["fase"] == "ES"].set_index("paciente")[f"vol_{p}"]
    return (100 * (ed - es) / ed).rename("FE_2f")


def resumen_ba(err, precision, definicion):
    err = err.dropna()
    n, m, sd = len(err), err.mean(), err.std(ddof=1)
    ic = stats.t.interval(0.95, n - 1, loc=m, scale=sd / np.sqrt(n)) if n > 2 else (np.nan, np.nan)
    return {"precision": precision, "definicion FE_IA": definicion, "n_pac": n,
            "sesgo_pp": m, "IC95_sesgo_inf": ic[0], "IC95_sesgo_sup": ic[1], "SD": sd,
            "LoA_inf": m - 1.96 * sd, "LoA_sup": m + 1.96 * sd, "MAE_pp": err.abs().mean()}


filas, errores_fig = [], {}
for p in PRECISIONES:
    f = fe[p].set_index("paciente")
    fe_med = f["FE_medico_%"]
    e_todos = (f["FE_IA_%"] - fe_med)
    f2 = fe_dos_frames(p)
    e_dos = (f2 - fe_med.reindex(f2.index))
    filas.append(resumen_ba(e_todos, ETIQ[p], "max/min de todos los instantes"))
    filas.append(resumen_ba(e_dos, ETIQ[p], "mismos 2 instantes que el medico"))
    errores_fig[(p, "todos")], errores_fig[(p, "2f")] = e_todos.dropna(), e_dos.dropna()
t_fe = pd.DataFrame(filas).round(2)
print("\n=== 4) FRACCION DE EYECCION: IA - medico (puntos porcentuales) ===")
display(t_fe)

try:
    s_t = t_fe[(t_fe.precision == "INT8") & t_fe["definicion FE_IA"].str.startswith("max")]["sesgo_pp"].iloc[0]
    s_2 = t_fe[(t_fe.precision == "INT8") & t_fe["definicion FE_IA"].str.startswith("mismos")]["sesgo_pp"].iloc[0]
    f_t = t_fe[(t_fe.precision == "FP32") & t_fe["definicion FE_IA"].str.startswith("max")]["sesgo_pp"].iloc[0]
    f_2 = t_fe[(t_fe.precision == "FP32") & t_fe["definicion FE_IA"].str.startswith("mismos")]["sesgo_pp"].iloc[0]
    print(f"\nSesgo de FE  INT8: {s_t:+.2f} pp (todos los instantes) -> {s_2:+.2f} pp (2 instantes anotados)")
    print(f"Sesgo de FE  FP32: {f_t:+.2f} pp (todos los instantes) -> {f_2:+.2f} pp (2 instantes anotados)")
except IndexError:
    pass

# ---------------------------------------------------------------------------
# 5) Cifras para las tablas del documento
# ---------------------------------------------------------------------------
print("\n=== 5) CIFRAS PARA LAS TABLAS ESTILO TFG DE REFERENCIA ===")
print("AVD del VI (mL, |IA - medico| medio en los frames anotados):  " +
      "  ".join(f"{k}: {v:.2f}" for k, v in avd_vi.items()))
d = {ETIQ[p]: ancho[(p, "dice_medio")].mean() for p in PRECISIONES}
print("DSC medio:  " + "  ".join(f"{k}: {v:.4f}" for k, v in d.items()))
print(f"Delta FP32->FP16: {d['FP16'] - d['FP32']:+.4f} ({100 * (d['FP16'] - d['FP32']) / d['FP32']:+.2f} %)   "
      f"Delta FP16->INT8: {d['INT8'] - d['FP16']:+.4f} ({100 * (d['INT8'] - d['FP16']) / d['FP16']:+.2f} %)   "
      f"Retencion INT8/FP16: {100 * d['INT8'] / d['FP16']:.1f} %")

# ---------------------------------------------------------------------------
# 6) Guardar CSV y figura
# ---------------------------------------------------------------------------
t_clases.to_csv(os.path.join(DIR_CSV, "analisis_int8_clases.csv"), index=False)
t_par.to_csv(os.path.join(DIR_CSV, "analisis_int8_pareado.csv"), index=False)
t_vol.to_csv(os.path.join(DIR_CSV, "analisis_int8_volumenes_ED_ES.csv"), index=False)
t_fe.to_csv(os.path.join(DIR_CSV, "analisis_int8_sesgo_FE.csv"), index=False)

fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
colores = {"fp32": "#3366ff", "fp16": "#33cc33", "int8": "#ff3333"}

for p in ["fp16", "int8"]:
    ax[0].scatter(ancho[("fp32", "dice_medio")], ancho[(p, "dice_medio")], s=26, alpha=0.7,
                  color=colores[p], label=ETIQ[p])
lim = [min(ancho[("fp32", "dice_medio")].min(), ancho[("int8", "dice_medio")].min()) - 0.02, 1.0]
ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlim(lim)
ax[0].set_ylim(lim)
ax[0].set_xlabel("Dice medio por frame, FP32")
ax[0].set_ylabel("Dice medio por frame, FP16 / INT8")
ax[0].set_title("Frame a frame: cada punto es un frame anotado")
ax[0].legend()
ax[0].grid(alpha=0.3)

x = np.arange(len(CLASES))
w = 0.26
for i, p in enumerate(PRECISIONES):
    medias = [ancho[(p, c)].mean() for c in CLASES]
    sem = [ancho[(p, c)].std(ddof=1) / np.sqrt(len(ancho)) for c in CLASES]
    ax[1].bar(x + (i - 1) * w, medias, w, yerr=sem, capsize=3, color=colores[p], label=ETIQ[p])
ax[1].set_xticks(x)
ax[1].set_xticklabels(list(CLASES.values()))
ax[1].set_ylim(0.6, 1.0)
ax[1].set_ylabel("Dice medio")
ax[1].set_title("Dice por clase (barras: error estandar)")
ax[1].legend()
ax[1].grid(alpha=0.3, axis="y")

datos, etiquetas, cols = [], [], []
for p in PRECISIONES:
    for definicion, nombre in [("todos", "todos\ninstantes"), ("2f", "2 instantes\nanotados")]:
        datos.append(errores_fig[(p, definicion)].values)
        etiquetas.append(f"{ETIQ[p]}\n{nombre}")
        cols.append(colores[p])
bp = ax[2].boxplot(datos, patch_artist=True)
ax[2].set_xticklabels(etiquetas)          # compatible con cualquier version de matplotlib
for patch, c in zip(bp["boxes"], cols):
    patch.set_facecolor(c)
    patch.set_alpha(0.55)
ax[2].axhline(0, color="k", lw=1)
ax[2].set_ylabel("FE IA - FE medico (pp)")
ax[2].set_title("Error de FE por paciente segun como se calcula la FE de la IA")
ax[2].tick_params(axis="x", labelsize=8)
ax[2].grid(alpha=0.3, axis="y")

plt.tight_layout()
ruta_fig = os.path.join(DIR_CSV, "analisis_int8_figura.png")
plt.savefig(ruta_fig, dpi=150, bbox_inches="tight")
plt.show()
print(f"\nGuardado en {DIR_CSV}: analisis_int8_clases.csv, analisis_int8_pareado.csv, "
      f"analisis_int8_volumenes_ED_ES.csv, analisis_int8_sesgo_FE.csv, analisis_int8_figura.png")
