"""
Analisis de la campana de calibracion INT8 (Xavier, 9 dic 2026).

Compara cada motor INT8 nuevo con FP32 y con el INT8 del articulo, frame a frame
(los 64 instantes anotados de test-32) y paciente a paciente. No usa medias como
resumen principal: medianas, rangos intercuartilicos, peor caso y conteos.
El IC 95 % de la mediana de las diferencias se obtiene con bootstrap por PACIENTE
(se remuestrean pacientes, no frames).

Uso:
    python3 analizar_dic2026.py <carpeta_csv_articulo> <carpeta_csv_nuevos> tag1 tag2 ...
Salida (en la carpeta actual): resumen_dice.csv, resumen_fe.csv, fig_delta_dice.png, fig_fe.png
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE, NUEVA, TAGS = sys.argv[1], sys.argv[2], sys.argv[3:]
CLASES = {"dice_VI": "VI", "dice_MYO": "MYO", "dice_VD": "VD"}
NOMBRE = {"int8": "INT8 artículo", "orig_minmax": "MinMax", "orig_percentil": "Percentil",
          "v2_entropy": "v2 Entropy", "v3_entropy": "v3 Entropy"}
rng = np.random.default_rng(42)


def leer(prec, carpeta):
    m = pd.read_csv(os.path.join(carpeta, f"metricas_calidad_{prec}.csv"), dtype={"frame": str})
    f = pd.read_csv(os.path.join(carpeta, f"fraccion_eyeccion_{prec}.csv"))
    return m.set_index(["paciente", "frame"]).sort_index(), f.set_index("paciente").sort_index()


def boot_mediana(delta, pacientes, n=5000):
    up = np.unique(pacientes)
    grupos = {p: delta[pacientes == p] for p in up}
    meds = []
    for _ in range(n):
        s = rng.choice(up, size=len(up), replace=True)
        meds.append(np.median(np.concatenate([grupos[p] for p in s])))
    return np.percentile(meds, [2.5, 97.5])


m32, f32 = leer("fp32", BASE)
motores = {"int8": leer("int8", BASE)}
for t in TAGS:
    motores[t] = leer(f"int8_{t}", NUEVA)

filas, deltas = [], {}
for t, (m, f) in motores.items():
    assert m.index.equals(m32.index), f"{t}: frames distintos de FP32"
    pac = m.index.get_level_values(0).values
    for c, cn in CLASES.items():
        d = (m[c] - m32[c]).values
        deltas[(t, cn)] = d
        lo, hi = boot_mediana(d, pac)
        q1, q3 = np.percentile(d, [25, 75])
        filas.append({"motor": NOMBRE.get(t, t), "clase": cn,
                      "dice_mediana": round(float(np.median(m[c])), 4),
                      "delta_mediana": round(float(np.median(d)), 4),
                      "IC95_lo": round(float(lo), 4), "IC95_hi": round(float(hi), 4),
                      "delta_q1": round(float(q1), 4), "delta_q3": round(float(q3), 4),
                      "delta_peor": round(float(d.min()), 4),
                      "frames_peor_0.01": int((d < -0.01).sum()), "frames_peor_0.05": int((d < -0.05).sum()),
                      "n_frames": len(d)})
res = pd.DataFrame(filas)
res.to_csv("resumen_dice.csv", index=False)

filas_fe = []
for t, (m, f) in motores.items():
    dfe = (f["FE_IA_%"] - f32["FE_IA_%"]).values           # cambio de FE respecto a FP32 (sin usar al medico)
    err = (f["FE_IA_%"] - f["FE_medico_%"]).values         # error con signo frente a la referencia
    filas_fe.append({"motor": NOMBRE.get(t, t),
                     "dFE_vs_fp32_mediana_pp": round(float(np.median(dfe)), 2),
                     "dFE_q1": round(float(np.percentile(dfe, 25)), 2), "dFE_q3": round(float(np.percentile(dfe, 75)), 2),
                     "dFE_max_abs_pp": round(float(np.abs(dfe).max()), 2),
                     "pacientes_|dFE|>2pp": int((np.abs(dfe) > 2).sum()),
                     "err_vs_medico_mediana_pp": round(float(np.median(err)), 2),
                     "err_q1": round(float(np.percentile(err, 25)), 2), "err_q3": round(float(np.percentile(err, 75)), 2)})
fe = pd.DataFrame(filas_fe)
fe.to_csv("resumen_fe.csv", index=False)

# ---------- figura: delta Dice vs FP32 ----------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
orden = list(motores)
col = ["#7f7f7f", "#2a6fb0", "#d9822b", "#3a9a5b", "#8e5ea2", "#b8312f"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.4), dpi=200, sharey=True)
for ax, cn in zip(axs, CLASES.values()):
    datos = [deltas[(t, cn)] for t in orden]
    bp = ax.boxplot(datos, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.2))
    for i, (b, d) in enumerate(zip(bp["boxes"], datos)):
        b.set_facecolor(col[i % len(col)]); b.set_alpha(0.35)
        x = np.full(len(d), i + 1) + rng.uniform(-0.17, 0.17, len(d))
        ax.plot(x, d, ".", ms=2.5, color=col[i % len(col)], alpha=0.8)
    ax.axhline(0, color="#444444", lw=0.7)
    ax.set_title(cn, fontsize=10)
    ax.set_xticks(range(1, len(orden) + 1)); ax.set_xticklabels([NOMBRE.get(t, t) for t in orden], rotation=40, ha="right", fontsize=8)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("ΔDice frente a FP32 (por instante)")
fig.tight_layout(); fig.savefig("fig_delta_dice.png")

# ---------- figura: FE ----------
fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
datos = [(motores[t][1]["FE_IA_%"] - f32["FE_IA_%"]).values for t in orden]
bp = ax.boxplot(datos, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.2))
for i, (b, d) in enumerate(zip(bp["boxes"], datos)):
    b.set_facecolor(col[i % len(col)]); b.set_alpha(0.35)
    ax.plot(np.full(len(d), i + 1) + rng.uniform(-0.17, 0.17, len(d)), d, ".", ms=3, color=col[i % len(col)])
ax.axhline(0, color="#444444", lw=0.7)
ax.set_xticks(range(1, len(orden) + 1)); ax.set_xticklabels([NOMBRE.get(t, t) for t in orden], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("FE motor − FE FP32 (puntos %)")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_fe.png")

pd.set_option("display.width", 200)
print(res.to_string(index=False)); print(); print(fe.to_string(index=False))
