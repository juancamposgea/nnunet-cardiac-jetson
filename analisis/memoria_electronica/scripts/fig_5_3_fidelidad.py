"""Figura 5.3 de la memoria de Electrónica: qué separa al pipeline de nnU-Net y qué cambia al corregirlo.

(a) registros/colab_dic2026/diagnostico_variantes.csv: Dice frente a nnU-Net con la misma configuración, 106 volúmenes de test.
(b) registros/colab_dic2026/dice_vs_anotacion.csv: Dice frente al experto del pipeline corregido menos el del desplegado, 64 instantes.
    Mediana e intervalo del 95 % por bootstrap: 20 000 remuestreos de los 32 pacientes (semilla 42).
Uso: python3 fig_5_3_fidelidad.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
D = REPO + '/registros/colab_dic2026/'; coma = lambda v, d=3: f"{v:.{d}f}".replace('.', ',').replace('-', '−')
V = pd.read_csv(D + 'diagnostico_variantes.csv').set_index('caso')
E = pd.read_csv(D + 'dice_vs_anotacion.csv').pivot_table(index=['caso', 'sistema'], columns='clase', values='dice')
dif = (E.xs('2 corregido', level='sistema') - E.xs('1 desplegado (actual)', level='sistema'))[['VI', 'MYO', 'VD']]
rng = np.random.default_rng(42); pac = dif.index.str[:6]; g = [dif[pac == u].values for u in np.unique(pac)]
B = np.array([np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]), axis=0) for _ in range(20000)]); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
fig = plt.figure(figsize=(6.3, 2.85)); r = np.random.RandomState(0)
fig.text(0.005, 0.955, "(a) Coincidencia con nnU-Net", fontweight='bold', va='center'); fig.text(0.60, 0.955, "(b) Mejora frente al experto", fontweight='bold', va='center')
a = fig.add_axes([0.09, 0.19, 0.465, 0.69])
TONO = ['#8a8a8a', '#7fb8dc', '#3c93c8', C_FP32]
for k, (c, t) in enumerate(zip(V.columns, TONO)):
    v = V[c].values; q1, m, q3 = np.percentile(v, [25, 50, 75])
    a.scatter(k - 0.2 + (r.rand(len(v)) - 0.5) * 0.26, v, s=5, color=t, alpha=0.6, lw=0, zorder=2)
    a.plot([k + 0.14] * 2, [q1, q3], color=TINTA, lw=3.2, solid_capstyle='butt', zorder=3); a.plot(k + 0.14, m, 'o', ms=4.6, mfc='white', mec=TINTA, mew=1, zorder=4)
    a.text(k + 0.14, 1.008, coma(m), ha='center', va='bottom', fontsize=8.8); print(c, 'mediana', round(m, 4), 'cuartiles', round(q1, 4), round(q3, 4), 'minimo', round(v.min(), 4))
a.set_xticks(range(4)); a.set_xticklabels(["Desplegado", "+ ejes", "+ recorte", "+ reproyección"], color=TINTA); a.tick_params(axis='x', length=0); a.set_xlim(-0.55, 3.5)
a.set_ylim(0.80, 1.022); a.set_yticks([0.80, 0.85, 0.90, 0.95, 1.0]); a.set_yticklabels(['0,80', '0,85', '0,90', '0,95', '1,00']); a.set_ylabel("Dice"); grid(a); a.set_xlabel("Correcciones acumuladas", labelpad=4)
b = fig.add_axes([0.69, 0.19, 0.30, 0.69])
for k, c in enumerate(dif.columns):
    v = dif[c].values; b.scatter(k - 0.2 + (r.rand(len(v)) - 0.5) * 0.26, v, s=5, color=C_FP32, alpha=0.5, lw=0, zorder=2)
    m = np.median(v); b.plot([k + 0.14] * 2, [lo[k], hi[k]], color=TINTA, lw=1.4, zorder=3); b.plot(k + 0.14, m, 'o', ms=4.6, mfc='white', mec=TINTA, mew=1, zorder=4)
    b.text(k + 0.14, 0.176, '+' + coma(m), ha='center', va='bottom', fontsize=8.8); print(c, 'mediana', round(m, 4), 'IC', round(lo[k], 4), round(hi[k], 4), 'min', round(v.min(), 4), 'max', round(v.max(), 4), 'suben', (v > 0).sum())
b.axhline(0, color='#888888', lw=0.8, zorder=1); b.set_xticks(range(3)); b.set_xticklabels(["VI", "Miocardio", "VD"], color=TINTA); b.tick_params(axis='x', length=0); b.set_xlim(-0.55, 2.55)
b.set_ylim(-0.085, 0.195); b.set_yticks([-0.05, 0, 0.05, 0.10, 0.15]); b.set_yticklabels(['−0,05', '0', '0,05', '0,10', '0,15']); b.set_ylabel("Diferencia de Dice"); grid(b); b.set_xlabel("Corregido menos desplegado", labelpad=4)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_3_fidelidad.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_3_fidelidad.pdf'))
