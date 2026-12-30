"""Figura 6.1 de la memoria de Electrónica: calidad frente a coste de cada motor, con el FP16 de su misma placa y sesión como 100.

(a) Tiempo de un estudio: se cambia solo la inferencia, que es donde actúa la precisión; el trabajo de la CPU se deja en el de FP16. Mediana de 20 estudios.
(b) Energía de un estudio: potencia media por tiempo medio. Dice: mediana de 64 instantes, media de las tres estructuras.
Tres motores principales: FP32, FP16 e INT8 con entropía.
El primer volumen de cada motor paga el arranque en frío (hasta 16 s): su inferencia se sustituye por la mediana de ese estudio.
Uso: python3 fig_6_1_operacion.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
N27 = REPO + '/registros/xavier/dic2026_int8_fp16/'
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); co = lambda v, d=0: f"{v:.{d}f}".replace('.', ',').replace('-', '−'); R = REPO + '/registros/'
def med(f):
    m = pd.DataFrame(json.load(open(os.path.join(R, f)))['mediciones']); m['pac'] = m.case_id.str[:6]
    for _, g in m.groupby('engine'):
        i = g.index[0]; v = g[g.pac == g.pac.iloc[0]].t_inferencia_s.iloc[1:].median(); m.loc[i, 't_total_s'] += v - m.loc[i, 't_inferencia_s']; m.loc[i, 't_inferencia_s'] = v
    return m.groupby(['engine', 'pac'])[['t_inferencia_s', 't_total_s']].sum()
def dice(f): return pd.read_csv(os.path.join(R, f))[['dice_VI', 'dice_MYO', 'dice_VD']].dropna().mean(axis=1).median()
def pot(f): d = pd.read_csv(os.path.join(R, f)); return d.set_index(d.columns[0]).pot_media_W
O, X, D = med('orin/resultados_tiempos_timing_20.json'), med('xavier/oct2026/resultados_tiempos_timing_20.json'), med('xavier/dic2026/tiempos_timing20_dic.json'); H, PH = med(N27 + 'tiempos_timing20_dic.json'), pot(N27 + 'potencia_dic.csv'); PO, PD = pot('orin/potencia_por_precision.csv'), pot('xavier/dic2026/potencia_dic.csv'); PX = {'fp32': 11.53, 'fp16': 8.74, 'int8': 8.31}  # campaña larga, fig_5_18_energia.py
F = [('FP32', 'Orin Nano', O, PO, 'fp32', 'fp16', 'orin/metricas_calidad_fp32.csv'), ('INT8, entropía', 'Orin Nano', O, PO, 'int8', 'fp16', 'orin/metricas_calidad_int8.csv'), ('FP32', 'Xavier NX', X, PX, 'fp32', 'fp16', 'xavier/oct2026/metricas_calidad_fp32.csv'), ('INT8, entropía', 'Xavier NX', X, PX, 'int8', 'fp16', 'xavier/oct2026/metricas_calidad_int8.csv'), ('INT8, percentil', 'Xavier NX', D, PD, 'int8_percentil', 'fp16_articulo', 'xavier/dic2026/metricas_calidad_int8_orig_percentil.csv'), ('INT8, MinMax', 'Xavier NX', D, PD, 'int8_minmax', 'fp16_articulo', 'xavier/dic2026/metricas_calidad_int8_orig_minmax.csv'), ('INT8, percentil y FP16', 'Xavier NX', H, PH, 'int8_percentil_fp16', 'fp16_articulo', N27 + 'metricas_calidad_int8_percentil_fp16.csv')]
T = []
for nom, pl, t, p, e, r, f in F:
    I, S = t.t_inferencia_s.unstack(0), t.t_total_s.unstack(0); T.append(dict(motor=nom, placa=pl, tiempo=np.median(100 * (S[r] + I[e] - I[r]) / S[r]), dif_s=(I[e] - I[r]).mean(), energia=100 * p[e] * S[e].mean() / (p[r] * S[r].mean()), inferencia=np.median(100 * I[e] / I[r]), dice=dice(f)))
T = pd.DataFrame(T); DF = dice('orin/metricas_calidad_fp16.csv')
D16 = {'Orin Nano': DF, 'Xavier NX': dice('xavier/oct2026/metricas_calidad_fp16.csv')}
T = pd.concat([T, pd.DataFrame([dict(motor='FP16', placa=p, tiempo=100., energia=100., dice=D16[p]) for p in D16])], ignore_index=True)
T = T[T.motor.isin(['FP32', 'INT8, entropía'])]
CM = {'FP32': '#5A6B7B', 'FP16': '#D98E00', 'INT8, entropía': '#B84A00'}; MK = {'Orin Nano': 'o', 'Xavier NX': '^'}
SZ = {'o': 46, '^': 54, '*': 150}
def punto(a, x, y, m, k, **q): a.scatter([x], [y], marker=m, s=SZ[m], color=k, edgecolor='white', lw=0.6, zorder=q.pop('zorder', 4), **q)
FW, FH = 6.3, 3.3; fig = plt.figure(figsize=(FW, FH)); ax_ = []
CAJA = (('tiempo', '(a) Tiempo por estudio', (91, 137), [100, 110, 120, 130], (96.0, 101.0), (96.0, 101.0)), ('energia', '(b) Energía por estudio', (80, 196), [80, 100, 120, 140, 160, 180], (86.6, 103.4), (86.6, 103.4)))
for i, (c, tit, lim, tk, cx, zx) in enumerate(CAJA):
    a = fig.add_axes([0.085 + i * 0.505, 0.335, 0.40, 0.58]); fig.text(0.005 + i * 0.505, 0.968, tit, fontweight='bold', va='center'); a.axvline(100, color='#BBBBBB', lw=0.8, zorder=1)
    for _, r in T.sort_values('dice').iterrows(): punto(a, r[c], r.dice, MK[r.placa], CM[r.motor])
    punto(a, 100, DF, '*', CM['FP16'], zorder=5)
    a.set_xlim(*lim); a.set_ylim(0.797, 0.904); a.set_yticks([0.80, 0.82, 0.84, 0.86, 0.88]); a.set_yticklabels(['0,80', '0,82', '0,84', '0,86', '0,88']); a.set_xticks(tk); grid(a); a.set_xlabel('FP16 de la misma placa = 100', labelpad=2)
    if i == 0: a.set_ylabel('Dice frente al experto', labelpad=2)
    s = T[T.motor == 'FP32'][c].max(); a.annotate('', xy=(100 + (s - 100) * 0.08, 0.8915), xytext=(s, 0.8915), arrowprops=dict(arrowstyle='-|>', color=CM['FP32'], lw=1)); a.text((100 + s) / 2 + 1, 0.8935, 'De FP32 a FP16', ha='center', va='bottom', color=CM['FP32'], fontsize=8.6)
# leyenda: una columna por motor y una fila por placa, con el símbolo que se dibuja
g = fig.add_axes([0, 0, 1, 0.21]); g.set_xlim(0, FW); g.set_ylim(0, FH * 0.21); g.axis('off')
CO = (('FP32', 2.75), ('FP16', 3.6), ('INT8, entropía', 4.6)); TOP = 0.575
g.plot([1.15, 5.2], [0.45, 0.45], color='#BBBBBB', lw=0.6)
for (t, x), m in zip(CO, CM):
    g.text(x, TOP, t, ha='center', va='center', fontsize=8.6, linespacing=1.05)
    for p, yy in (('Orin Nano', 0.29), ('Xavier NX', 0.09)):
        if m == 'FP16': punto(g, x, yy, '*', CM[m])
        elif ((T.motor == m) & (T.placa == p)).any(): punto(g, x, yy, MK[p], CM[m])
        else: g.text(x, yy, '–', ha='center', va='center', color='#777777')
for p, yy in (('Orin Nano', 0.29), ('Xavier NX', 0.09)): g.text(1.15, yy, p, va='center', fontsize=8.6)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT; fig.savefig(os.path.join(dest, 'fig_6_1_operacion.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_6_1_operacion.pdf'))
