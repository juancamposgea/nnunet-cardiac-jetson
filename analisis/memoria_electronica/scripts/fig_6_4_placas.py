"""Figura 6.4 de la memoria de Electrónica: cuántas veces más (o menos) necesita la Xavier NX que la Orin Nano.

Tiempos: mediana de la razón en los 20 estudios de la cohorte de tiempo. Latencia: trtexec (Tabla 5.1). Potencia y energía: Tabla 5.14.
Uso: python3 fig_6_4_placas.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); co = lambda v, d=1: f"{v:.{d}f}".replace('.', ','); R = REPO + '/registros/'
def med(f): m = pd.DataFrame(json.load(open(R + f))['mediciones']); m['p'] = m.case_id.str[:6]; return m.groupby(['engine', 'p'])[['t_preprocesado_s', 't_inferencia_s', 't_reconversion_s', 't_total_s']].sum()
O, X = med('orin/resultados_tiempos_timing_20.json'), med('xavier/oct2026/resultados_tiempos_timing_20.json'); PR = ('fp32', 'fp16', 'int8')
LAT = {'fp32': (21.20, 57.60), 'fp16': (10.76, 24.60), 'int8': (10.52, 21.50)}; POT = {'fp32': (10.72, 11.53), 'fp16': (9.38, 8.74), 'int8': (9.11, 8.31)}
F = {n: {} for n in ('Latencia de un parche', 'Inferencia', 'CPU', 'Estudio completo', 'Potencia media', 'Energía por estudio')}
for e in PR:
    a, b = O.loc[e], X.loc[e]; cpu = lambda t: t.t_preprocesado_s + t.t_reconversion_s
    F['Latencia de un parche'][e] = LAT[e][1] / LAT[e][0]; F['Inferencia'][e] = (b.t_inferencia_s / a.t_inferencia_s).median(); F['CPU'][e] = (cpu(b) / cpu(a)).median(); F['Estudio completo'][e] = (b.t_total_s / a.t_total_s).median()
    F['Potencia media'][e] = POT[e][1] / POT[e][0]; F['Energía por estudio'][e] = POT[e][1] * b.t_total_s.mean() / (POT[e][0] * a.t_total_s.mean())
CP = {'fp32': '#5A6B7B', 'fp16': '#D98E00', 'int8': '#B84A00'}; MK = {'fp32': 's', 'fp16': 'o', 'int8': 'D'}
fig = plt.figure(figsize=(6.3, 2.5)); a = fig.add_axes([0.235, 0.255, 0.735, 0.715]); a.axvline(1, color='#888888', lw=1, zorder=1)
for y, (n, d) in enumerate(F.items()):
    a.plot([min(d.values()), max(d.values())], [y, y], color='#D0D0D0', lw=2.4, zorder=2, solid_capstyle='round')
    for e in PR: a.plot([d[e]], [y], MK[e], color=CP[e], ms=7 if e == 'fp16' else 5, mec='white', mew=0.6, zorder=4 if e == 'fp16' else 3)
    a.text(d['fp16'], y - 0.27, co(d['fp16']), ha='center', va='bottom', fontweight='bold', color='#8F5C00', fontsize=8.8)
a.set_yticks(range(len(F))); a.set_yticklabels(list(F), color=TINTA); a.tick_params(axis='y', length=0); a.set_ylim(5.5, -0.75); a.set_xlim(0.75, 2.95); a.set_xticks([1, 1.5, 2, 2.5]); a.set_xticklabels(['1', '1,5', '2', '2,5']); grid(a, 'x'); a.set_xlabel("Xavier NX dividido entre Orin Nano", labelpad=2)
fig.legend([plt.Line2D([], [], marker=MK[e], ls='', color=CP[e], ms=6) for e in PR], ['FP32', 'FP16 (con cifra)', 'INT8, entropía'], loc='lower center', bbox_to_anchor=(0.6, -0.005), ncols=3, handletextpad=0.2, columnspacing=1.6, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT; fig.savefig(os.path.join(dest, 'fig_6_4_placas.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_6_4_placas.pdf'))
