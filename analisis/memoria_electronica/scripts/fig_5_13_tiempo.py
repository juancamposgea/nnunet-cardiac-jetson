"""Figura 5.13 de la memoria de Electrónica: distribución del tiempo de un estudio.

Fuentes: registros/{orin,xavier/oct2026}/resultados_tiempos_timing_20.json (20 estudios, 556 volúmenes por motor)
analisis/figuras/datos/pps.json (parches por corte) y las latencias de trtexec de la Tabla 5.1.
Uso: python3 fig_5_13_tiempo.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); R = REPO + '/registros/'; co = lambda v, d=1: f"{v:.{d}f}".replace('.', ',')
LAT = {'Orin Nano': dict(fp32=21.20, fp16=10.76, int8=10.52), 'Xavier NX': dict(fp32=57.60, fp16=24.60, int8=21.50)}; DIR = {'Orin Nano': 'orin/', 'Xavier NX': 'xavier/oct2026/'}; pps = json.load(open(REPO + '/analisis/figuras/datos/pps.json'))['t20']
T = {}
for pl, d in DIR.items():
    m = pd.DataFrame(json.load(open(R + d + 'resultados_tiempos_timing_20.json'))['mediciones']); m['pac'] = m.case_id.str[:6]; m['parches'] = m.n_slices * m.pac.map(pps); g = m.groupby(['engine', 'pac'])[['t_preprocesado_s', 't_inferencia_s', 't_reconversion_s', 't_total_s', 'parches']].sum().reset_index()
    g['motor'] = g.parches * g.engine.map(LAT[pl]) / 1000; g['sobre'] = g.t_inferencia_s - g.motor; T[pl] = g
CO = {'motor': '#00805C', 'sobre': '#9ED2BF', 't_preprocesado_s': '#8C8C8C', 't_reconversion_s': '#CFCFCF'}; NO = {'motor': 'Motor (GPU)', 'sobre': 'Resto de la inferencia', 't_preprocesado_s': 'Preprocesado (CPU)', 't_reconversion_s': 'Reconversión (CPU)'}
f1 = plt.figure(figsize=(6.3, 2.75)); a = f1.add_axes([0.155, 0.165, 0.83, 0.70]); y = 0; yt = []; yl = []
for pl, g in T.items():
    y0 = y
    for p in ('fp32', 'fp16', 'int8'):
        q = g[g.engine == p]; x = 0
        for k in CO:
            v = q[k].mean(); a.barh(y, v, left=x, height=0.74, color=CO[k], lw=0)
            if v > 4.5: a.text(x + v / 2, y, co(v), ha='center', va='center', fontsize=8.6, color='white' if k in ('motor',) else TINTA)
            x += v
        a.text(x + 0.8, y, f"{co(q.t_total_s.mean())} s", va='center', fontsize=9, fontweight='bold'); yt.append(y); yl.append(p.upper()); y += 1
    a.text(-0.118, y0 + 1, pl.replace(' ', '\n'), transform=a.get_yaxis_transform(), ha='center', va='center', rotation=90, fontweight='bold', fontsize=9, linespacing=1.0); y += 0.5
a.set_yticks(yt); a.set_yticklabels(yl, color=TINTA); a.tick_params(axis='y', length=0); a.invert_yaxis(); a.set_xlim(0, 99); a.set_xlabel("Tiempo medio de un estudio (s)", labelpad=2); a.spines['left'].set_visible(False)
f1.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in CO.values()], list(NO.values()), loc='upper center', bbox_to_anchor=(0.54, 1.0), ncol=4, columnspacing=1.3, handlelength=1, handletextpad=0.4, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for h, n in ((f1, 'fig_5_13_tiempo'),): h.savefig(os.path.join(dest, n + '.png'), dpi=300); h.savefig(os.path.join(dest, n + '.pdf'))
