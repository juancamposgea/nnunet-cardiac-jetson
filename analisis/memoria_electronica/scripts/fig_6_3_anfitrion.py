"""Figura 6.3 de la memoria de Electrónica: qué se ganaría en un estudio con un motor instantáneo y qué con el remuestreo corte a corte.

Partes medidas: media de los 20 estudios de la cohorte de tiempo. El reparto del preprocesado y la aceleración del remuestreo son los de
sim_preprocesado.csv (medidos en un ordenador): SciPy 1.15.3 para la Orin Nano y 1.10.1 para la Xavier NX. Las barras rayadas son estimaciones.
Uso: python3 fig_6_3_anfitrion.py [carpeta de salida] [carpeta del repositorio] [sim_preprocesado.csv]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..')); SIM = sys.argv[3] if len(sys.argv) > 3 else next((f for f in (os.path.join(AQUI, '..', d, 'sim_preprocesado.csv') for d in ('datos', 'salida')) if os.path.exists(f)), '')
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); R = REPO + '/registros/'
Q = pd.read_csv(SIM); Q['f'] = Q.remuestreo_3d_s / (Q.leer_s + Q.remuestreo_3d_s + Q.normalizar_s); Q['x'] = Q.remuestreo_3d_s / Q.remuestreo_por_cortes_s; Q = Q.groupby('scipy')[['f', 'x']].median(); PARCHES = 615
PL = {'Orin Nano': ('orin/resultados_tiempos_timing_20.json', '1.15.3', {'fp32': 21.20, 'fp16': 10.76}), 'Xavier NX': ('xavier/oct2026/resultados_tiempos_timing_20.json', '1.10.1', {'fp32': 57.60, 'fp16': 24.60})}
def partes(f, sc, lat):
    m = pd.DataFrame(json.load(open(R + f))['mediciones']); m['p'] = m.case_id.str[:6]; g = m.groupby(['engine', 'p'])[['t_preprocesado_s', 't_inferencia_s', 't_reconversion_s']].sum().groupby('engine').mean(); fr, x = Q.f[sc], Q.x[sc]; o = {}
    for e in ('fp32', 'fp16'): p, i, r = g.loc[e]; mo = PARCHES * lat[e] / 1000; o[e] = [p * fr, p * (1 - fr) + r, i - mo, mo]
    b = o['fp16']; o['instantaneo'] = b[:3] + [0]; o['cortes'] = [b[0] / x] + b[1:]; return o
D = {k: partes(*v) for k, v in PL.items()}
FI = (('fp32', 'FP32'), ('fp16', 'FP16'), ('instantaneo', 'FP16, motor\ninstantáneo'), ('cortes', 'FP16, remuestreo\ncorte a corte')); CO = ['#C46A1B', '#E9C9A6', '#A9C6DB', '#0B3C5D']; NO = ['Remuestreo', 'Resto de la CPU', 'Copias y ventana deslizante', 'Motor']
fig = plt.figure(figsize=(6.3, 2.7))
for i, (pl, d) in enumerate(D.items()):
    a = fig.add_axes([0.165 + i * 0.425, 0.265, 0.385, 0.625]); fig.text(0.165 + i * 0.425, 0.955, f"({'ab'[i]}) {pl}", fontweight='bold', va='center')
    for y, (k, n) in enumerate(FI):
        x = 0; est = k in ('instantaneo', 'cortes')
        for v, c in zip(d[k], CO): a.barh(y, v, left=x, height=0.62, color=c, edgecolor='white', lw=0.5, hatch='////' if est else None, alpha=0.75 if est else 1); x += v
        a.text(x + (0.8 if i == 0 else 1.6), y, f"{x:.0f} s", va='center', fontweight='bold')
    a.set_yticks(range(4)); a.set_yticklabels([n for _, n in FI] if i == 0 else [], color=TINTA); a.tick_params(axis='y', length=0); a.set_ylim(3.5, -0.5); a.set_xlim(0, 52 if i == 0 else 104); a.set_xticks([0, 10, 20, 30, 40, 50] if i == 0 else [0, 20, 40, 60, 80, 100]); grid(a, 'x'); a.set_xlabel("Tiempo medio de un estudio (s)", labelpad=2)
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in CO] + [plt.Rectangle((0, 0), 1, 1, facecolor='#D9D9D9', edgecolor='white', hatch='////', lw=0)], NO + ['Estimado'], loc='lower center', bbox_to_anchor=(0.5, -0.005), ncols=5, handlelength=1, handletextpad=0.4, columnspacing=1.1, borderpad=0, fontsize=8.6)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT; fig.savefig(os.path.join(dest, 'fig_6_3_anfitrion.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_6_3_anfitrion.pdf'))
