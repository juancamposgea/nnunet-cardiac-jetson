"""Figura 5.14 de la memoria de Electrónica: tiempo de GPU de un parche por tipo de capa.

Fuentes: perfil_por_capa_resumen.csv de registros/orin y registros/xavier/oct2026, y los perfiles del 27-12-2026 de los dos motores por percentil
(registros/xavier/dic2026_int8_fp16/perfil_*.json), clasificados con jetson/perfil_por_capa.py.
Uso: python3 fig_5_14_capas.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
N27 = REPO + '/registros/xavier/dic2026_int8_fp16/'
sys.path.insert(0, REPO + '/jetson'); from perfil_por_capa import leer_perfil, resumir
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); R = REPO + '/registros/'; co = lambda v, d=1: f"{v:.{d}f}".replace('.', ',')
DIR = {'Orin Nano': 'orin/', 'Xavier NX': 'xavier/oct2026/'}
# ---------- 5.14
f2 = plt.figure(figsize=(6.3, 2.75)); CC = {'Convoluciones': '#0072B2', 'Normalizacion + activacion': '#D98E00', 'Reformateo y copias': '#B9A7C9'}; NC = {'Convoluciones': 'Convoluciones', 'Normalizacion + activacion': 'Normalización y activación', 'Reformateo y copias': 'Cambios de formato y copias'}
MOT = {'Orin Nano': [('perfil_fp32', 'FP32'), ('perfil_fp16', 'FP16'), ('perfil_int8', 'INT8,\nentropía')], 'Xavier NX': [('perfil_fp32', 'FP32'), ('perfil_fp16', 'FP16'), ('perfil_int8', 'INT8,\nentropía'), ('perfil_percentil', 'INT8,\npercentil'), ('perfil_percentil_fp16', 'INT8, perc.\ny FP16')]}
TOT = {}
for i, (pl, d) in enumerate(DIR.items()):
    x0, w = ((0.075, 0.315), (0.455, 0.54))[i]; b = f2.add_axes([x0, 0.17, w, 0.64]); c = pd.read_csv(R + d + 'perfil_por_capa_resumen.csv'); f2.text(x0, 0.866, f"({'ab'[i]}) {pl}", fontweight='bold', va='center')
    for k, (p, _) in enumerate(MOT[pl]):
        z = 0; s = c[c.engine == p].set_index('categoria').ms_por_inferencia if p in set(c.engine) else pd.Series(resumir(leer_perfil(N27 + p + '.json')[0])[0])
        for n, h in CC.items():
            v = s[n]; b.bar(k, v, bottom=z, width=0.62, color=h, lw=0)
            if v / (22 if i == 0 else 60) > 0.075: b.text(k, z + v / 2, co(v), ha='center', va='center', fontsize=8.6, color='white' if n == 'Convoluciones' else TINTA)
            elif v > 0.45: b.text(k + 0.34, z + v / 2, co(v), ha='left', va='center', fontsize=8.2)
            z += v
        TOT[pl, p] = z; b.text(k, z + (0.4 if i == 0 else 1.1), co(z), ha='center', va='bottom', fontweight='bold')
    n = len(MOT[pl]); b.set_xticks(range(n)); b.set_xticklabels([m[1] for m in MOT[pl]], color=TINTA, fontsize=8.6); b.tick_params(axis='x', length=0); b.set_xlim(-0.5, n - 0.38); b.set_ylim(0, 24 if i == 0 else 65.5); grid(b)
    if i == 0: b.set_ylabel("Tiempo de GPU por parche (ms)", labelpad=2)
f2.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in CC.values()], list(NC.values()), loc='upper center', bbox_to_anchor=(0.53, 1.0), ncol=3, columnspacing=1.6, handlelength=1, handletextpad=0.4, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for x in ('png', 'pdf'): f2.savefig(os.path.join(dest, 'fig_5_14_capas.' + x), dpi=300)
