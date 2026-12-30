"""Figuras 5.15 y 5.16 de la memoria de Electrónica: ajuste y comprobación del modelo de tiempo, y tiempo de cada estudio.

Fuentes: resultados_tiempos_timing_20.json (las dos placas) y resultados_tiempos_test_completo.json (Xavier NX) de registros/; parches por
corte, analisis/figuras/datos/pps.json. Se excluye el primer volumen de FP16 de la Xavier NX en el ajuste y el primero de cada motor en test.
Uso: python3 fig_5_15_modelo.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); PPS = json.load(open(REPO + '/analisis/figuras/datos/pps.json'))
C = {'fp32': '#5A6B7B', 'fp16': '#D98E00', 'int8': '#B84A00'}; MK = {'fp32': 's', 'fp16': 'o', 'int8': '^'}
def lee(f, c):
    m = pd.DataFrame(json.load(open(REPO + '/registros/' + f))['mediciones']); m['pac'] = m.case_id.str[:6]; m['np'] = m.n_slices * m.pac.map(PPS[c]); return m
D = {'Orin Nano': lee('orin/resultados_tiempos_timing_20.json', 't20'), 'Xavier NX': lee('xavier/oct2026/resultados_tiempos_timing_20.json', 't20')}; TX = lee('xavier/oct2026/resultados_tiempos_test_completo.json', 'test'); F = {}
f1 = plt.figure(figsize=(6.3, 2.55))
for i, (pl, m) in enumerate(D.items()):
    a = f1.add_axes([0.068 + i * 0.335, 0.175, 0.255, 0.68]); f1.text(0.068 + i * 0.335 - 0.063, 0.945, f"({'ab'[i]}) {pl}", fontweight='bold', va='center')
    for p in C:
        q = m[m.engine == p].reset_index(drop=True); frio = pl[0] == 'X' and p == 'fp16'; q = q.iloc[1:] if frio else q; c, o = np.polyfit(q.np, q.t_inferencia_s, 1); F[pl, p] = (o, c)
        a.scatter(q.np, q.t_inferencia_s, s=6, marker=MK[p], color=C[p], alpha=0.45, lw=0, zorder=3); x = np.array([0, 50]); a.plot(x, o + c * x, color=C[p], lw=1, zorder=2)
    a.set_xlim(0, 50); a.set_ylim(0, 1.32 if i == 0 else 3.3); a.set_xticks([0, 10, 20, 30, 40, 50]); a.set_yticks([0, 0.3, 0.6, 0.9, 1.2] if i == 0 else [0, 1, 2, 3]); a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace('.', ',') if v else '0')); grid(a); a.set_xlabel("Parches por volumen", labelpad=2)
    if i == 0: a.set_ylabel("Inferencia de un volumen (s)", labelpad=2)
    a.legend([plt.Line2D([], [], color=C[p], marker=MK[p], ms=4, lw=1) for p in C], ['FP32', 'FP16', 'INT8'], loc='upper left', handlelength=1.6, handletextpad=0.4, borderpad=0, labelspacing=0.25, fontsize=8.6)
b = f1.add_axes([0.745, 0.175, 0.25, 0.68]); f1.text(0.682, 0.945, "(c) Test, Xavier NX", fontweight='bold', va='center'); b.plot([0, 88], [0, 88], color='#999999', lw=0.8, zorder=1)
for p in C:
    q = TX[TX.engine == p].iloc[1:].copy(); o, c = F['Xavier NX', p]; q['pred'] = o + c * q.np; g = q.groupby('pac')[['t_inferencia_s', 'pred']].sum(); assert len(g) == 32; b.plot(g.pred, g.t_inferencia_s, MK[p], ms=4, mfc=C[p] + 'aa', mec=C[p], mew=0.5, zorder=3)
b.set_xlim(0, 88); b.set_ylim(0, 88); b.set_xticks([0, 20, 40, 60, 80]); b.set_yticks([0, 20, 40, 60, 80]); grid(b); b.set_xlabel("Estimada (s)", labelpad=2); b.set_ylabel("Inferencia medida (s)", labelpad=2)
print({k: (round(1000 * v[0], 1), round(1000 * v[1], 2)) for k, v in F.items()}, 'máximo test', g.max().round(1).to_dict())
# ---------- 5.16
f2 = plt.figure(figsize=(6.3, 2.9)); CP = {1: '#5AA9D6', 2: '#0072B2', 4: '#003C66'}; orden = None
for i, (pl, m) in enumerate(D.items()):
    a = f2.add_axes([0.078, 0.53 - i * 0.375, 0.917, 0.335]); q = m[m.engine == 'fp16'].copy(); q['cpu'] = q.t_preprocesado_s + q.t_reconversion_s; q['pps'] = q.pac.map(PPS['t20']); g = q.groupby('pac').agg(cpu=('cpu', 'sum'), inf=('t_inferencia_s', 'sum'), tot=('t_total_s', 'sum'), pps=('pps', 'first'))
    orden = orden if orden is not None else g.sort_values('tot').index; g = g.loc[orden]; x = np.arange(20); a.bar(x, g.inf, width=0.74, color=[CP[k] for k in g.pps], lw=0); a.bar(x, g.cpu, bottom=g.inf, width=0.74, color='#C4C4C4', lw=0)
    a.axhline(g.tot.median(), color=TINTA, lw=0.8, ls=(0, (4, 3))); a.text(-0.55, g.tot.median() + (1.5 if i == 0 else 3), f"mediana, {g.tot.median():.0f} s", fontsize=8.6, va='bottom', ha='left'); a.set_xlim(-0.6, 19.6); a.set_ylim(0, 70 if i == 0 else 135); a.set_yticks([0, 20, 40, 60] if i == 0 else [0, 40, 80, 120]); grid(a); a.tick_params(axis='x', length=0)
    a.text(-0.55, 0.93 * a.get_ylim()[1], f"({'ab'[i]}) {pl}", fontweight='bold', va='center', ha='left'); a.set_xticks(x); a.set_xticklabels(orden if i else [], rotation=45, ha='right', rotation_mode='anchor', fontsize=7.6, color=TINTA)
f2.text(0.012, 0.51, "Tiempo de un estudio (s)", rotation=90, ha='center', va='center')
f2.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in list(CP.values()) + ['#C4C4C4']], ["Inferencia: 1 parche por corte", "2 parches", "4 parches", "CPU"], loc='upper center', bbox_to_anchor=(0.53, 1.0), ncol=4, columnspacing=1.5, handlelength=1, handletextpad=0.4, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for h, n in ((f1, 'fig_5_15_modelo'), (f2, 'fig_5_16_estudios')): h.savefig(os.path.join(dest, n + '.png'), dpi=300); h.savefig(os.path.join(dest, n + '.pdf'))
