"""Figura 5.2 de la memoria de Electrónica: precisión ejecutada en cada motor, por operaciones y por tiempo.

Sale de registros/{orin,xavier/oct2026}/capas_*.json (formato de cada capa) y perfil_*.json (tiempo medio de cada capa),
clasificadas con el criterio de jetson/analizar_capas_engine.py.
(a) Las 85 operaciones de la red con cálculo (33 convoluciones, 26 normalizaciones y 26 activaciones). Si el motor funde dos en
    una capa, las dos cuentan con la precisión de esa capa.
(b) Reparto de la suma de tiempos por capa. «Conversiones» reúne las capas de cambio de formato y las de índices.
Uso: python3 fig_5_2_precision.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys, json
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
sys.path.insert(0, REPO + '/jetson')
from estilo import *
import analizar_capas_engine as A
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
CL = [("INT8", C_INT8, 'white'), ("FP16", C_FP16, TINTA), ("TF32", C_OVH, TINTA), ("FP32", C_FP32, 'white'), ("Conversiones", '#c9c9c9', TINTA)]
M = [("Orin Nano", p, f"orin/{{}}_{p.lower()}.json") for p in ("FP32", "FP16", "INT8")] + [("Xavier NX", p, f"xavier/oct2026/{{}}_{p.lower()}.json") for p in ("FP32", "FP16", "INT8")]
OPS, TPO = [], []
for pl, p, f in M:
    ruta = REPO + '/registros/' + f; crudas = json.load(open(ruta.format('capas')))['Layers']; caps = A.leer_capas(ruta.format('capas'))
    ops = dict.fromkeys([c[0] for c in CL], 0); clase = {}; vistas = {}
    for l, c in zip(crudas, caps):
        q = A.clasificar(c)
        if q in ('REFORMAT', 'EXCLUIDA'): clase[c['nombre']] = 'Conversiones'; continue
        if 'tf32' in c['tactica'].lower() and q == 'FP32': q = 'TF32'
        clase[c['nombre']] = q
        meta = str(l.get('Metadata')) if c['nombre'].startswith('__myl') else c['nombre']
        for o in ('InstanceNormalization', 'LeakyRelu'):
            for trozo in meta.replace('\x1e', '\n').replace(']', '\n').split('\n'):
                if o in trozo: vistas.setdefault(trozo.split('/', 1)[-1], q)
        if A.con_pesos(c): vistas.setdefault(c['nombre'], q)
    for q in vistas.values(): ops[q] += 1
    t = dict.fromkeys(ops, 0.0)
    for x in json.load(open(ruta.format('perfil'))):
        if 'averageMs' in x: t[clase[x['name']]] += x['averageMs']
    s = sum(t.values()); OPS.append(ops); TPO.append({k: 100 * v / s for k, v in t.items()})
    print(pl, p, 'operaciones', sum(ops.values()), {k: v for k, v in ops.items() if v}, '| tiempo %', {k: round(v, 1) for k, v in TPO[-1].items() if v}, '| ms', {k: round(v, 2) for k, v in t.items() if v})
fig = plt.figure(figsize=(6.3, 2.75)); Y = [0, -1, -2, -3.45, -4.45, -5.45]
for ax0, datos, tit, xl, umbral in ((0.135, OPS, "(a) Operaciones de la red", "Número de operaciones", 4), (0.59, TPO, "(b) Tiempo de GPU", "Porcentaje del tiempo", 5)):
    ax = fig.add_axes([ax0, 0.155, 0.388, 0.66])
    for y, d in zip(Y, datos):
        x = 0
        for n, c, ct in CL:
            v = d[n]
            if v <= 0: continue
            ax.barh(y, v, left=x, height=0.78, color=c, edgecolor='white', lw=0.6)
            if v >= umbral: ax.text(x + v / 2, y, f"{v:.0f}", ha='center', va='center', color=ct, fontsize=8.6)
            x += v
    ax.set_yticks(Y); ax.set_ylim(-5.95, 0.5); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.set_yticklabels([m[1] for m in M] if ax0 < 0.5 else [], color=TINTA); ax.set_xlim(0, 85 if ax0 < 0.5 else 100); ax.set_xlabel(xl, labelpad=2)
    ax.set_xticks([0, 20, 40, 60, 80] if ax0 < 0.5 else [0, 25, 50, 75, 100])
    fig.text(0.005 if ax0 < 0.5 else ax0, 0.955, tit, fontweight='bold', va='center')
fig.text(0.005, 0.645, "Orin\nNano", va='center'); fig.text(0.005, 0.315, "Xavier\nNX", va='center')
h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec='white') for _, c, _ in CL]
fig.legend(h, [c[0] for c in CL], loc='center', bbox_to_anchor=(0.56, 0.868), ncol=5, handlelength=1.1, handleheight=0.9, columnspacing=1.4, handletextpad=0.4, fontsize=8.8, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_2_precision.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_2_precision.pdf'))
