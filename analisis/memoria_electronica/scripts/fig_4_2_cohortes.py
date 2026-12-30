"""Figura 4.2 de la memoria de Electrónica: de las particiones de M&Ms a las cohortes, y parches por estudio.

Entrada: datos/parches_por_estudio.csv (instantes, cortes y parches por corte de cada estudio, sacados de
registros/xavier/oct2026/resultados_tiempos_*.json y analisis/figuras/datos/pps.json del repositorio).
Salida: salida/fig_4_2_cohortes.png y .pdf, o la carpeta que se pase como primer argumento.
"""
import os, sys, csv, collections
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "Caladea", "font.size": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 9})
D = os.path.join(os.path.dirname(AQUI), 'datos') + '/'
AZ, NA, VE, MO, GR = '#0072B2', '#C77700', '#00805C', '#A2467A', '#6B6B6B'
fig = plt.figure(figsize=(6.3, 4.75))

# ---------------------------------------------------------------- (a) recorrido
ax = fig.add_axes([0, 0.385, 1, 0.615]); ax.set_xlim(0, 100); ax.set_ylim(0.8, 51); ax.axis('off')
xL, wL, xR, wR, L = 0.4, 31, 60.5, 39.1, 2.75
def caja(x, y, w, tit, lin, col, lleno=True):          # y = centro
    h = 3.9 + L*len(lin) + 0.5
    ax.add_patch(FancyBboxPatch((x, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + '1c' if lleno else 'white', ec=col, lw=1))
    ax.text(x + w/2, y + h/2 - 0.8, tit, ha='center', va='top', fontweight='bold')
    for i, l in enumerate(lin): ax.text(x + w/2, y + h/2 - 3.9 - i*L, l, ha='center', va='top', fontsize=8.2)
def fl(y0, y1, col, x1=xR): ax.annotate("", xy=(x1, y1), xytext=(xL + wL, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1, shrinkA=0, shrinkB=0, mutation_scale=9))
def et(x, y, t, **k): ax.text(x, y, t, ha='center', va='center', fontsize=8, color=GR, linespacing=1.1, **k)
ax.text(0.4, 50.2, "(a) Versión pública de M&Ms", fontweight='bold', va='top'); ax.text(xR, 50.2, "Cohortes de este trabajo", fontweight='bold', va='top')
caja(xL, 40.5, wL, "Training/Labeled", ["150 estudios · centros 1 a 3"], '#555555', False)
caja(xL, 30.6, wL, "Training/Unlabeled", ["25 estudios · centro 4"], '#555555', False)
caja(xL, 20.7, wL, "Validation", ["34 estudios · centros 1 a 5"], '#555555', False)
caja(xL, 7.6, wL, "Testing", ["136 estudios · centros 1 a 5"], '#555555', False)
caja(xR, 40.5, wR, "Entrenamiento y validación", ["120 + 30 pacientes · 300 volúmenes"], AZ)
caja(xR, 26.0, wR, "Test", ["32 pacientes · 848 volúmenes", "calidad, FE y fidelidad"], VE)
caja(xR, 14.6, wR, "Calibración del INT8", ["20 pacientes · 235 cortes"], NA)
caja(xR, 4.8, wR, "Tiempo y potencia", ["20 pacientes · 556 volúmenes"], MO)
fl(40.5, 40.5, AZ); fl(20.7, 26.0, VE); fl(7.6, 14.6, NA); fl(7.6, 4.8, MO)
fl(30.6, 30.6, GR, 36.5); ax.text(37.3, 30.6, "no se emplea", va='center', fontsize=8.2, color=GR, style='italic')
et(46, 42.4, "reparto por paciente"); et(45.2, 26.7, "32 con imagen", rotation=0)
et(43.5, 14.2, "20 al azar"); et(47, 3.2, "los 20 primeros\ndel resto")

# ---------------------------------------------------------------- (b) parches por estudio
R = list(csv.DictReader(open(D + 'parches_por_estudio.csv')))
bx = fig.add_axes([0.145, 0.083, 0.835, 0.215])
MK = {1: 'o', 2: 's', 4: '^'}
def med(v): v = sorted(v); n = len(v); return (v[(n-1)//2] + v[n//2]) / 2
for fila, (c, nom, col) in enumerate((('test', 'Test\n(32 pacientes)', VE), ('tiempo', 'Tiempo\n(20 pacientes)', MO))):
    y0 = 1 - fila; P = sorted((int(r['parches_estudio']), int(r['parches_por_corte'])) for r in R if r['cohorte'] == c)
    caj = collections.defaultdict(list)
    for v, k in P: caj[round(v/24)].append((v, k))
    for g in caj.values():
        for j, (v, k) in enumerate(g):
            bx.plot(v, y0 + (j - (len(g)-1)/2)*0.083, MK[k], ms=3.6, color=col, mec='white', mew=0.3, zorder=3)
    v = [a for a, _ in P]; m, me = med(v), sum(v)/len(v)
    bx.plot([m, m], [y0 - .43, y0 + .43], color=TINTA, lw=1.5, zorder=2); bx.plot([me, me], [y0 - .43, y0 + .43], color=TINTA, lw=1, ls=(0, (3, 2)), zorder=2)
    print(c, len(v), 'mediana', m, 'media', round(me, 1), 'rango', min(v), max(v))
bx.set_xlim(200, 1500); bx.set_ylim(-0.55, 1.55); bx.set_yticks([1, 0]); bx.set_yticklabels(['Test\n(32 pacientes)', 'Tiempo\n(20 pacientes)'])
bx.set_xticks(range(200, 1501, 200)); grid(bx, 'x'); bx.tick_params(axis='y', length=0); bx.set_xlabel("Parches por estudio completo", labelpad=2)
hs = [Line2D([], [], marker=MK[k], ls='', ms=4.2, color=GR, label=t) for k, t in ((1, "1 parche por corte"), (2, "2 parches"), (4, "4 parches"))]
hs += [Line2D([], [], color=TINTA, lw=1.5, label="mediana"), Line2D([], [], color=TINTA, lw=1, ls=(0, (3, 2)), label="media")]
fig.legend(handles=hs, loc='lower right', bbox_to_anchor=(0.985, 0.302), ncol=5, fontsize=8, handlelength=1.3, columnspacing=1.1, handletextpad=0.4, borderaxespad=0)
fig.text(0.004, 0.327, "(b) Carga", fontweight='bold', va='center')
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_2_cohortes.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_2_cohortes.pdf'))
