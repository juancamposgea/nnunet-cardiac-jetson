"""Figura 4.3 de la memoria de Electrónica: servidor con Tesla T4 frente a módulo Jetson, y recursos de cada GPU.

Cifras: fichas de NVIDIA (T4 Product Brief; blogs técnicos de Jetson Xavier NX y Orin Nano Super). La potencia de las
placas es la del modo usado en las medidas. Salida: salida/ o la carpeta que se pase como argumento.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, VE, MO, AZ = '#6B6B6B', '#00805C', '#A2467A', '#0072B2'
fig = plt.figure(figsize=(6.3, 3.75))
ax = fig.add_axes([0, 0.42, 1, 0.58]); ax.set_xlim(0, 100); ax.set_ylim(0, 34.5); ax.axis('off')
def caja(x, y, w, h, t, col, fill='1c', fs=8.6, z=2, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + fill if fill else 'white', ec=col, lw=1, zorder=z))
    if t: ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.15, zorder=z + 1, **k)
def doble(x0, y0, x1, y1, col=GR): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=4)
# (a) servidor
ax.text(0.4, 34, "(a) Servidor con Tesla T4", fontweight='bold', va='top')
caja(0.5, 1, 23, 27.5, None, GR, None, z=1); ax.text(12, 26.4, "Servidor", ha='center', va='center', fontsize=8.2, color=GR)
caja(2.5, 15.6, 19, 7.6, "CPU", GR); caja(2.5, 3, 19, 7.6, "Memoria\ndel servidor", GR); doble(12, 10.6, 12, 15.6)
caja(32, 1, 23, 27.5, None, GR, None, z=1); ax.text(43.5, 26.4, "Tarjeta de 70 W", ha='center', va='center', fontsize=8.2, color=GR)
caja(34, 15.6, 19, 7.6, "GPU", AZ); caja(34, 3, 19, 7.6, "Memoria propia\n16 GB", AZ); doble(43.5, 10.6, 43.5, 15.6)
doble(21.5, 19.4, 34, 19.4); ax.text(27.75, 20.4, "PCIe", ha='center', va='bottom', fontsize=8.2, color=GR)
# (b) módulo
ax.text(62, 34, "(b) Módulo Jetson", fontweight='bold', va='top')
caja(62, 1, 37.4, 27.5, None, VE, None, z=1); ax.text(80.7, 26.4, "Un solo módulo, 20 o 25 W en total", ha='center', va='center', fontsize=8.2, color=GR)
caja(64, 15.6, 15.5, 7.6, "CPU", GR); caja(82, 15.6, 15.5, 7.6, "GPU", AZ); caja(64, 3, 33.5, 7.6, "Memoria compartida, 8 GB", VE)
doble(71.75, 10.6, 71.75, 15.6); doble(89.75, 10.6, 89.75, 15.6)
# (c) recursos
fig.text(0.004, 0.385, "(c) Recursos de cada plataforma", fontweight='bold', va='center')
M = [("Núcleos CUDA de la GPU", (2560, 1024, 384), "{:.0f}"), ("Ancho de banda (GB/s)", (320, 102, 59.7), "{:g}"), ("Límite de potencia (W)", (70, 25, 20), "{:.0f}")]
N = [("Tesla T4", '#7a7a7a'), ("Orin Nano", VE), ("Xavier NX", MO)]
for i, (t, v, f) in enumerate(M):
    b = fig.add_axes([0.118 + i*0.303, 0.03, 0.225, 0.245])
    for j, (x, (_, c)) in enumerate(zip(v, N)):
        b.barh(2 - j, x, color=c, height=0.62); b.text(x + max(v)*0.03, 2 - j, f.format(x).replace('.', ','), va='center', ha='left', fontsize=8.4)
    b.set_xlim(0, max(v)*1.02); b.set_ylim(-0.5, 2.5); b.set_xticks([]); b.spines['bottom'].set_visible(False); b.tick_params(axis='y', length=0)
    b.set_yticks([2, 1, 0]); b.set_yticklabels([n for n, _ in N] if i == 0 else ['']*3, color=TINTA, fontsize=8.6); b.set_title(t, fontsize=8.8, loc='left', pad=4)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_3_plataformas.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_3_plataformas.pdf'))
