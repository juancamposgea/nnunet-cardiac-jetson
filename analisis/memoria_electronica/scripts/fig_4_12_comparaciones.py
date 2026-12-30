"""Figura 4.12 de la memoria de Electrónica: con quién se compara cada máscara y qué mide cada comparación.

Esquema sin medidas. Los números son los tamaños de las cohortes (Sección 4.2).
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, NA, VE, MO = '#6B6B6B', '#0072B2', '#B36B00', '#00805C', '#A2467A'
fig = plt.figure(figsize=(6.3, 2.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 43.65); ax.axis('off')
def caja(x, y, w, h, t, col, fs=8.8, fondo='18', z=2, ls='-', **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + fondo if fondo else 'none', ec=col, lw=1, ls=ls, zorder=z))
    if t: ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.2, zorder=z + 1, **k)
def fl(x0, y0, x1, y1, c): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<|-|>", color=c, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=4)
caja(1, 33.5, 98, 9, "Anotación del experto", '#444444', fontweight='bold')
caja(1, 4, 24, 13, "Predictor de\nreferencia\n(nnU-Net, PyTorch)", AZ)
caja(47, 1, 52, 19, None, VE, fondo='0c', z=1, ls=(0, (4, 2.5))); ax.text(73, 17.7, "Motores de TensorRT en las placas", ha='center', va='center', fontsize=8.6, color=VE)
caja(49, 4, 15, 10.5, "FP32 y FP16", VE); caja(84, 4, 13, 10.5, "INT8", VE)
fl(13, 17.2, 13, 33.3, NA); fl(73, 20.2, 73, 33.3, NA)
ax.text(43, 27.8, "Calidad", ha='center', va='center', fontsize=9.6, color=NA, fontweight='bold')
ax.text(43, 24.4, "64 instantes anotados", ha='center', va='center', fontsize=8.6, color=TINTA)
fl(25.2, 9.25, 46.8, 9.25, AZ)
ax.text(36, 12.3, "Fidelidad", ha='center', va='center', fontsize=9.6, color=AZ, fontweight='bold'); ax.text(36, 6.2, "848 volúmenes", ha='center', va='center', fontsize=8.6)
fl(64.2, 9.25, 83.8, 9.25, MO)
ax.text(74, 12.3, "Cuantización", ha='center', va='center', fontsize=9.6, color=MO, fontweight='bold'); ax.text(74, 6.2, "Mismo volumen", ha='center', va='center', fontsize=8.6)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_12_comparaciones.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_12_comparaciones.pdf'))
