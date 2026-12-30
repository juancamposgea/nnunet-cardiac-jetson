"""Figura 4.5 de la memoria de Electrónica: cadena completa, del conjunto de datos a las dos placas.

Adapta la figura de la cadena del artículo de Electrónica (Sección 3.4). No contiene medidas.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, NA, VE, MO = '#6B6B6B', '#0072B2', '#B36B00', '#00805C', '#A2467A'
fig = plt.figure(figsize=(6.3, 3.0)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 47.6); ax.axis('off')
def caja(x, y, w, h, t, col, fs=8.2, fondo='18', ls='-', z=2, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + fondo if fondo else 'none', ec=col, lw=1, ls=ls, zorder=z))
    if t: ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.15, zorder=z + 1, **k)
def fl(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GR, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=4)
def val(x, y, l): ax.text(x, y, l, ha='center', va='center', color='white', fontsize=7.6, fontweight='bold', zorder=6, bbox=dict(boxstyle='circle,pad=0.24', fc='#333333', ec='white', lw=0.9))
# Colab
ax.text(0.4, 47, "En Google Colab", fontweight='bold', va='top')
caja(0.5, 4.5, 11, 32.5, "Conjunto\nM&Ms", GR)
caja(16, 28, 13.5, 9, "Entrenamiento\nnnU-Net 2D", AZ); caja(16, 4.5, 13.5, 9, "20 pacientes de\ncalibración", AZ, 8)
caja(32.8, 1, 17.4, 42, None, NA, fondo=None, ls=(0, (4, 2.5)), z=1); ax.text(41.5, 40.4, "Común a las dos", ha='center', va='center', fontsize=8.2, color=NA)
caja(34.5, 28, 14, 9, "Grafo ONNX", NA); caja(34.5, 16.25, 14, 9, "Pipeline\nautónomo", NA); caja(34.5, 4.5, 14, 9, "235 cortes\nde calibración", NA)
fl(11.5, 32.5, 16, 32.5); fl(11.5, 9, 16, 9); fl(29.5, 32.5, 34.5, 32.5); fl(29.5, 9, 34.5, 9)
# placas
ax.text(55, 47, "En cada placa", fontweight='bold', va='top')
for y, n, v, col in ((23.6, "Jetson Orin Nano", "TensorRT\n10.3", VE), (1, "Jetson Xavier NX", "TensorRT\n8.5", MO)):
    caja(55, y, 44.5, 19.4, None, col, fondo='0c', z=1); ax.text(56.3, y + 17, n, fontsize=8.4, color=col, va='center', fontweight='bold')
    caja(56.5, y + 3.4, 11, 9, v, col)
    for k, p in enumerate(("FP32", "FP16", "INT8")): caja(72, y + 10.6 - 4.6*k, 9, 3.8, p, col, 8)
    caja(85.5, y + 3.4, 12.5, 9, "Máscaras\ny FE", col)
    ym = y + 7.9; fl(50.2, ym if y > 10 else ym, 56.5, ym); fl(67.5, ym, 72, ym); fl(81, ym, 85.5, ym)
val(31.2, 35.3, "A"); val(34.5, 25.25, "B"); val(98, 23.6 + 12.4, "C"); val(98, 13.4, "C")
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_5_cadena.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_5_cadena.pdf'))
