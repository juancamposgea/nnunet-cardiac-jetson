"""Figura 4.8 de la memoria de Electrónica: el pipeline de inferencia autónomo (inferencia_jetson.py), paso a paso. Sin medidas."""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, VE, NA = '#6B6B6B', '#0072B2', '#00805C', '#B36B00'
fig = plt.figure(figsize=(6.3, 2.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 43.6); ax.axis('off')
def caja(x, y, w, h, t, col, fs=8.2, fondo='1c', ls='-', z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + fondo if fondo else 'none', ec=col, lw=1, ls=ls, zorder=z))
    if t: ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.15, zorder=z + 1)
def fl(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GR, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=5)
W, H = 14.5, 8.6
caja(0.4, 9.6, 99.2, 33.6, None, GR, fondo=None, z=1); ax.text(1.6, 40.8, "Para cada instante del ciclo", fontsize=8.4, color=GR, va='center')
caja(35.4, 11.2, 34.2, 28.2, None, NA, fondo=None, ls=(0, (4, 2.5)), z=1); ax.text(52.5, 37.2, "Para cada parche de cada corte", fontsize=8.4, color=NA, ha='center', va='center')
y = 25.6
caja(1.6, y, W, H, "Leer el\nvolumen", AZ); caja(18.2, y, W, H, "Remuestrear\ny normalizar", AZ)
caja(37, y, W, H, "Extraer\nel parche", AZ); caja(53.5, y, W, H, "Ponderar\ny sumar", AZ)
caja(45.2, 12.6, W, H, "Motor\nTensorRT", VE)
caja(72.4, y, 11.7, H, "Elegir\nla clase", AZ); caja(86.8, y, 11.7, H, "Volver al\ntamaño\noriginal", AZ, 8); caja(86.8, 12.6, 11.7, H, "Guardar\nla máscara", AZ)
m = y + H/2
fl(16.1, m, 18.2, m); fl(32.7, m, 37, m); fl(68, m, 72.4, m); fl(84.1, m, 86.8, m); fl(92.6, y, 92.6, 12.6 + H)
fl(47.6, y, 50, 12.6 + H); fl(55, 12.6 + H, 57.4, y)
caja(66, 0.5, 32.5, 6.2, "Volumen del VI en cada instante y FE", AZ); fl(92.6, 12.6, 92.6, 6.7)
for x, c, t in ((1.2, AZ, "CPU"), (8.6, VE, "GPU")):
    ax.add_patch(FancyBboxPatch((x, 2.5), 1.8, 2.2, boxstyle="round,pad=0,rounding_size=0.3", fc=c + '1c', ec=c, lw=1)); ax.text(x + 2.5, 3.6, t, va='center', fontsize=8.4)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_8_pipeline.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_8_pipeline.pdf'))
