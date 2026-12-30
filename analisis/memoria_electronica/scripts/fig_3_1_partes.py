"""Figura 3.1 de la memoria de Electrónica: partes del trabajo y objetivo específico que cubre cada una. Esquema, sin medidas."""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, NA, VE, MO = '#6B6B6B', '#0072B2', '#B36B00', '#00805C', '#A2467A'
fig = plt.figure(figsize=(6.3, 2.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 39.7); ax.axis('off')
def caja(x, y, w, h, t, col, n=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + '18', ec=col, lw=1, zorder=2)); ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=8.8, linespacing=1.2, zorder=3)
    if n: ax.text(x + w, y + h, n, ha='center', va='center', color='white', fontsize=8.2, fontweight='bold', zorder=6, bbox=dict(boxstyle='round,pad=0.28,rounding_size=0.8', fc='#333333', ec='white', lw=0.9))
def fl(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GR, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=4)
caja(0.8, 15.5, 15, 11, "Modelo ya\nentrenado", GR); caja(21.5, 15.5, 18, 11, "Motores FP32,\nFP16 e INT8", AZ, "1"); caja(45.5, 15.5, 17, 11, "Programa de\ninferencia", AZ, "2")
caja(69, 27.5, 28, 10, "Calidad de las\nmáscaras y FE", VE, "3"); caja(69, 14.5, 28, 10, "Tiempo, temperatura\ny energía", NA, "4"); caja(69, 1.5, 28, 10, "Utilidad frente a un\ncentro de datos", MO, "6")
caja(21.5, 1.5, 41, 8, "Orin Nano y Xavier NX", GR, "5")
fl(15.8, 21, 21.5, 21); fl(39.5, 21, 45.5, 21); fl(62.5, 21, 69, 21); fl(65.7, 21, 65.7, 21.01) if False else None
ax.plot([65.6, 65.6], [6.5, 32.5], color=GR, lw=1, zorder=1); fl(65.6, 32.5, 69, 32.5); fl(65.6, 6.5, 69, 6.5)
fl(30.5, 9.5, 30.5, 15.5); fl(54, 9.5, 54, 15.5)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_3_1_partes.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_3_1_partes.pdf'))
