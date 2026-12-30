"""Figura 4.6 de la memoria de Electrónica: el mismo bloque de la red en el grafo ONNX y en el motor INT8 de cada placa.

Bloque: primera convolución del tercer nivel del codificador (encoder/stages.2/convs.0). Las capas y su precisión se leyeron en
registros/orin/capas_int8.json y registros/xavier/oct2026/capas_int8.json.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, F32, I8 = '#6B6B6B', '#0072B2', '#B84A00'
fig = plt.figure(figsize=(6.3, 2.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 37.3); ax.axis('off')
H = 8
def caja(x, y, w, t, col, sub=None, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0,rounding_size=0.8", fc=col + '1c' if ls == '-' else 'white', ec=col, lw=1, ls=ls))
    if sub:
        ax.text(x + w/2, y + H*0.67, t, ha='center', va='center', fontsize=8.3); ax.text(x + w/2, y + H*0.27, sub, ha='center', va='center', fontsize=8, color=col, fontweight='bold')
    else: ax.text(x + w/2, y + H/2, t, ha='center', va='center', fontsize=8 if ls != '-' else 8.3, color=GR if ls != '-' else TINTA)
def fl(x0, x1, y): ax.annotate("", xy=(x1, y + H/2), xytext=(x0, y + H/2), arrowprops=dict(arrowstyle="-|>", color=GR, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))
C, V, N, A = (17, 15), (35.5, 11), (50, 17), (84.5, 15)   # x, ancho: convolución, conversión, normalización, activación
V2 = (70.5, 11)
def fila(y, nombre, col=TINTA): ax.text(0.4, y + H/2, nombre, va='center', fontweight='bold', color=col, linespacing=1.15)
y = 27.6; fila(y, "Grafo\nONNX")
caja(C[0], y, C[1], "Convolución", GR); caja(N[0], y, N[1], "Normalización", GR); caja(A[0], y, A[1], "LeakyReLU", GR); fl(C[0] + C[1], N[0], y); fl(N[0] + N[1], A[0], y)
y = 14.4; fila(y, "Motor INT8,\nOrin Nano")
caja(C[0], y, C[1], "Convolución", I8, "INT8"); caja(V[0], y, V[1], "Conversión", GR, ls=(0, (3, 2))); caja(N[0], y, A[0] + A[1] - N[0], "Normalización y LeakyReLU, fusionadas", F32, "FP32")
fl(C[0] + C[1], V[0], y); fl(V[0] + V[1], N[0], y)
y = 1.2; fila(y, "Motor INT8,\nXavier NX")
caja(C[0], y, C[1], "Convolución", I8, "INT8"); caja(V[0], y, V[1], "Conversión", GR, ls=(0, (3, 2))); caja(N[0], y, N[1], "Normalización", F32, "FP32"); caja(V2[0], y, V2[1], "Conversión", GR, ls=(0, (3, 2))); caja(A[0], y, A[1], "LeakyReLU", I8, "INT8")
fl(C[0] + C[1], V[0], y); fl(V[0] + V[1], N[0], y); fl(N[0] + N[1], V2[0], y); fl(V2[0] + V2[1], A[0], y)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_6_bloque.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_6_bloque.pdf'))
