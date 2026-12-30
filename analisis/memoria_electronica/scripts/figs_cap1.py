"""Figuras 1.1 y 1.2 de la memoria de Electrónica. Esquemas propios; no contienen imágenes de pacientes.

1.2: tamaño real del estudio A4A8V9 (30 instantes, 12 cortes, 4 parches por corte), el mayor de la cohorte de tiempo.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Ellipse
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, NA, VE, RO = '#6B6B6B', '#0072B2', '#B36B00', '#00805C', '#B3261E'
def lienzo(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100*h/w); ax.axis('off'); return fig, ax
def caja(ax, x, y, w, h, t, col, fs=8.8, fondo='18', z=2, ls='-', **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=col + fondo if fondo else 'none', ec=col, lw=1, ls=ls, zorder=z))
    if t: ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.2, zorder=z + 1, **k)
def fl(ax, x0, y0, x1, y1, c=GR): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=5)
def fig1():
    fig, ax = lienzo(6.3, 2.75); D = (0, (4, 2.5))
    ax.text(0.5, 42.6, "(a) En un centro de datos", fontweight='bold', va='center'); ax.text(0.5, 17.8, "(b) En el propio hospital", fontweight='bold', va='center')
    caja(ax, 0.6, 23, 47, 16.6, None, VE, fondo='0a', z=1, ls=D); ax.text(2, 37.4, "Hospital", fontsize=8.6, color=VE, va='center')
    caja(ax, 3, 25, 17, 9, "Equipo de RM", GR); caja(ax, 28, 25, 17, 9, "FE para\nel médico", GR)
    caja(ax, 66, 23, 33.4, 16.6, None, AZ, fondo='0a', z=1, ls=D); ax.text(67.4, 37.4, "Centro de datos o nube", fontsize=8.6, color=AZ, va='center'); caja(ax, 72, 25, 21.5, 9, "GPU de servidor", AZ)
    ax.plot([11.5, 11.5, 90], [34, 41.2, 41.2], color=RO, lw=1.1, zorder=5); fl(ax, 90, 41.2, 90, 34.2, RO); ax.text(57, 38.8, "Las imágenes\nsalen por la red", ha='center', va='center', fontsize=8.4, color=RO, linespacing=1.1)
    fl(ax, 72, 28.2, 45, 28.2, GR); ax.text(57, 26, "Resultado", ha='center', va='center', fontsize=8.4, color=GR)
    caja(ax, 0.6, 0.8, 98.8, 14.6, None, VE, fondo='0a', z=1, ls=D); ax.text(2, 13.2, "Hospital", fontsize=8.6, color=VE, va='center')
    caja(ax, 3, 2.4, 17, 9, "Equipo de RM", GR); caja(ax, 39, 2.4, 24, 9, "Placa Jetson", VE); caja(ax, 80, 2.4, 17, 9, "FE para\nel médico", GR)
    fl(ax, 20, 6.9, 39, 6.9); fl(ax, 63, 6.9, 80, 6.9); ax.text(29.5, 9, "Red interna", ha='center', va='center', fontsize=8.4, color=GR); ax.text(71.5, 9, "Resultado", ha='center', va='center', fontsize=8.4, color=GR)
    return fig
def fig2():
    fig, ax = lienzo(6.3, 2.2); H = 34.9
    def corte(x, y, l, col='#444444', z=3):
        ax.add_patch(Rectangle((x, y), l, l, fc='#f3f3f3', ec=col, lw=0.8, zorder=z)); ax.add_patch(Circle((x + l*.57, y + l*.5), l*.25, fc='#cfe3d8', ec=VE, lw=0.8, zorder=z)); ax.add_patch(Circle((x + l*.57, y + l*.5), l*.14, fc='#f2c9c5', ec=RO, lw=0.6, zorder=z))
        ax.add_patch(Ellipse((x + l*.24, y + l*.5), l*.18, l*.36, fc='#cfe0ee', ec=AZ, lw=0.6, zorder=z - 0.0))
    # instantes
    for i in range(30):
        f, c = divmod(i, 6); x, y = 1.2 + c*3.5, 23.2 - f*3.7; ax.add_patch(Rectangle((x, y), 2.9, 3, fc=AZ + ('45' if i == 14 else '18'), ec=AZ, lw=1.4 if i == 14 else 0.6))
    for i in range(12): corte(30 + i*0.95, 9 + i*0.95, 8.6, z=3 + i*0.01)
    corte(61, 9.5, 16)
    from matplotlib.colors import to_rgba
    for k, (dx, dy) in enumerate(((0, 0), (3.6, 0), (0, 3.6), (3.6, 3.6))): ax.add_patch(Rectangle((61 + dx, 9.5 + dy), 12.4, 12.4, fc='none', ec=NA, lw=1.1, zorder=6, ls='-' if k == 0 else (0, (3, 2))))
    fl(ax, 23.4, 16.6, 28.4, 16.6); fl(ax, 51.5, 16.6, 59.3, 16.6); fl(ax, 78.6, 16.6, 84, 16.6)
    for x, t, s in ((11.5, "Un estudio", "30 instantes"), (40, "Un instante", "12 cortes"), (69, "Un corte", "4 parches")):
        ax.text(x, 31.9, t, ha='center', va='center', fontweight='bold', fontsize=9.2); ax.text(x, 4.2, s, ha='center', va='center', fontsize=9)
    ax.text(92, 31.9, "La red", ha='center', va='center', fontweight='bold', fontsize=9.2); caja(ax, 85, 10.5, 14, 12, "1440\nejecuciones", NA, 9.2, fontweight='bold'); ax.text(92, 4.2, "30 × 12 × 4", ha='center', va='center', fontsize=9)
    return fig
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for n, g in (('fig_1_1_donde', fig1), ('fig_1_2_estudio', fig2)):
        F = g(); F.savefig(os.path.join(dest, n + '.png'), dpi=300); F.savefig(os.path.join(dest, n + '.pdf'))
